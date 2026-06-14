"""
eval_per_category.py
--------------------
按类别分别计算：PSNR / SSIM / LPIPS / CLIP Score / FID
复用已有生成结果，不需要重新推理。

运行：
  python eval_per_category.py

输出：
  cross_eval_results/sketchy/per_category_metrics.json
  cross_eval_results/sketchy/per_category_metrics.csv
"""

import os, json, math, shutil
import numpy as np
from collections import defaultdict
from PIL import Image
from tqdm.auto import tqdm

# ======================== 配置 ========================
METADATA_PATH = r"f:/lora/sketchy_sample.jsonl"
GEN_DIR       = r"f:/lora/cross_eval_results/sketchy/generated"
REAL_DIR      = r"f:/lora/cross_eval_results/sketchy/real"
OUTPUT_DIR    = r"f:/lora/cross_eval_results/sketchy"
IMAGE_SIZE    = 256
CLIP_MODEL_ID = "openai/clip-vit-large-patch14"

# ======================== 指标函数 ========================
def psnr(pred_np, gt_np):
    mse = np.mean((pred_np.astype(float) - gt_np.astype(float)) ** 2)
    return 100.0 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))

def ssim(pred_np, gt_np):
    from skimage.metrics import structural_similarity
    return structural_similarity(pred_np, gt_np, channel_axis=2, data_range=255)

def load_np(path):
    return np.array(Image.open(path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS))

# ======================== 主流程 ========================
def main():
    import torch
    from torchvision import transforms
    from transformers import CLIPModel, CLIPProcessor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Info] Device: {device}")

    # ---------- 读取元数据 ----------
    items = []
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            try:
                items.append(json.loads(line))
            except Exception:
                pass
    n = len(items)
    categories = [r.get("category", "unknown") for r in items]
    captions   = [r.get("text", "") for r in items]
    print(f"[Info] {n} 个样本，类别: {sorted(set(categories))}")

    # ---------- 确认图片数量 ----------
    gen_files  = sorted([f for f in os.listdir(GEN_DIR)  if f.endswith(".png")])
    real_files = sorted([f for f in os.listdir(REAL_DIR) if f.endswith(".png")])
    assert len(gen_files) == len(real_files) == n, \
        f"数量不匹配: gen={len(gen_files)}, real={len(real_files)}, jsonl={n}"

    # ---------- 加载 CLIP ----------
    print("[Load] CLIP...")
    clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID, local_files_only=True).to(device).eval()
    clip_proc  = CLIPProcessor.from_pretrained(CLIP_MODEL_ID, local_files_only=True)

    # ---------- 加载 LPIPS ----------
    lpips_fn = None
    try:
        import lpips as lpips_lib
        lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
        print("[Load] LPIPS ready")
    except ImportError:
        print("[Warning] 未安装 lpips，跳过。pip install lpips")

    # ---------- 逐样本计算，按类别归类 ----------
    to_tensor = transforms.ToTensor()
    cat_data = defaultdict(lambda: {
        "psnr": [], "ssim": [], "lpips": [], "clip": [],
        "gen_paths": [], "real_paths": []
    })

    for idx in tqdm(range(n), desc="Computing metrics"):
        cat  = categories[idx]
        cap  = captions[idx]
        gp   = os.path.join(GEN_DIR,  gen_files[idx])
        rp   = os.path.join(REAL_DIR, real_files[idx])

        gen_np  = load_np(gp)
        real_np = load_np(rp)

        cat_data[cat]["psnr"].append(psnr(gen_np, real_np))
        cat_data[cat]["ssim"].append(ssim(gen_np, real_np))
        cat_data[cat]["gen_paths"].append(gp)
        cat_data[cat]["real_paths"].append(rp)

        # LPIPS（逐样本）
        if lpips_fn:
            g = to_tensor(Image.fromarray(gen_np)).unsqueeze(0).to(device)  * 2 - 1
            r = to_tensor(Image.fromarray(real_np)).unsqueeze(0).to(device) * 2 - 1
            with torch.no_grad():
                cat_data[cat]["lpips"].append(lpips_fn(g, r).item())

        # CLIP Score（逐样本）
        gen_pil = Image.fromarray(gen_np)
        inputs  = clip_proc(text=[cap], images=[gen_pil], return_tensors="pt", padding=True)
        inputs  = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            out = clip_model(**inputs)
            ie  = out.image_embeds; ie = ie / ie.norm(dim=-1, keepdim=True)
            te  = out.text_embeds;  te = te / te.norm(dim=-1, keepdim=True)
            cat_data[cat]["clip"].append((ie * te).sum().item())

    # ---------- Per-category FID ----------
    print("\n[Metrics] 计算各类别 FID（注意：每类60样本，仅供参考）...")
    cat_fid = {}
    try:
        from pytorch_fid import fid_score
        tmp_root = os.path.join(OUTPUT_DIR, "_tmp_fid")
        os.makedirs(tmp_root, exist_ok=True)

        for cat in sorted(cat_data.keys()):
            gen_tmp  = os.path.join(tmp_root, cat, "gen")
            real_tmp = os.path.join(tmp_root, cat, "real")
            os.makedirs(gen_tmp,  exist_ok=True)
            os.makedirs(real_tmp, exist_ok=True)
            for p in cat_data[cat]["gen_paths"]:
                shutil.copy(p, gen_tmp)
            for p in cat_data[cat]["real_paths"]:
                shutil.copy(p, real_tmp)

            fid = fid_score.calculate_fid_given_paths(
                [real_tmp, gen_tmp], batch_size=50, device=device, dims=2048)
            cat_fid[cat] = round(float(fid), 4)
            print(f"  {cat}: FID = {cat_fid[cat]:.2f}")

        shutil.rmtree(tmp_root, ignore_errors=True)
    except ImportError:
        print("[Warning] 未安装 pytorch-fid，跳过 FID。pip install pytorch-fid")

    # ---------- 汇总结果 ----------
    all_cats = sorted(cat_data.keys())
    results = {}
    for cat in all_cats:
        d = cat_data[cat]
        results[cat] = {
            "count":      len(d["psnr"]),
            "PSNR":       round(float(np.mean(d["psnr"])),  4),
            "SSIM":       round(float(np.mean(d["ssim"])),  4),
            "LPIPS":      round(float(np.mean(d["lpips"])), 4) if d["lpips"] else None,
            "CLIP_Score": round(float(np.mean(d["clip"])),  4),
            "FID":        cat_fid.get(cat),
        }

    # ALL 均值
    all_psnr  = [v for c in all_cats for v in cat_data[c]["psnr"]]
    all_ssim  = [v for c in all_cats for v in cat_data[c]["ssim"]]
    all_lpips = [v for c in all_cats for v in cat_data[c]["lpips"]]
    all_clip  = [v for c in all_cats for v in cat_data[c]["clip"]]
    results["ALL"] = {
        "count":      n,
        "PSNR":       round(float(np.mean(all_psnr)),  4),
        "SSIM":       round(float(np.mean(all_ssim)),  4),
        "LPIPS":      round(float(np.mean(all_lpips)), 4) if all_lpips else None,
        "CLIP_Score": round(float(np.mean(all_clip)),  4),
        "FID":        round(float(np.mean(list(cat_fid.values()))), 4) if cat_fid else None,
    }

    # ---------- 打印表格 ----------
    print("\n" + "=" * 72)
    print(f"  {'Category':<12} {'N':>4} {'PSNR':>7} {'SSIM':>7} {'LPIPS':>7} {'CLIP':>7} {'FID':>8}")
    print("=" * 72)
    for cat in all_cats:
        r = results[cat]
        lp  = f"{r['LPIPS']:7.4f}"  if r['LPIPS']  is not None else "    N/A"
        fid = f"{r['FID']:8.2f}"    if r['FID']    is not None else "     N/A"
        print(f"  {cat:<12} {r['count']:>4} {r['PSNR']:>7.4f} {r['SSIM']:>7.4f} {lp} {r['CLIP_Score']:>7.4f} {fid}")
    print("-" * 72)
    r   = results["ALL"]
    lp  = f"{r['LPIPS']:7.4f}"  if r['LPIPS']  is not None else "    N/A"
    fid = f"{r['FID']:8.2f}"    if r['FID']    is not None else "     N/A"
    print(f"  {'ALL':<12} {r['count']:>4} {r['PSNR']:>7.4f} {r['SSIM']:>7.4f} {lp} {r['CLIP_Score']:>7.4f} {fid}")
    print("=" * 72)

    # ---------- 保存 ----------
    json_path = os.path.join(OUTPUT_DIR, "per_category_metrics.json")
    csv_path  = os.path.join(OUTPUT_DIR, "per_category_metrics.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("category,count,PSNR,SSIM,LPIPS,CLIP_Score,FID\n")
        for cat in all_cats + ["ALL"]:
            r = results[cat]
            f.write(f"{cat},{r['count']},{r['PSNR']},{r['SSIM']},"
                    f"{r['LPIPS'] or ''},{r['CLIP_Score']},{r['FID'] or ''}\n")

    print(f"\n[Done] JSON: {json_path}")
    print(f"[Done] CSV:  {csv_path}")

if __name__ == "__main__":
    main()
