"""
cross_dataset_eval.py
---------------------
加载在 SketchyCOCO 上训练好的 LoRA 权重，在 Sketchy Database 子集上进行推理评估。
计算指标：PSNR / SSIM / LPIPS / CLIP-Score / FID

运行（使用默认路径）：
  python cross_dataset_eval.py

自定义参数：
  python cross_dataset_eval.py \
      --lora_dir outputs_dual_lora/lora_dual_r=128/epoch0_end \
      --metadata f:/lora/sketchy_sample.jsonl \
      --output_dir cross_eval_results/sketchy \
      --num_inference_steps 20 \
      --batch_size 4
"""

import os, json, argparse, math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from tqdm.auto import tqdm

from diffusers import (StableDiffusionControlNetPipeline, ControlNetModel,
                       UniPCMultistepScheduler)
from transformers import CLIPModel, CLIPProcessor
from peft import PeftModel

# ======================== 模型路径（与 train_final.py 保持一致） ========================
MODEL_ID      = r"C:\Users\12629\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5"
CONTROLNET_ID = r"C:\Users\12629\.cache\huggingface\hub\models--lllyasviel--sd-controlnet-scribble"

# ======================== DATASET ========================
class SketchyEvalDataset(Dataset):
    def __init__(self, metadata_path, image_size=256):
        self.items = []
        with open(metadata_path, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if os.path.exists(r["image_path"]) and os.path.exists(r["edge_path"]):
                        self.items.append(r)
                except Exception:
                    continue
        if not self.items:
            raise ValueError("未找到有效样本，请先运行 prepare_sketchy.py")
        print(f"[Dataset] 加载 {len(self.items)} 个样本")

        sz = image_size
        self.tf = transforms.Compose([
            transforms.Resize(sz, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(sz),
            transforms.ToTensor(),
        ])

    def __len__(self): return len(self.items)

    def __getitem__(self, idx):
        r = self.items[idx]
        return {
            "gt":      self.tf(Image.open(r["image_path"]).convert("RGB")),
            "cond":    self.tf(Image.open(r["edge_path"]).convert("RGB")),
            "caption": r["text"],
            "category":r.get("category", ""),
        }

def collate(batch):
    return {
        "gt":      torch.stack([b["gt"]   for b in batch]),
        "cond":    torch.stack([b["cond"] for b in batch]),
        "caption": [b["caption"]   for b in batch],
        "category":[b["category"]  for b in batch],
    }

# ======================== 指标 ========================
def psnr(pred_np, gt_np):
    mse = np.mean((pred_np.astype(float) - gt_np.astype(float)) ** 2)
    return 100.0 if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))

def ssim(pred_np, gt_np):
    from skimage.metrics import structural_similarity
    return structural_similarity(pred_np, gt_np, channel_axis=2, data_range=255)

def clip_score(gen_01, captions, clip_model, clip_proc, device):
    inputs = clip_proc(text=list(captions), images=gen_01.clamp(0,1).cpu(),
                       return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = clip_model(**inputs)
        ie  = out.image_embeds; ie = ie / ie.norm(dim=-1, keepdim=True)
        te  = out.text_embeds;  te = te / te.norm(dim=-1, keepdim=True)
    return (ie * te).sum(dim=-1).mean().item()

def compute_fid(real_dir, fake_dir, device):
    try:
        from pytorch_fid import fid_score
        return fid_score.calculate_fid_given_paths(
            [real_dir, fake_dir], batch_size=50, device=device, dims=2048)
    except ImportError:
        print("[Warning] 未安装 pytorch-fid，跳过FID。 pip install pytorch-fid")
        return None

# ======================== 主流程 ========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lora_dir",            type=str,
                        default=r"f:/lora/outputs_dual_lora/lora_dual_r=128_fixed/checkpoint-step4500",
                        help="LoRA checkpoint目录（含 unet_lora/ 和 text_lora/）")
    parser.add_argument("--metadata",            type=str,
                        default=r"f:/lora/sketchy_sample.jsonl",
                        help="prepare_sketchy.py 生成的 JSONL")
    parser.add_argument("--output_dir",          type=str,
                        default="cross_eval_results/sketchy")
    parser.add_argument("--image_size",          type=int, default=256)
    parser.add_argument("--num_inference_steps", type=int, default=30)
    parser.add_argument("--guidance_scale",      type=float, default=7.5)
    parser.add_argument("--controlnet_scale",    type=float, default=0.7,
                        help="ControlNet强度，手绘草图建议0.6-0.8")
    parser.add_argument("--negative_prompt",     type=str,
                        default="blurry, low quality, distorted, cartoon, sketch, drawing, ugly, bad anatomy, deformed")
    parser.add_argument("--batch_size",          type=int, default=4)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Info] Device: {device}")

    fake_dir = os.path.join(args.output_dir, "generated")
    real_dir = os.path.join(args.output_dir, "real")
    os.makedirs(fake_dir, exist_ok=True)
    os.makedirs(real_dir, exist_ok=True)

    # ---------- 加载 Pipeline ----------
    print("[Load] ControlNet pipeline...")
    controlnet = ControlNetModel.from_pretrained(CONTROLNET_ID, torch_dtype=torch.float16)
    pipe = StableDiffusionControlNetPipeline.from_pretrained(
        MODEL_ID, controlnet=controlnet,
        torch_dtype=torch.float16, safety_checker=None)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

    unet_lora_dir = os.path.join(args.lora_dir, "unet_lora")
    text_lora_dir = os.path.join(args.lora_dir, "text_lora")
    if os.path.isdir(unet_lora_dir):
        pipe.unet = PeftModel.from_pretrained(pipe.unet, unet_lora_dir)
        print(f"[Load] UNet LoRA: {unet_lora_dir}")
    else:
        print(f"[Warning] UNet LoRA 目录不存在: {unet_lora_dir}")
    if os.path.isdir(text_lora_dir):
        pipe.text_encoder = PeftModel.from_pretrained(pipe.text_encoder, text_lora_dir)
        print(f"[Load] TextEncoder LoRA: {text_lora_dir}")
    else:
        print(f"[Warning] TextEncoder LoRA 目录不存在: {text_lora_dir}")

    pipe = pipe.to(device)
    pipe.enable_attention_slicing()

    # ---------- CLIP ----------
    print("[Load] CLIP...")
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(device).eval()
    clip_proc  = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True)

    # ---------- LPIPS ----------
    lpips_fn = None
    try:
        import lpips
        lpips_fn = lpips.LPIPS(net="alex").to(device)
        print("[Load] LPIPS ready")
    except ImportError:
        print("[Warning] 未安装 lpips，跳过LPIPS。 pip install lpips")

    # ---------- 数据 ----------
    dataset = SketchyEvalDataset(args.metadata, image_size=args.image_size)
    loader  = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                         collate_fn=collate, num_workers=2, pin_memory=True)

    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()

    all_psnr, all_ssim, all_lpips, all_clip = [], [], [], []
    idx = 0

    for batch in tqdm(loader, desc="Evaluating"):
        cond_tensors = batch["cond"]    # [B,3,H,W] 0-1
        gt_tensors   = batch["gt"]      # [B,3,H,W] 0-1
        captions     = batch["caption"]

        cond_pils = [to_pil(c) for c in cond_tensors]

        with torch.autocast(device_type=device, dtype=torch.float16):
            result = pipe(
                prompt=list(captions),
                negative_prompt=[args.negative_prompt] * len(captions),
                image=cond_pils,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
                controlnet_conditioning_scale=args.controlnet_scale,
                height=args.image_size,
                width=args.image_size,
            )
        gen_pils = result.images

        gen_tensors = torch.stack([to_tensor(p) for p in gen_pils])

        # 逐样本 PSNR / SSIM
        for i in range(len(gen_pils)):
            gen_np = np.array(gen_pils[i])
            gt_np  = np.array(to_pil(gt_tensors[i]))
            all_psnr.append(psnr(gen_np, gt_np))
            all_ssim.append(ssim(gen_np, gt_np))
            # 保存图片
            gen_pils[i].save(os.path.join(fake_dir, f"{idx:05d}.png"))
            to_pil(gt_tensors[i]).save(os.path.join(real_dir, f"{idx:05d}.png"))
            idx += 1

        # 批量 LPIPS
        if lpips_fn:
            p = gen_tensors.to(device) * 2 - 1
            g = gt_tensors.to(device)  * 2 - 1
            with torch.no_grad():
                lp = lpips_fn(p, g).mean().item()
            all_lpips.append(lp)

        # 批量 CLIP Score
        all_clip.append(clip_score(gen_tensors.to(device), captions, clip_model, clip_proc, device))

    # ---------- FID ----------
    print("[Metrics] 计算 FID...")
    fid = compute_fid(real_dir, fake_dir, device)

    # ---------- 汇总 ----------
    results = {
        "dataset":     "Sketchy Database（跨数据集验证）",
        "lora_dir":    args.lora_dir,
        "num_samples": idx,
        "PSNR":        float(np.mean(all_psnr)),
        "SSIM":        float(np.mean(all_ssim)),
        "LPIPS":       float(np.mean(all_lpips)) if all_lpips else None,
        "CLIP_Score":  float(np.mean(all_clip)),
        "FID":         float(fid) if fid is not None else None,
    }

    print("\n" + "=" * 52)
    print("  跨数据集验证结果（Sketchy Database）")
    print("=" * 52)
    for k, v in results.items():
        print(f"  {k:<20}: {v:.4f}" if isinstance(v, float) else f"  {k:<20}: {v}")
    print("=" * 52)

    out_json = os.path.join(args.output_dir, "cross_eval_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n[Done] 结果保存: {out_json}")
    print(f"[Done] 生成图: {fake_dir}")
    print(f"[Done] 真实图: {real_dir}")

if __name__ == "__main__":
    main()
