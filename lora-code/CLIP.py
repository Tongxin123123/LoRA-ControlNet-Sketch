import os
import numpy as np
import torch
import clip
from PIL import Image
import pandas as pd
import json
from tqdm import tqdm

# ========== 配置 ==========
PROMPTS_FILE = r"F:\lora\al_results\test_prompts.jsonl"
EXPERIMENTS = [
    r"F:\lora\al_results\rank_r124",
    
]
OUTPUT_BASE = r"F:\lora\clip_analysis_output"
SUMMARY_CSV = os.path.join(OUTPUT_BASE, "summary_clip_results4.csv")

# ========== 初始化 CLIP ==========
device = "cuda" if torch.cuda.is_available() else "cpu"
model, preprocess = clip.load("ViT-B/32", device=device)

# ========== 读取 prompts ==========
prompts = []
with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        prompts.append(json.loads(line.strip()))

summary_results = []

# ========== 遍历实验 ==========
for exp_path in EXPERIMENTS:
    exp_name = os.path.basename(exp_path)
    output_dir = os.path.join(OUTPUT_BASE, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    results = []
    scores = []

    print(f"🚀 开始处理 {exp_name} ...")

    for i, prompt in enumerate(tqdm(prompts)):
        gen_file = f"{i:05d}.png"
        gen_path = os.path.join(exp_path, gen_file)

        if not os.path.exists(gen_path):
            continue

        edge_path = prompt["edge_path"]
        gt_path = edge_path.replace("\\Edge\\", "\\GT\\")
        if not os.path.exists(gt_path):
            continue

        text_prompt = prompt.get("text", "")
        # -----------------------------
        # 检查文本长度，超过77 token就跳过
        # -----------------------------
        try:
            tokens = clip.tokenize([text_prompt]).to(device)
        except RuntimeError as e:
            if "too long for context length" in str(e):
                print(f"⚠️ 文本过长，跳过: {text_prompt[:50]}...")
                continue
            else:
                raise e

        gen_img = preprocess(Image.open(gen_path).convert("RGB")).unsqueeze(0).to(device)
        gt_img  = preprocess(Image.open(gt_path).convert("RGB")).unsqueeze(0).to(device)

        with torch.no_grad():
            gen_feat = model.encode_image(gen_img)
            gt_feat  = model.encode_image(gt_img)

        gen_feat /= gen_feat.norm(dim=-1, keepdim=True)
        gt_feat  /= gt_feat.norm(dim=-1, keepdim=True)

        score = (gen_feat @ gt_feat.T).item()
        scores.append(score)

        results.append({"filename": gen_file, "clip_score": score})

    if len(results) == 0:
        print(f"⚠️ {exp_name} 没有可用图像对，跳过 CLIP 计算...")
        continue

    # 保存 CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "clip_scores.csv")
    df.to_csv(csv_path, index=False)

    # 输出摘要
    scores = np.array(scores)
    print("\n==================== 计算完成 ====================")
    print(f"实验文件夹      : {exp_name}")
    print(f"图像对数量      : {len(df)}")
    print(f"平均CLIP分数    : {scores.mean():.4f}")
    print(f"最高CLIP分数    : {scores.max():.4f}")
    print(f"最低CLIP分数    : {scores.min():.4f}\n")

    # 添加到汇总表
    summary_results.append({
        "experiment": exp_name,
        "num_pairs": len(df),
        "clip_mean": scores.mean(),
        "clip_median": np.median(scores),
        "clip_max": scores.max(),
        "clip_min": scores.min(),
        "clip_std": scores.std()
    })

# ========== 保存汇总 CSV ==========
summary_df = pd.DataFrame(summary_results)
os.makedirs(OUTPUT_BASE, exist_ok=True)
summary_df.to_csv(SUMMARY_CSV, index=False)
print(f"✅ 总表已保存到 {SUMMARY_CSV}")
