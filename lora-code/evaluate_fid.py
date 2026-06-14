import os
import shutil
import numpy as np
import torch
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from scipy import linalg
import json

# ========== 配置 ==========
PROMPTS_FILE = r"F:\lora\al_results\test_prompts.jsonl"
EXPERIMENTS = [
   
    
    r"F:\lora\al_results\rank_r124",
    
]
OUTPUT_BASE = r"F:\lora\fid_analysis_output2"
TOP_N = 10
IMAGE_SIZE = (768,768)
SUMMARY_CSV = os.path.join(OUTPUT_BASE, "summary_results.csv")

# 图像预处理
transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
])

def load_image(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)

def extract_features(model, image_tensor, device):
    with torch.no_grad():
        features = model(image_tensor.to(device))
    return features.squeeze().cpu().numpy()

# ========== 初始化 InceptionV3 ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
inception = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
inception.fc = torch.nn.Identity()
inception.eval().to(device)

# ========== 读取 prompts ==========
prompts = []
with open(PROMPTS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        prompts.append(json.loads(line.strip()))

# 汇总表
summary_results = []

# ========== 遍历实验 ==========
for exp_path in EXPERIMENTS:
    exp_name = os.path.basename(exp_path)
    output_dir = os.path.join(OUTPUT_BASE, exp_name)
    os.makedirs(output_dir, exist_ok=True)
    best_dir = os.path.join(output_dir, "top_best")
    worst_dir = os.path.join(output_dir, "top_worst")
    os.makedirs(best_dir, exist_ok=True)
    os.makedirs(worst_dir, exist_ok=True)

    features_gen, features_real = [], []
    results = []

    print(f"\U0001F680 开始处理 {exp_name} ...")

    for i, prompt in enumerate(prompts):
        # 生成图文件名按 00000.png 格式
        gen_file = f"{i:05d}.png"
        gen_path = os.path.join(exp_path, gen_file)

        if not os.path.exists(gen_path):
            print(f"Warning: {gen_path} not found, skipping...")
            continue

        # 对应真实彩图路径
        edge_path = prompt["edge_path"]
        gt_path = edge_path.replace("\\Edge\\", "\\GT\\")
        if not os.path.exists(gt_path):
            print(f"Warning: {gt_path} not found, skipping FID for this sample.")
            continue

        # 加载图像
        gen_tensor = load_image(gen_path)
        gt_tensor = load_image(gt_path)

        gen_feat = extract_features(inception, gen_tensor, device)
        gt_feat = extract_features(inception, gt_tensor, device)

        features_gen.append(gen_feat)
        features_real.append(gt_feat)

        dist = np.linalg.norm(gen_feat - gt_feat)
        results.append({"filename": gen_file, "distance": dist})

    if len(results) == 0:
        print(f"⚠️ {exp_name} 没有可用图像对，跳过 FID 计算...")
        continue

    # 保存 CSV
    df = pd.DataFrame(results)
    csv_path = os.path.join(output_dir, "feature_distances.csv")
    df.to_csv(csv_path, index=False)

    # Top-N 最优/最劣
    best_n = df.nsmallest(TOP_N, "distance")
    worst_n = df.nlargest(TOP_N, "distance")

    for row in best_n.itertuples():
        shutil.copy(os.path.join(exp_path, row.filename), os.path.join(best_dir, row.filename))
        shutil.copy(gt_path, os.path.join(best_dir, f"real_{row.filename}"))

    for row in worst_n.itertuples():
        shutil.copy(os.path.join(exp_path, row.filename), os.path.join(worst_dir, row.filename))
        shutil.copy(gt_path, os.path.join(worst_dir, f"real_{row.filename}"))

    # 绘制直方图
    plt.figure(figsize=(8,5))
    plt.hist(df["distance"], bins=30, color="skyblue", edgecolor="black")
    plt.title(f"Feature Distance Distribution ({exp_name})")
    plt.xlabel("L2 Distance")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{exp_name}_feature_distance_histogram.png"))
    plt.close()

    # 全局 FID
    act_gen = np.array(features_gen)
    act_real = np.array(features_real)
    mu_gen, sigma_gen = act_gen.mean(axis=0), np.cov(act_gen, rowvar=False)
    mu_real, sigma_real = act_real.mean(axis=0), np.cov(act_real, rowvar=False)
    diff = mu_gen - mu_real
    covmean, _ = linalg.sqrtm(sigma_gen.dot(sigma_real), disp=False)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    fid_score = diff.dot(diff) + np.trace(sigma_gen + sigma_real - 2 * covmean)

    # 输出摘要
    print("\n==================== 计算完成 ====================")
    print(f"实验文件夹      : {exp_name}")
    print(f"图像对数量      : {len(df)}")
    print(f"平均特征距离    : {df['distance'].mean():.4f}")
    print(f"最小特征距离    : {best_n.iloc[0]['distance']:.4f} ({best_n.iloc[0]['filename']})")
    print(f"最大特征距离    : {worst_n.iloc[0]['distance']:.4f} ({worst_n.iloc[0]['filename']})")
    print(f"FID Score (Global): {fid_score:.4f}\n")

    # 添加到汇总表
    summary_results.append({
        "experiment": exp_name,
        "num_pairs": len(df),
        "avg_distance": df['distance'].mean(),
        "min_distance": best_n.iloc[0]['distance'],
        "max_distance": worst_n.iloc[0]['distance'],
        "fid_global": fid_score
    })

# ========== 保存汇总 CSV ==========
summary_df = pd.DataFrame(summary_results)
summary_df.to_csv(SUMMARY_CSV, index=False)
print(f"✅ 总表已保存到 {SUMMARY_CSV}")
