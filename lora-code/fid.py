import os
import shutil
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models.inception import inception_v3
from PIL import Image
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from scipy import linalg

# 配置默认路径（根据你的指定）
gen_folder = "batch_output_planes_nolora"  # 生成图路径
real_folder = r"F:\data\Object\GT\train\5"                 # 真实图路径
output_dir = "fid_analysis_planes_output_nolora"
top_n = 10

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((299,299)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def load_image(path):
    img = Image.open(path).convert("RGB")
    return transform(img).unsqueeze(0)

def extract_features(model, image_tensor):
    with torch.no_grad():
        features = model(image_tensor.to(device))
    return features.squeeze().cpu().numpy()

# 初始化 InceptionV3（仅用于特征提取）
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
inception = models.inception_v3(weights=models.Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
inception.fc = torch.nn.Identity()  # 去掉最后分类层
inception.eval().to(device)

# 保证输出文件夹存在
os.makedirs(output_dir, exist_ok=True)
best_dir = os.path.join(output_dir, "top_best")
os.makedirs(best_dir, exist_ok=True)
worst_dir = os.path.join(output_dir, "top_worst")
os.makedirs(worst_dir, exist_ok=True)

# 配对图像名交集
gen_images = sorted(os.listdir(gen_folder))
real_images = sorted(os.listdir(real_folder))
image_names = sorted(list(set(gen_images).intersection(set(real_images))))

if len(image_names) == 0:
    raise ValueError("没有找到匹配的图像对，请检查文件名是否一致。")

print(f"\U0001F680 开始计算 {len(image_names)} 对图像的特征距离...")

features_gen = []
features_real = []
results = []

for name in tqdm(image_names):
    gen_path = os.path.join(gen_folder, name)
    real_path = os.path.join(real_folder, name)

    gen_tensor = load_image(gen_path)
    real_tensor = load_image(real_path)

    gen_feat = extract_features(inception, gen_tensor)
    real_feat = extract_features(inception, real_tensor)

    features_gen.append(gen_feat)
    features_real.append(real_feat)

    dist = np.linalg.norm(gen_feat - real_feat)
    results.append({"filename": name, "distance": dist})

# 保存 CSV
csv_path = os.path.join(output_dir, "feature_distances.csv")
df = pd.DataFrame(results)
df.to_csv(csv_path, index=False)

# Top-N 最优 / 最劣图像对
best_n = df.nsmallest(top_n, "distance")
worst_n = df.nlargest(top_n, "distance")

for row in best_n.itertuples():
    shutil.copy(os.path.join(gen_folder, row.filename), os.path.join(best_dir, row.filename))
    shutil.copy(os.path.join(real_folder, row.filename), os.path.join(best_dir, f"real_{row.filename}"))

for row in worst_n.itertuples():
    shutil.copy(os.path.join(gen_folder, row.filename), os.path.join(worst_dir, row.filename))
    shutil.copy(os.path.join(real_folder, row.filename), os.path.join(worst_dir, f"real_{row.filename}"))

# 绘制直方图
plt.figure(figsize=(8, 5))
plt.hist(df["distance"], bins=30, color="skyblue", edgecolor="black")
plt.title("Feature Distance Distribution")
plt.xlabel("L2 Distance")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "feature_distance_histogram.png"))
plt.close()

# === 全局 FID 计算 ===
print("\n开始计算全局 FID...")
act_gen = np.array(features_gen)
act_real = np.array(features_real)

mu_gen, sigma_gen = act_gen.mean(axis=0), np.cov(act_gen, rowvar=False)
mu_real, sigma_real = act_real.mean(axis=0), np.cov(act_real, rowvar=False)

# FID 计算公式
diff = mu_gen - mu_real
covmean, _ = linalg.sqrtm(sigma_gen.dot(sigma_real), disp=False)

# 避免出现虚数
if np.iscomplexobj(covmean):
    covmean = covmean.real

fid_score = diff.dot(diff) + np.trace(sigma_gen + sigma_real - 2 * covmean)

# 输出摘要
print("\n==================== 计算完成 ====================")
print(f"图像对数量      : {len(df)}")
print(f"平均特征距离    : {df['distance'].mean():.4f}")
print(f"最小特征距离    : {best_n.iloc[0]['distance']:.4f} ({best_n.iloc[0]['filename']})")
print(f"最大特征距离    : {worst_n.iloc[0]['distance']:.4f} ({worst_n.iloc[0]['filename']})")
print(f"\nFID Score (Global): {fid_score:.4f}")
