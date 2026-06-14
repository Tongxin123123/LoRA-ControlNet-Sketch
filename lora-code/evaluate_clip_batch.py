import os
import json
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torchvision import transforms
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore
from torchmetrics.image.kid import KernelInceptionDistance
import lpips

# ---------------------
# 配置
# ---------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
categories = ["car", "bicycle", "motorcycle", "airplane", "traffic_light", "fire_hydrant",
              "cat", "dog", "horse", "cow", "sheep", "elephant", "zebra", "giraffe"]

real_root = "split_categories"  # 每个类别下的 jsonl 文件
gen_root = "."  # 假设 batch_output_xxx 文件夹在当前目录下
output_csv = "results.csv"

# 图像预处理
transform = transforms.Compose([
    transforms.Resize((299, 299)),  # InceptionV3 输入大小
    transforms.ToTensor(),
])

# LPIPS 模型
lpips_model = lpips.LPIPS(net='alex').to(device)


def load_real_images(jsonl_file):
    """ 从 jsonl 文件加载真实图片路径 """
    images = []
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            data = json.loads(line.strip())
            if "file_name" in data:
                path = data["file_name"]
                if os.path.exists(path):
                    images.append(path)
    return images


def load_generated_images(folder):
    """ 加载生成图片路径 """
    return [os.path.join(folder, f) for f in os.listdir(folder) if f.endswith(".png") or f.endswith(".jpg")]


def load_tensor_images(paths):
    """ 加载图片并转为 Tensor """
    tensors = []
    for p in paths:
        try:
            img = Image.open(p).convert("RGB")
            tensors.append(transform(img))
        except Exception as e:
            print(f"跳过损坏的图片 {p}: {e}")
    if len(tensors) == 0:
        return None
    return torch.stack(tensors)


def compute_metrics(real_imgs, gen_imgs):
    """ 计算 FID / IS / KID / LPIPS """
    # 转 Tensor
    real_imgs = real_imgs.to(device)
    gen_imgs = gen_imgs.to(device)

    # ---------------- FID ----------------
    fid = FrechetInceptionDistance(normalize=True).to(device)
    fid.update(real_imgs, real=True)
    fid.update(gen_imgs, real=False)
    fid_score = fid.compute().item()

    # ---------------- Inception Score ----------------
    is_metric = InceptionScore(normalize=True).to(device)
    is_metric.update(gen_imgs)
    is_mean, is_std = is_metric.compute()
    is_mean, is_std = is_mean.item(), is_std.item()

    # ---------------- KID ----------------
    kid = KernelInceptionDistance(subset_size=50, normalize=True).to(device)
    kid.update(real_imgs, real=True)
    kid.update(gen_imgs, real=False)
    kid_mean, kid_std = kid.compute()
    kid_mean, kid_std = kid_mean.item(), kid_std.item()

    # ---------------- LPIPS ----------------
    lpips_scores = []
    min_len = min(len(real_imgs), len(gen_imgs))
    for i in range(min_len):
        d = lpips_model(real_imgs[i].unsqueeze(0), gen_imgs[i].unsqueeze(0))
        lpips_scores.append(d.item())
    lpips_score = np.mean(lpips_scores)

    return fid_score, is_mean, is_std, kid_mean, kid_std, lpips_score


# ---------------------
# 主循环
# ---------------------
results = []

for cat in categories:
    print(f"\n===== 处理类别 {cat} =====")

    real_file = os.path.join(real_root, f"{cat}.jsonl")
    gen_folder_lora = os.path.join(gen_root, f"batch_output_{cat}_lora")
    gen_folder_nolora = os.path.join(gen_root, f"batch_output_{cat}_nolora")

    real_paths = load_real_images(real_file)
    gen_paths_lora = load_generated_images(gen_folder_lora)
    gen_paths_nolora = load_generated_images(gen_folder_nolora)

    if not real_paths or not gen_paths_lora or not gen_paths_nolora:
        print(f"跳过 {cat}, 数据不完整")
        continue

    real_imgs = load_tensor_images(real_paths)
    gen_imgs_lora = load_tensor_images(gen_paths_lora)
    gen_imgs_nolora = load_tensor_images(gen_paths_nolora)

    if real_imgs is None or gen_imgs_lora is None or gen_imgs_nolora is None:
        print(f"跳过 {cat}, 图片加载失败")
        continue

    # 计算指标 - LoRA
    fid, is_m, is_s, kid_m, kid_s, lp = compute_metrics(real_imgs, gen_imgs_lora)
    results.append([cat, "LoRA", fid, is_m, is_s, kid_m, kid_s, lp])

    # 计算指标 - NoLoRA
    fid, is_m, is_s, kid_m, kid_s, lp = compute_metrics(real_imgs, gen_imgs_nolora)
    results.append([cat, "NoLoRA", fid, is_m, is_s, kid_m, kid_s, lp])

# ---------------------
# 保存结果
# ---------------------
df = pd.DataFrame(results, columns=["Category", "Method", "FID", "IS_mean", "IS_std", "KID_mean", "KID_std", "LPIPS"])
df.to_csv(output_csv, index=False, encoding="utf-8-sig")

print("\n✅ 所有类别完成！结果已保存到", output_csv)
