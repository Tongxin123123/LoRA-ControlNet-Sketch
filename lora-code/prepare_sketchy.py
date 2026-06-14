"""
prepare_sketchy.py
------------------
从 Sketchy Database 中随机抽取 N 对 sketch-photo pairs，
生成兼容 train_final.py / cross_dataset_eval.py 格式的 JSONL 元数据文件。

本地数据结构（已确认）：
  f:/lora/
    sketch/
      airplane/   bicycle/   cat/   dog/   horse/
        n02691156_10151-1.png  ...  (sketch文件名格式: {photo_stem}-{idx}.png)
    photo/
      airplane/   bicycle/   cat/   dog/   horse/
        n02691156_10151.jpg   ...  (photo文件名格式: {photo_stem}.jpg)

直接运行（使用默认路径）：
  python prepare_sketchy.py

自定义参数：
  python prepare_sketchy.py --root f:/lora --output f:/lora/sketchy_sample.jsonl --num_samples 300
"""

import os
import json
import random
import argparse
from pathlib import Path
from collections import defaultdict, Counter

CAPTION_TEMPLATES = [
    "a photorealistic photo of a {cls}",
    "a high quality photograph of a {cls}, detailed, natural lighting",
    "a real {cls}, photorealistic, high resolution",
    "a detailed real-world photo of a {cls}",
    "professional photograph of a {cls}, sharp focus",
]

def folder_to_caption(folder_name: str, rng: random.Random) -> str:
    cls = folder_name.replace("_", " ").strip()
    return rng.choice(CAPTION_TEMPLATES).format(cls=cls)

def find_photo_for_sketch(sketch_path: Path, photo_cat_dir: Path) -> Path | None:
    """
    sketch 命名: {photo_stem}-{idx}.png
    photo 命名:  {photo_stem}.jpg / .jpeg / .png
    """
    stem = sketch_path.stem          # e.g. n02691156_10151-1
    parts = stem.rsplit("-", 1)
    if len(parts) < 2:
        return None
    photo_stem = parts[0]            # e.g. n02691156_10151
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG"]:
        p = photo_cat_dir / (photo_stem + ext)
        if p.exists():
            return p
    return None

def collect_all_pairs(root: str):
    sketch_root = Path(root) / "sketch"
    photo_root  = Path(root) / "photo"

    if not sketch_root.exists():
        raise FileNotFoundError(f"[Error] Sketch目录不存在: {sketch_root}")
    if not photo_root.exists():
        raise FileNotFoundError(f"[Error] Photo目录不存在: {photo_root}")

    categories = sorted([d.name for d in sketch_root.iterdir() if d.is_dir()])
    print(f"[Info] 找到 {len(categories)} 个类别: {categories}")

    all_pairs = []
    for cat in categories:
        sketch_cat_dir = sketch_root / cat
        photo_cat_dir  = photo_root  / cat
        sketches = sorted(sketch_cat_dir.glob("*.png")) + sorted(sketch_cat_dir.glob("*.jpg"))
        for sk in sketches:
            ph = find_photo_for_sketch(sk, photo_cat_dir)
            if ph:
                all_pairs.append((str(sk), str(ph), cat))

    print(f"[Info] 合法 sketch-photo pairs 总数: {len(all_pairs)}")
    return all_pairs

def sample_balanced(all_pairs, num_samples: int, seed: int):
    rng = random.Random(seed)
    by_cat = defaultdict(list)
    for sp, pp, cat in all_pairs:
        by_cat[cat].append((sp, pp, cat))

    n_cats = len(by_cat)
    per_cat = max(1, num_samples // n_cats)

    sampled = []
    for cat, pairs in by_cat.items():
        chosen = rng.sample(pairs, min(per_cat, len(pairs)))
        sampled.extend(chosen)

    # 补充到 num_samples
    if len(sampled) < num_samples:
        used = set(id(p) for p in sampled)
        pool = [p for p in all_pairs if id(p) not in used]
        extra_n = min(num_samples - len(sampled), len(pool))
        sampled.extend(rng.sample(pool, extra_n))

    rng.shuffle(sampled)
    return sampled[:num_samples], rng

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",        type=str, default=r"f:/lora",
                        help="Sketchy根目录（含sketch/和photo/）")
    parser.add_argument("--output",      type=str, default=r"f:/lora/sketchy_sample.jsonl",
                        help="输出JSONL路径")
    parser.add_argument("--num_samples", type=int, default=300)
    parser.add_argument("--seed",        type=int, default=42)
    args = parser.parse_args()

    print(f"[Config] root={args.root}, output={args.output}, num_samples={args.num_samples}")

    all_pairs = collect_all_pairs(args.root)
    if not all_pairs:
        print("[Error] 未找到任何合法pair，请检查目录结构。")
        return

    sampled, rng = sample_balanced(all_pairs, args.num_samples, args.seed)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for sk_path, ph_path, cat in sampled:
            record = {
                "image_path": ph_path,
                "edge_path":  sk_path,
                "text":       folder_to_caption(cat, rng),
                "category":   cat,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    dist = Counter(r[2] for r in sampled)
    print(f"[Done] 已采样 {len(sampled)} 对，类别分布: {dict(dist)}")
    print(f"[Done] JSONL 保存到: {args.output}")

if __name__ == "__main__":
    main()
