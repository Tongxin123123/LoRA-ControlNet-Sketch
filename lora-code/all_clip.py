import os
import torch
import numpy as np
from PIL import Image
import json
from tqdm import tqdm
import clip
import pandas as pd
from pathlib import Path

class ImageSimilarityEvaluator:
    """
    图像-图像相似度评测工具
    - 对比: 生成图像 vs Ground Truth 图像
    - 指标: CLIP Image-to-Image Cosine Similarity
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"使用设备: {self.device}")
        
        # 加载CLIP模型
        print("加载CLIP模型...")
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device)
        self.clip_model.eval()
        
    def load_jsonl_data(self, jsonl_path):
        """
        从JSONL文件加载数据
        返回: [(file_name, gt_path), ...]
        """
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                
                file_name = item.get("file_name")
                gt_path = None
                
                # 寻找 gt_path
                if "gt_path" in item:
                    gt_path = item["gt_path"]
                elif "edge_path" in item:
                    # 假设 'edge_path' 可以用来推导 'gt_path'
                    gt_path = item["edge_path"].replace("\\Edge\\", "\\GT\\")
                
                if file_name and gt_path:
                    data.append((file_name, gt_path))
                
        return data

    def calculate_clip_similarity(self, jsonl_data, generated_dir):
        """
        计算生成图像与GT图像之间的CLIP相似度
        
        参数:
        - jsonl_data: [(file_name, gt_path), ...]
        - generated_dir: 生成图像所在的目录
        
        返回:
        - scores: 包含所有分数的列表
        - detailed_results: 包含每个文件分数的字典列表
        """
        scores = []
        detailed_results = []
        
        for file_name, gt_path in tqdm(jsonl_data, desc="计算 CLIP I2I Sim", leave=False):
            gen_path = os.path.join(generated_dir, file_name)
            
            if not os.path.exists(gen_path):
                continue
            if not os.path.exists(gt_path):
                continue
                
            try:
                # 加载和预处理图像
                gen_img = self.clip_preprocess(Image.open(gen_path).convert("RGB")).unsqueeze(0).to(self.device)
                gt_img  = self.clip_preprocess(Image.open(gt_path).convert("RGB")).unsqueeze(0).to(self.device)

                with torch.no_grad():
                    # 提取特征
                    gen_feat = self.clip_model.encode_image(gen_img)
                    gt_feat  = self.clip_model.encode_image(gt_img)

                # 归一化
                gen_feat /= gen_feat.norm(dim=-1, keepdim=True)
                gt_feat  /= gt_feat.norm(dim=-1, keepdim=True)

                # 计算余弦相似度
                score = (gen_feat @ gt_feat.T).item()
                scores.append(score)
                detailed_results.append({
                    "filename": file_name, 
                    "gt_path": gt_path, 
                    "clip_i2i_similarity": score
                })
                
            except Exception as e:
                print(f"处理 {gen_path} 或 {gt_path} 时出错: {e}")
                continue
                
        return scores, detailed_results

    def evaluate_all_models(self, jsonl_paths, output_dirs_dict, category_list, output_base_dir):
        """
        评测所有模型在所有类别上的图像-图像相似度
        
        参数:
        - jsonl_paths: JSONL文件路径列表
        - output_dirs_dict: 字典，键为模型名称，值为输出目录列表
        - category_list: 类别名称列表
        - output_base_dir: 保存详细CSV的基础目录
        """
        all_results = {}
        
        for model_name, output_dirs in output_dirs_dict.items():
            print(f"\n{'='*80}")
            print(f"  评测模型: {model_name.upper()}")
            print(f"{'='*80}")
            
            model_results = {}
            
            for jsonl_path, output_dir, category in zip(jsonl_paths, output_dirs, category_list):
                print(f"  [{category:15s}] ", end='', flush=True)
                
                try:
                    # 1. 加载数据
                    jsonl_data = self.load_jsonl_data(jsonl_path)
                    if not jsonl_data:
                        print("⚠️  无有效数据")
                        model_results[category] = {}
                        continue
                        
                    # 2. 计算相似度
                    scores, detailed_results = self.calculate_clip_similarity(jsonl_data, output_dir)
                    
                    if not scores:
                        print("⚠️  无匹配图像对")
                        model_results[category] = {}
                        continue
                    
                    # 3. 保存详细CSV
                    category_output_dir = os.path.join(output_base_dir, model_name, category)
                    os.makedirs(category_output_dir, exist_ok=True)
                    df_detail = pd.DataFrame(detailed_results)
                    df_detail.to_csv(
                        os.path.join(category_output_dir, "clip_i2i_scores.csv"), 
                        index=False
                    )
                    
                    # 4. 计算统计数据
                    scores_np = np.array(scores)
                    stats = {
                        "num_pairs": len(scores_np),
                        "clip_sim_mean": np.mean(scores_np),
                        "clip_sim_median": np.median(scores_np),
                        "clip_sim_max": np.max(scores_np),
                        "clip_sim_min": np.min(scores_np),
                        "clip_sim_std": np.std(scores_np)
                    }
                    model_results[category] = stats
                    print(f"✓ 图像对: {stats['num_pairs']:3d}, 平均相似度: {stats['clip_sim_mean']:.4f}")

                except Exception as e:
                    print(f"❌ 错误: {e}")
                    model_results[category] = {}
                    continue
            
            # 5. 计算该模型的平均指标
            avg_stats = self.calculate_average_metrics(model_results)
            model_results['average'] = avg_stats
            all_results[model_name] = model_results
            
            if avg_stats:
                print(f"\n  → 模型 {model_name} 平均相似度: {avg_stats['clip_sim_mean']:.4f}")
            
        return all_results
    
    def calculate_average_metrics(self, category_results):
        """计算所有类别的平均指标"""
        all_means = []
        for category, stats in category_results.items():
            if stats and 'clip_sim_mean' in stats:
                all_means.append(stats['clip_sim_mean'])
        
        if not all_means:
            return {}
            
        return {
            "clip_sim_mean": np.mean(all_means),
            "clip_sim_std_of_means": np.std(all_means),
            "num_categories": len(all_means)
        }
        
    def export_to_csv(self, results, output_file):
        """导出所有模型和类别的详细对比表"""
        rows = []
        headers = [
            'Category', 
            'Model',
            'Num_Pairs',
            'CLIP_Sim_Mean↑',
            'CLIP_Sim_Median↑',
            'CLIP_Sim_Max↑',
            'CLIP_Sim_Min↑',
            'CLIP_Sim_Std↓'
        ]
        
        for model_name, model_data in results.items():
            for category_name, stats in model_data.items():
                if not stats:
                    continue
                    
                row = {
                    'Category': category_name,
                    'Model': model_name,
                    'Num_Pairs': stats.get('num_pairs'),
                    'CLIP_Sim_Mean↑': stats.get('clip_sim_mean'),
                    'CLIP_Sim_Median↑': stats.get('clip_sim_median'),
                    'CLIP_Sim_Max↑': stats.get('clip_sim_max'),
                    'CLIP_Sim_Min↑': stats.get('clip_sim_min'),
                    'CLIP_Sim_Std↓': stats.get('clip_sim_std')
                }
                rows.append(row)
        
        df = pd.DataFrame(rows, columns=headers)
        df = df.sort_values(by=['Category', 'Model']).reset_index(drop=True)
        
        os.makedirs(os.path.dirname(output_file), exist_ok=True)
        df.to_csv(output_file, index=False, encoding='utf-8-sig', float_format='%.4f')
        print(f"\n📊 详细对比结果已导出: {output_file}")

    def print_comparison_table(self, results):
        """打印所有模型平均分数的对比表"""
        print("\n" + "="*80)
        print(" " * 20 + "📊 模型CLIP相似度评测结果对比")
        print("="*80)
        
        model_names = list(results.keys())
        avg_results = {name: results[name].get('average', {}) for name in model_names}
        
        print(f"\nCLIP Image-to-Image Similarity (↑ 越高越好)")
        print("-" * 80)
        
        values = {}
        for name in model_names:
            metric_data = avg_results.get(name, {})
            if metric_data and 'clip_sim_mean' in metric_data:
                mean = metric_data.get('clip_sim_mean')
                std = metric_data.get('clip_sim_std_of_means', 0)
                num_cat = metric_data.get('num_categories', 0)
                values[name] = (mean, std, num_cat)
        
        if values:
            best_model = max(values.keys(), key=lambda x: values[x][0])
            for name in sorted(values.keys(), key=lambda x: values[x][0], reverse=True):
                mean, std, num_cat = values[name]
                best_marker = " ⭐" if name == best_model else ""
                print(f"  {name:20s}: {mean:.4f} (±{std:.4f}, n={num_cat}){best_marker}")
        
        print("="*80)


# ============================================================================
# 主程序
# ============================================================================
if __name__ == "__main__":
    print("="*90)
    print(" "*25 + "🎯 CLIP图像相似度评测系统")
    print("="*90)
    
    # 1. 定义14个类别
    categories = [
        "motorcycle", "bicycle", "car", "cow", "dog", "elephant",
        "giraffa", "horse", "hydrant", "sheep", "traffic_light",
        "zebra", "cat", "airplane"
    ]
    
    # 2. 定义JSONL文件路径
    jsonl_base = r"F:\lora\split_categories"
    jsonl_paths = [os.path.join(jsonl_base, f"{cat}.jsonl") for cat in categories]
    
    # 3. 定义5种模型的输出目录
    output_dirs_dict = {
        'baseline': [rf"F:\lora\batch_output_baseline\batch_output_{cat}_baseline" for cat in categories],
        'lora': [rf"F:\lora\batch_output_lora\batch_output_{cat}_lora" for cat in categories],
        'nolora': [rf"F:\lora\batch_output_nolora\batch_output_{cat}_nolora" for cat in categories],
        't2i_adapter': [rf"F:\lora\batch_output_t2i_adapter\batch_output_{cat}_t2i_adapter" for cat in categories],
        'controlnet': [rf"F:\lora\batch_output_controlnet\batch_output_{cat}_controlnet" for cat in categories]
    }
    
    # 4. 输出设置
    OUTPUT_BASE = r"F:\lora\clip_i2i_similarity_analysis"
    SUMMARY_CSV = os.path.join(OUTPUT_BASE, "summary_all_models_clip_i2i_sim.csv")

    print(f"\n📌 待评测模型: {', '.join(output_dirs_dict.keys())}")
    print(f"📌 类别数量: {len(categories)}")
    print(f"📌 总评测任务数: {len(output_dirs_dict)} × {len(categories)} = {len(output_dirs_dict) * len(categories)}")
    print("\n" + "="*90)
    
    # 5. 创建评测器
    evaluator = ImageSimilarityEvaluator()
    
    # 6. 运行评测
    print("\n🚀 开始评测...\n")
    results = evaluator.evaluate_all_models(
        jsonl_paths=jsonl_paths,
        output_dirs_dict=output_dirs_dict,
        category_list=categories,
        output_base_dir=OUTPUT_BASE
    )
    
    # 7. 保存总表
    print("\n" + "="*90)
    evaluator.export_to_csv(results, SUMMARY_CSV)
    
    # 8. 打印对比表格
    evaluator.print_comparison_table(results)
    
    print("\n" + "="*90)
    print("✅ 所有评测任务完成！")
    print(f"📁 总表保存位置: {SUMMARY_CSV}")
    print(f"📁 详细数据目录: {OUTPUT_BASE}")
    print("="*90)