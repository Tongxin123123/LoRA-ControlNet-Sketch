import os
import torch
import numpy as np
from PIL import Image
from pathlib import Path
import json
from tqdm import tqdm
from scipy import linalg
import clip
from torchvision import transforms
from torchvision.models import inception_v3
import lpips
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import pandas as pd

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)

class ImageGenerationEvaluator:
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"使用设备: {self.device}")
        
        print("加载CLIP模型...")
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device)
        
        print("加载Inception模型...")
        self.inception_model = inception_v3(pretrained=True, transform_input=False)
        self.inception_model.fc = torch.nn.Identity()
        self.inception_model = self.inception_model.to(device)
        self.inception_model.eval()
        
        print("加载LPIPS模型...")
        self.lpips_model = lpips.LPIPS(net='alex').to(device)
        
        self.inception_transform = transforms.Compose([
            transforms.Resize(299),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def load_jsonl_data(self, jsonl_path):
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                image_path = item.get('image_path')
                sketch_path = item.get('sketch_path', '')
                prompt = item.get('text') or item.get('caption') or item.get('prompt') or ''
                if image_path:
                    data.append((image_path, prompt, sketch_path))
        return data
    
    def match_generated_images(self, generated_dir, jsonl_data):
        matched_data = []
        generated_files = {}
        
        # 检查目录是否存在
        if not Path(generated_dir).exists():
            print(f"⚠️  警告: 目录不存在 - {generated_dir}")
            return []
        
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in Path(generated_dir).glob(ext):
                base_name = img_path.stem
                generated_files[base_name] = str(img_path)
        
        print(f"  找到 {len(generated_files)} 张生成图像")
        
        for original_path, prompt, sketch_path in jsonl_data:
            original_name = Path(original_path).stem
            if original_name in generated_files:
                matched_data.append((
                    generated_files[original_name],
                    original_path,
                    prompt
                ))
        
        print(f"  成功匹配 {len(matched_data)} 张图像")
        
        if len(matched_data) == 0 and len(generated_files) > 0:
            print(f"  ⚠️  没有匹配！生成图像示例: {list(generated_files.keys())[:3]}")
            print(f"  ⚠️  原始图像示例: {[Path(d[0]).stem for d in jsonl_data[:3]]}")
        
        return matched_data[:500]
    
    def calculate_clip_score(self, matched_data):
        scores = []
        for gen_path, _, prompt in tqdm(matched_data, desc="计算CLIP Score", leave=False):
            try:
                image = Image.open(gen_path).convert('RGB')
                image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
                text = clip.tokenize([prompt], truncate=True).to(self.device)
                
                with torch.no_grad():
                    image_features = self.clip_model.encode_image(image_input)
                    text_features = self.clip_model.encode_text(text)
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    score = (image_features @ text_features.T).item()
                    scores.append(score)
            except Exception as e:
                continue
        
        return {
            'mean': np.mean(scores) if scores else 0,
            'std': np.std(scores) if scores else 0,
            'median': np.median(scores) if scores else 0,
            'count': len(scores)
        }
    
    def get_inception_features(self, image_paths):
        features = []
        for img_path in tqdm(image_paths, desc="提取特征", leave=False):
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.inception_transform(image).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    feat = self.inception_model(image_tensor)
                    features.append(feat.cpu().numpy())
            except Exception as e:
                continue
        
        if not features:
            return None
        return np.concatenate(features, axis=0)
    
    def calculate_fid(self, real_features, generated_features):
        if real_features is None or generated_features is None:
            return None
            
        mu1, sigma1 = real_features.mean(axis=0), np.cov(real_features, rowvar=False)
        mu2, sigma2 = generated_features.mean(axis=0), np.cov(generated_features, rowvar=False)
        
        ssdiff = np.sum((mu1 - mu2) ** 2.0)
        covmean = linalg.sqrtm(sigma1.dot(sigma2))
        
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        
        fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
        return float(fid)
    
    def calculate_inception_score(self, image_paths, splits=10):
        inception_full = inception_v3(pretrained=True, transform_input=False).to(self.device)
        inception_full.eval()
        
        preds = []
        for img_path in tqdm(image_paths, desc="计算IS", leave=False):
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.inception_transform(image).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    pred = torch.nn.functional.softmax(inception_full(image_tensor), dim=1)
                    preds.append(pred.cpu().numpy())
            except Exception as e:
                continue
        
        if not preds:
            return {'mean': 0, 'std': 0}
            
        preds = np.concatenate(preds, axis=0)
        split_scores = []
        n_samples = len(preds)
        samples_per_split = n_samples // splits
        
        for k in range(splits):
            start_idx = k * samples_per_split
            end_idx = (k + 1) * samples_per_split if k < splits - 1 else n_samples
            part = preds[start_idx:end_idx, :]
            py = np.mean(part, axis=0)
            scores = []
            for i in range(part.shape[0]):
                pyx = part[i, :]
                scores.append(np.sum(pyx * np.log(pyx / py + 1e-10)))
            split_scores.append(np.exp(np.mean(scores)))
        
        return {
            'mean': np.mean(split_scores),
            'std': np.std(split_scores)
        }
    
    def calculate_lpips(self, matched_data):
        scores = []
        for gen_path, orig_path, _ in tqdm(matched_data, desc="计算LPIPS", leave=False):
            try:
                gen_img = Image.open(gen_path).convert('RGB')
                orig_img = Image.open(orig_path).convert('RGB')
                size = min(gen_img.size[0], orig_img.size[0]), min(gen_img.size[1], orig_img.size[1])
                gen_img = gen_img.resize(size)
                orig_img = orig_img.resize(size)
                gen_tensor = transforms.ToTensor()(gen_img).unsqueeze(0).to(self.device)
                orig_tensor = transforms.ToTensor()(orig_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    dist = self.lpips_model(gen_tensor, orig_tensor)
                    scores.append(dist.item())
            except Exception as e:
                continue
        
        return {
            'mean': np.mean(scores) if scores else 0,
            'std': np.std(scores) if scores else 0,
            'median': np.median(scores) if scores else 0,
            'count': len(scores)
        }
    
    def calculate_ssim_psnr(self, matched_data):
        ssim_scores = []
        psnr_scores = []
        
        for gen_path, orig_path, _ in tqdm(matched_data, desc="计算SSIM/PSNR", leave=False):
            try:
                gen_img = np.array(Image.open(gen_path).convert('RGB'))
                orig_img = np.array(Image.open(orig_path).convert('RGB'))
                
                if gen_img.shape != orig_img.shape:
                    from skimage.transform import resize
                    target_shape = orig_img.shape
                    gen_img = (resize(gen_img, target_shape, anti_aliasing=True) * 255).astype(np.uint8)
                
                ssim_score = ssim(orig_img, gen_img, multichannel=True, 
                                 channel_axis=2, data_range=255)
                ssim_scores.append(ssim_score)
                
                psnr_score = psnr(orig_img, gen_img, data_range=255)
                psnr_scores.append(psnr_score)
            except Exception as e:
                continue
        
        return {
            'ssim': {
                'mean': np.mean(ssim_scores) if ssim_scores else 0, 
                'std': np.std(ssim_scores) if ssim_scores else 0,
                'median': np.median(ssim_scores) if ssim_scores else 0,
                'count': len(ssim_scores)
            },
            'psnr': {
                'mean': np.mean(psnr_scores) if psnr_scores else 0, 
                'std': np.std(psnr_scores) if psnr_scores else 0,
                'median': np.median(psnr_scores) if psnr_scores else 0,
                'count': len(psnr_scores)
            }
        }
    
    def evaluate_single_category(self, jsonl_path, generated_dir, original_base_dir=None):
        category_name = Path(jsonl_path).stem
        jsonl_data = self.load_jsonl_data(jsonl_path)
        
        if original_base_dir:
            jsonl_data = [(os.path.join(original_base_dir, os.path.basename(img)), prompt, sketch) 
                         for img, prompt, sketch in jsonl_data]
        
        matched_data = self.match_generated_images(generated_dir, jsonl_data)
        
        if not matched_data:
            return None
        
        results = {'category': category_name, 'num_samples': len(matched_data)}
        
        # 计算所有指标
        results['clip_score'] = self.calculate_clip_score(matched_data)
        
        gen_paths = [item[0] for item in matched_data]
        orig_paths = [item[1] for item in matched_data]
        
        gen_features = self.get_inception_features(gen_paths)
        orig_features = self.get_inception_features(orig_paths)
        results['fid'] = self.calculate_fid(orig_features, gen_features)
        
        results['inception_score'] = self.calculate_inception_score(gen_paths)
        results['lpips'] = self.calculate_lpips(matched_data)
        results.update(self.calculate_ssim_psnr(matched_data))
        
        return results
    
    def evaluate_all_models(self, jsonl_paths, output_dirs_dict, original_base_dir=None):
        all_results = {}
        
        # 添加路径检查
        print("\n" + "="*70)
        print("检查输出目录...")
        print("="*70)
        for model_name, output_dirs in output_dirs_dict.items():
            existing = sum(1 for d in output_dirs if Path(d).exists())
            print(f"{model_name}: {existing}/{len(output_dirs)} 个目录存在")
            if existing == 0:
                print(f"  ⚠️  警告: {model_name} 的所有目录都不存在！")
                for i, d in enumerate(output_dirs[:3]):
                    print(f"    示例 {i+1}: {d}")
        
        for model_name, output_dirs in output_dirs_dict.items():
            print(f"\n{'='*70}")
            print(f"评测模型: {model_name.upper()}")
            print(f"{'='*70}")
            
            model_results = []
            
            for jsonl_path, output_dir in zip(jsonl_paths, output_dirs):
                category = Path(jsonl_path).stem
                print(f"\n处理类别: {category}")
                print(f"  输出目录: {output_dir}")
                
                try:
                    results = self.evaluate_single_category(
                        jsonl_path, 
                        output_dir,
                        original_base_dir
                    )
                    
                    if results:
                        results['model'] = model_name
                        model_results.append(results)
                        print(f"✅ {category} 完成")
                    else:
                        print(f"⚠️  {category} 没有匹配到图像")
                except Exception as e:
                    print(f"❌ {category} 失败: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            print(f"\n{model_name} 总共成功评测: {len(model_results)}/{len(jsonl_paths)} 个类别")
            all_results[model_name] = model_results
        
        return all_results
    
    def export_detailed_results(self, results, output_prefix='evaluation'):
        """导出详细的分类别结果"""
        
        # 1. 导出所有指标的详细CSV
        all_rows = []
        for model_name, model_results in results.items():
            for result in model_results:
                row = {
                    'Model': model_name,
                    'Category': result['category'],
                    'Num_Samples': result['num_samples'],
                    'CLIP_Score_Mean': result['clip_score']['mean'],
                    'CLIP_Score_Std': result['clip_score']['std'],
                    'CLIP_Score_Median': result['clip_score']['median'],
                    'FID': result['fid'] if result['fid'] else np.nan,
                    'IS_Mean': result['inception_score']['mean'],
                    'IS_Std': result['inception_score']['std'],
                    'LPIPS_Mean': result['lpips']['mean'],
                    'LPIPS_Std': result['lpips']['std'],
                    'LPIPS_Median': result['lpips']['median'],
                    'SSIM_Mean': result['ssim']['mean'],
                    'SSIM_Std': result['ssim']['std'],
                    'SSIM_Median': result['ssim']['median'],
                    'PSNR_Mean': result['psnr']['mean'],
                    'PSNR_Std': result['psnr']['std'],
                    'PSNR_Median': result['psnr']['median'],
                }
                all_rows.append(row)
        
        df = pd.DataFrame(all_rows)
        csv_file = f'{output_prefix}_detailed.csv'
        df.to_csv(csv_file, index=False, encoding='utf-8-sig')
        print(f"\n📊 详细结果已保存: {csv_file}")
        
        # 2. 计算并导出各模型的平均值
        summary_rows = []
        for model_name, model_results in results.items():
            if not model_results:
                continue
                
            fid_values = [r['fid'] for r in model_results if r['fid'] is not None]
            
            summary = {
                'Model': model_name,
                'CLIP_Score_Mean': np.mean([r['clip_score']['mean'] for r in model_results]),
                'CLIP_Score_Std': np.std([r['clip_score']['mean'] for r in model_results]),
                'FID_Mean': np.mean(fid_values) if fid_values else np.nan,
                'FID_Std': np.std(fid_values) if fid_values else np.nan,
                'FID_Median': np.median(fid_values) if fid_values else np.nan,
                'IS_Mean': np.mean([r['inception_score']['mean'] for r in model_results]),
                'IS_Std': np.std([r['inception_score']['mean'] for r in model_results]),
                'LPIPS_Mean': np.mean([r['lpips']['mean'] for r in model_results]),
                'LPIPS_Std': np.std([r['lpips']['mean'] for r in model_results]),
                'SSIM_Mean': np.mean([r['ssim']['mean'] for r in model_results]),
                'SSIM_Std': np.std([r['ssim']['mean'] for r in model_results]),
                'PSNR_Mean': np.mean([r['psnr']['mean'] for r in model_results]),
                'PSNR_Std': np.std([r['psnr']['mean'] for r in model_results]),
            }
            summary_rows.append(summary)
        
        summary_df = pd.DataFrame(summary_rows)
        summary_file = f'{output_prefix}_summary.csv'
        summary_df.to_csv(summary_file, index=False, encoding='utf-8-sig')
        print(f"📊 汇总结果已保存: {summary_file}")
        
        return df, summary_df
    
    def print_comparison_by_category(self, results, metric='fid'):
        """打印分类别对比"""
        print(f"\n{'='*100}")
        print(f"分类别 {metric.upper()} 对比")
        print(f"{'='*100}")
        
        # 获取所有类别
        categories = set()
        for model_results in results.values():
            for r in model_results:
                categories.add(r['category'])
        categories = sorted(categories)
        
        # 打印表头
        models = list(results.keys())
        header = f"{'Category':<15}"
        for model in models:
            header += f"{model:>15}"
        print(header)
        print("-" * 100)
        
        # 打印每个类别
        for cat in categories:
            row = f"{cat:<15}"
            for model in models:
                model_results = results[model]
                cat_result = next((r for r in model_results if r['category'] == cat), None)
                
                if cat_result and metric in cat_result:
                    value = cat_result[metric]
                    if isinstance(value, dict):
                        value = value['mean']
                    if value is not None:
                        row += f"{value:>15.4f}"
                    else:
                        row += f"{'N/A':>15}"
                else:
                    row += f"{'N/A':>15}"
            print(row)
        
        print("="*100)

    def save_results(self, results, output_file='evaluation_results.json'):
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        print(f"\n💾 完整结果已保存: {output_file}")


# ============================================================================
# 主程序
# ============================================================================
if __name__ == "__main__":
    print("="*90)
    print(" "*25 + "图像生成模型分类别评测 (5个模型)")
    print("="*90)
    
    jsonl_paths = [
        r"F:\lora\split_categories\motorcycle.jsonl",
        r"F:\lora\split_categories\bicycle.jsonl",
        r"F:\lora\split_categories\car.jsonl",
        r"F:\lora\split_categories\cow.jsonl",
        r"F:\lora\split_categories\dog.jsonl",
        r"F:\lora\split_categories\elephant.jsonl",
        r"F:\lora\split_categories\giraffa.jsonl",
        r"F:\lora\split_categories\horse.jsonl",
        r"F:\lora\split_categories\hydrant.jsonl",
        r"F:\lora\split_categories\sheep.jsonl",
        r"F:\lora\split_categories\traffic_light.jsonl",
        r"F:\lora\split_categories\zebra.jsonl",
        r"F:\lora\split_categories\cat.jsonl",
        r"F:\lora\split_categories\airplane.jsonl",
    ]
    
    categories = [
        "motorcycle", "bicycle", "car", "cow", "dog", "elephant",
        "giraffa", "horse", "hydrant", "sheep", "traffic_light",
        "zebra", "cat", "airplane"
    ]
    
    output_dirs_dict = {
        'baseline': [rf"F:\lora\batch_output_baseline\batch_output_{cat}_baseline" for cat in categories],
        'lora': [rf"F:\lora\batch_output_lora\batch_output_{cat}_lora" for cat in categories],
        'nolora': [rf"F:\lora\batch_output_nolora\batch_output_{cat}_nolora" for cat in categories],
        'ip_adapter': [rf"F:\lora\batch_output_ip_adapter\batch_output_{cat}_ip_adapter" for cat in categories],
        't2i_adapter': [rf"F:\lora\batch_output_t2i_adapter\batch_output_{cat}_t2i_adapter" for cat in categories],
    }
    
    print(f"\n待评测模型: {', '.join(output_dirs_dict.keys())}")
    print(f"类别数量: {len(categories)}")
    print(f"总评测任务数: {len(output_dirs_dict) * len(categories)}")
    
    evaluator = ImageGenerationEvaluator()
    
    print("\n开始评测...")
    results = evaluator.evaluate_all_models(
        jsonl_paths=jsonl_paths,
        output_dirs_dict=output_dirs_dict,
        original_base_dir=None
    )
    
    # 保存结果
    print("\n" + "="*90)
    evaluator.save_results(results, 'category_results.json')
    
    # 导出详细CSV
    detailed_df, summary_df = evaluator.export_detailed_results(results, 'category_evaluation')
    
    # 打印分类别对比
    evaluator.print_comparison_by_category(results, metric='fid')
    evaluator.print_comparison_by_category(results, metric='clip_score')
    
    print("\n" + "="*90)
    print("✅ 所有评测完成！")
    print("="*90)
    print("\n生成的文件:")
    print("  1. category_results.json - 完整JSON结果")
    print("  2. category_evaluation_detailed.csv - 所有类别的详细指标")
    print("  3. category_evaluation_summary.csv - 各模型的汇总统计")
    print("="*90)