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
1
class NumpyEncoder(json.JSONEncoder):
    """ 自定义JSON编码器，用于处理Numpy类型 """
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NumpyEncoder, self).default(obj)
class ImageGenerationEvaluator:
    """
    图像生成模型综合评测工具
    支持: CLIP Score, FID, IS, LPIPS, SSIM, PSNR等指标
    """
    
    def __init__(self, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        print(f"使用设备: {self.device}")
        
        # 加载CLIP模型
        print("加载CLIP模型...")
        self.clip_model, self.clip_preprocess = clip.load("ViT-B/32", device=device)
        
        # 加载Inception V3模型（用于FID和IS）
        print("加载Inception模型...")
        self.inception_model = inception_v3(pretrained=True, transform_input=False)
        self.inception_model.fc = torch.nn.Identity()
        self.inception_model = self.inception_model.to(device)
        self.inception_model.eval()
        
        # 加载LPIPS模型
        print("加载LPIPS模型...")
        self.lpips_model = lpips.LPIPS(net='alex').to(device)
        
        # 图像预处理
        self.inception_transform = transforms.Compose([
            transforms.Resize(299),
            transforms.CenterCrop(299),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
    def load_jsonl_data(self, jsonl_path):
        """
        从JSONL文件加载数据
        返回: [(image_path, prompt, sketch_path), ...]
        """
        data = []
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line.strip())
                
                # 提取原图路径（image_path字段）
                image_path = item.get('image_path')
                
                # 提取草图路径（sketch_path字段，可选）
                sketch_path = item.get('sketch_path', '')
                
                # 提取提示词（可能的字段名）
                prompt = item.get('text') or item.get('caption') or item.get('prompt') or ''
                
                if image_path:
                    data.append((image_path, prompt, sketch_path))
        
        print(f"  示例数据: image_path={data[0][0] if data else 'N/A'}")
        print(f"  示例提示词: {data[0][1][:50] if data and data[0][1] else 'N/A'}...")
        return data
    
    def match_generated_images(self, generated_dir, jsonl_data):
        """
        匹配生成的图像与JSONL数据
        返回: [(generated_path, original_path, prompt), ...]
        """
        matched_data = []
        generated_files = {}
        
        # 获取所有生成的图像
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            for img_path in Path(generated_dir).glob(ext):
                # 提取基础文件名（不含扩展名）
                base_name = img_path.stem
                generated_files[base_name] = str(img_path)
        
        print(f"在 {generated_dir} 中找到 {len(generated_files)} 张生成的图像")
        
        # 匹配
        for original_path, prompt, sketch_path in jsonl_data:
            original_name = Path(original_path).stem
            
            # 尝试直接匹配
            if original_name in generated_files:
                matched_data.append((
                    generated_files[original_name],
                    original_path,
                    prompt
                ))
        
        print(f"成功匹配 {len(matched_data)}/{len(jsonl_data)} 张图像")
        
        if len(matched_data) == 0 and len(generated_files) > 0:
            print("⚠️  警告：没有匹配到任何图像！")
            print(f"  生成图像示例: {list(generated_files.keys())[:3]}")
            print(f"  原始图像示例: {[Path(d[0]).stem for d in jsonl_data[:3]]}")
        
        return matched_data[:500]  # 限制最多500张
    
    def calculate_clip_score(self, matched_data):
        """
        计算CLIP Score
        matched_data: [(generated_path, original_path, prompt), ...]
        """
        scores = []
        
        for gen_path, _, prompt in tqdm(matched_data, desc="计算CLIP Score"):
            try:
                image = Image.open(gen_path).convert('RGB')
                image_input = self.clip_preprocess(image).unsqueeze(0).to(self.device)
                text = clip.tokenize([prompt], truncate=True).to(self.device)
                
                with torch.no_grad():
                    image_features = self.clip_model.encode_image(image_input)
                    text_features = self.clip_model.encode_text(text)
                    
                    # 归一化
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    
                    # 计算余弦相似度
                    score = (image_features @ text_features.T).item()
                    scores.append(score)
            except Exception as e:
                print(f"处理 {gen_path} 时出错: {e}")
                continue
        
        return {
            'mean': np.mean(scores) if scores else 0,
            'std': np.std(scores) if scores else 0,
            'count': len(scores)
        }
    
    def get_inception_features(self, image_paths):
        """提取Inception特征（用于FID计算）"""
        features = []
        
        for img_path in tqdm(image_paths, desc="提取Inception特征"):
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.inception_transform(image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    feat = self.inception_model(image_tensor)
                    features.append(feat.cpu().numpy())
            except Exception as e:
                print(f"处理 {img_path} 时出错: {e}")
                continue
        
        if not features:
            return None
        return np.concatenate(features, axis=0)
    
    def calculate_fid(self, real_features, generated_features):
        """计算FID分数"""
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
        """计算Inception Score"""
        inception_full = inception_v3(pretrained=True, transform_input=False).to(self.device)
        inception_full.eval()
        
        preds = []
        for img_path in tqdm(image_paths, desc="计算IS"):
            try:
                image = Image.open(img_path).convert('RGB')
                image_tensor = self.inception_transform(image).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    pred = torch.nn.functional.softmax(inception_full(image_tensor), dim=1)
                    preds.append(pred.cpu().numpy())
            except Exception as e:
                print(f"处理 {img_path} 时出错: {e}")
                continue
        
        if not preds:
            return {'mean': 0, 'std': 0}
            
        preds = np.concatenate(preds, axis=0)
        
        # 计算IS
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
        """计算LPIPS（感知相似度）"""
        scores = []
        
        for gen_path, orig_path, _ in tqdm(matched_data, desc="计算LPIPS"):
            try:
                gen_img = Image.open(gen_path).convert('RGB')
                orig_img = Image.open(orig_path).convert('RGB')
                
                # 调整大小以匹配
                size = min(gen_img.size[0], orig_img.size[0]), min(gen_img.size[1], orig_img.size[1])
                gen_img = gen_img.resize(size)
                orig_img = orig_img.resize(size)
                
                gen_tensor = transforms.ToTensor()(gen_img).unsqueeze(0).to(self.device)
                orig_tensor = transforms.ToTensor()(orig_img).unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    dist = self.lpips_model(gen_tensor, orig_tensor)
                    scores.append(dist.item())
            except Exception as e:
                print(f"处理 {gen_path} 时出错: {e}")
                continue
        
        return {
            'mean': np.mean(scores) if scores else 0,
            'std': np.std(scores) if scores else 0,
            'count': len(scores)
        }
    
    def calculate_ssim_psnr(self, matched_data):
        """计算SSIM和PSNR"""
        ssim_scores = []
        psnr_scores = []
        
        for gen_path, orig_path, _ in tqdm(matched_data, desc="计算SSIM/PSNR"):
            try:
                gen_img = np.array(Image.open(gen_path).convert('RGB'))
                orig_img = np.array(Image.open(orig_path).convert('RGB'))
                
                # 调整大小以匹配
                if gen_img.shape != orig_img.shape:
                    from skimage.transform import resize
                    target_shape = orig_img.shape
                    gen_img = (resize(gen_img, target_shape, anti_aliasing=True) * 255).astype(np.uint8)
                
                # 计算SSIM
                ssim_score = ssim(orig_img, gen_img, multichannel=True, 
                                 channel_axis=2, data_range=255)
                ssim_scores.append(ssim_score)
                
                # 计算PSNR
                psnr_score = psnr(orig_img, gen_img, data_range=255)
                psnr_scores.append(psnr_score)
            except Exception as e:
                print(f"处理 {gen_path} 时出错: {e}")
                continue
        
        return {
            'ssim': {
                'mean': np.mean(ssim_scores) if ssim_scores else 0, 
                'std': np.std(ssim_scores) if ssim_scores else 0,
                'count': len(ssim_scores)
            },
            'psnr': {
                'mean': np.mean(psnr_scores) if psnr_scores else 0, 
                'std': np.std(psnr_scores) if psnr_scores else 0,
                'count': len(psnr_scores)
            }
        }
    
    def evaluate_single_category(self, jsonl_path, generated_dir, original_base_dir=None):
        """
        评测单个类别
        """
        print(f"\n{'='*60}")
        print(f"处理类别: {Path(jsonl_path).stem}")
        print(f"生成图像目录: {generated_dir}")
        print(f"{'='*60}")
        
        # 加载JSONL数据
        jsonl_data = self.load_jsonl_data(jsonl_path)
        print(f"从JSONL加载了 {len(jsonl_data)} 条数据")
        
        # 如果提供了原始图像基础目录，则更新路径
        if original_base_dir:
            jsonl_data = [(os.path.join(original_base_dir, os.path.basename(img)), prompt) 
                         for img, prompt in jsonl_data]
        
        # 匹配生成的图像
        matched_data = self.match_generated_images(generated_dir, jsonl_data)
        
        if not matched_data:
            print("❌ 没有匹配到任何图像，跳过此类别")
            return None
        
        results = {}
        
        # 1. CLIP Score
        print("\n[1/5] 计算CLIP Score...")
        results['clip_score'] = self.calculate_clip_score(matched_data)
        
        # 2. FID
        print("\n[2/5] 计算FID...")
        gen_paths = [item[0] for item in matched_data]
        orig_paths = [item[1] for item in matched_data]
        
        gen_features = self.get_inception_features(gen_paths)
        orig_features = self.get_inception_features(orig_paths)
        results['fid'] = self.calculate_fid(orig_features, gen_features)
        
        # 3. Inception Score
        print("\n[3/5] 计算Inception Score...")
        results['inception_score'] = self.calculate_inception_score(gen_paths)
        
        # 4. LPIPS
        print("\n[4/5] 计算LPIPS...")
        results['lpips'] = self.calculate_lpips(matched_data)
        
        # 5. SSIM和PSNR
        print("\n[5/5] 计算SSIM和PSNR...")
        results.update(self.calculate_ssim_psnr(matched_data))
        
        print(f"\n✅ 类别 {Path(jsonl_path).stem} 评测完成")
        return results
    
    def evaluate_all_models(self, jsonl_paths, output_dirs_dict, original_base_dir=None):
        """
        评测所有模型
        
        参数:
        - jsonl_paths: JSONL文件路径列表
        - output_dirs_dict: 字典，键为模型名称，值为输出目录列表
          例如: {
              'baseline': [dir1, dir2, ...],
              'lora': [dir1, dir2, ...],
              ...
          }
        - original_base_dir: 原始图像的基础目录（可选）
        """
        all_results = {}
        
        for model_name, output_dirs in output_dirs_dict.items():
            print(f"\n{'#'*70}")
            print(f"# 评测模型: {model_name.upper()}")
            print(f"{'#'*70}")
            
            model_results = {}
            
            for jsonl_path, output_dir in zip(jsonl_paths, output_dirs):
                category = Path(jsonl_path).stem
                
                try:
                    results = self.evaluate_single_category(
                        jsonl_path, 
                        output_dir,
                        original_base_dir
                    )
                    
                    if results:
                        model_results[category] = results
                except Exception as e:
                    print(f"❌ 评测类别 {category} 时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
            
            # 计算平均指标
            if model_results:
                avg_results = self.calculate_average_metrics(model_results)
                model_results['average'] = avg_results
                print(f"\n✅ 模型 {model_name} 所有类别评测完成")
            else:
                print(f"\n❌ 模型 {model_name} 没有成功评测任何类别")
            
            all_results[model_name] = model_results
        
        return all_results
    
    def calculate_average_metrics(self, category_results):
        """计算所有类别的平均指标"""
        avg = {}
        
        # 收集所有指标
        all_clip = [r['clip_score']['mean'] for r in category_results.values() 
                   if 'clip_score' in r and r['clip_score']['mean'] > 0]
        all_fid = [r['fid'] for r in category_results.values() 
                  if 'fid' in r and r['fid'] is not None]
        all_is = [r['inception_score']['mean'] for r in category_results.values() 
                 if 'inception_score' in r and r['inception_score']['mean'] > 0]
        all_lpips = [r['lpips']['mean'] for r in category_results.values() 
                    if 'lpips' in r and r['lpips']['mean'] > 0]
        all_ssim = [r['ssim']['mean'] for r in category_results.values() 
                   if 'ssim' in r and r['ssim']['mean'] > 0]
        all_psnr = [r['psnr']['mean'] for r in category_results.values() 
                   if 'psnr' in r and r['psnr']['mean'] > 0]
        
        # 计算平均值
        if all_clip:
            avg['clip_score'] = {'mean': np.mean(all_clip), 'std': np.std(all_clip)}
        if all_fid:
            avg['fid'] = {'mean': np.mean(all_fid), 'std': np.std(all_fid)}
        if all_is:
            avg['inception_score'] = {'mean': np.mean(all_is), 'std': np.std(all_is)}
        if all_lpips:
            avg['lpips'] = {'mean': np.mean(all_lpips), 'std': np.std(all_lpips)}
        if all_ssim:
            avg['ssim'] = {'mean': np.mean(all_ssim), 'std': np.std(all_ssim)}
        if all_psnr:
            avg['psnr'] = {'mean': np.mean(all_psnr), 'std': np.std(all_psnr)}
        
        return avg
    
    def save_results(self, results, output_file='evaluation_results.json'):
        """保存结果到JSON文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            # 关键修改：添加 cls=NumpyEncoder
            json.dump(results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
        print(f"\n💾 结果已保存到: {output_file}")
    
    def print_comparison_table(self, results):
        """打印比较表格"""
        print("\n" + "="*90)
        print(" "*30 + "模型评测结果对比")
        print("="*90)
        
        model_names = list(results.keys())
        
        # 提取平均结果
        avg_results = {name: results[name].get('average', {}) 
                      for name in model_names}
        
        # 打印表格
        metrics = [
            ('CLIP Score', 'clip_score', '↑ 越高越好', True),
            ('FID', 'fid', '↓ 越低越好', False),
            ('Inception Score', 'inception_score', '↑ 越高越好', True),
            ('LPIPS', 'lpips', '↓ 越低越好', False),
            ('SSIM', 'ssim', '↑ 越高越好', True),
            ('PSNR (dB)', 'psnr', '↑ 越高越好', True),
        ]
        
        for metric_name, key, direction, is_higher_better in metrics:
            print(f"\n{metric_name} {direction}:")
            print("-" * 90)
            
            values = {}
            for name in model_names:
                metric_data = avg_results[name].get(key, {})
                if isinstance(metric_data, dict):
                    mean = metric_data.get('mean', None)
                    std = metric_data.get('std', 0)
                    if mean is not None and mean > 0:
                        values[name] = (mean, std)
            
            # 找到最好的值
            if values:
                if is_higher_better:
                    best_model = max(values.keys(), key=lambda x: values[x][0])
                else:
                    best_model = min(values.keys(), key=lambda x: values[x][0])
                
                for name in model_names:
                    if name in values:
                        mean, std = values[name]
                        best_marker = " ⭐" if name == best_model else ""
                        print(f"  {name:20s}: {mean:8.4f} ± {std:6.4f}{best_marker}")
                    else:
                        print(f"  {name:20s}: {'N/A':>8s}")
        
        print("\n" + "="*90)
        print("⭐ = 最佳表现")
        print("="*90)
    
    def export_to_csv(self, results, output_file='evaluation_results.csv'):
        """导出结果到CSV文件"""
        rows = []
        
        for model_name, model_data in results.items():
            avg = model_data.get('average', {})
            
            row = {'Model': model_name}
            
            # 添加各项指标
            for metric in ['clip_score', 'fid', 'inception_score', 'lpips', 'ssim', 'psnr']:
                if metric in avg:
                    if isinstance(avg[metric], dict):
                        row[f'{metric}_mean'] = avg[metric].get('mean', 'N/A')
                        row[f'{metric}_std'] = avg[metric].get('std', 'N/A')
                    else:
                        row[f'{metric}'] = avg[metric]
                else:
                    row[f'{metric}_mean'] = 'N/A'
                    row[f'{metric}_std'] = 'N/A'
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"📊 结果已导出到CSV: {output_file}")


# ============================================================================
# 主程序
# ============================================================================
if __name__ == "__main__":
    print("="*90)
    print(" "*25 + "图像生成模型评测系统")
    print("="*90)
    
    # 定义JSONL文件路径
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
    
    # 定义类别列表
    categories = [
        "motorcycle", "bicycle", "car", "cow", "dog", "elephant",
        "giraffa", "horse", "hydrant", "sheep", "traffic_light",
        "zebra", "cat", "airplane"
    ]
    
    # 定义输出目录（按模型分类）
    # 路径格式: F:\lora\batch_output_{模型名}\batch_output_{类别}_{模型名}
    output_dirs_dict = {
        'baseline': [rf"F:\lora\batch_output_baseline\batch_output_{cat}_baseline" for cat in categories],
        'lora': [rf"F:\lora\batch_output_lora\batch_output_{cat}_lora" for cat in categories],
        'nolora': [rf"F:\lora\batch_output_nolora\batch_output_{cat}_nolora" for cat in categories],
        't2i_adapter': [rf"F:\lora\batch_output_t2i_adapter\batch_output_{cat}_t2i_adapter" for cat in categories],
    }
    
    print(f"\n待评测模型: {', '.join(output_dirs_dict.keys())}")
    print(f"类别数量: {len(categories)}")
    print(f"总评测任务数: {len(output_dirs_dict) * len(categories)}")
    print("\n" + "="*90)
    
    # 创建评测器
    evaluator = ImageGenerationEvaluator()
    
    # 运行评测
    print("\n开始评测...")
    results = evaluator.evaluate_all_models(
        jsonl_paths=jsonl_paths,
        output_dirs_dict=output_dirs_dict,
        original_base_dir=None  # 如果原始图像不在JSONL中的路径，可以指定基础目录
    )
    
    # 保存结果
    print("\n" + "="*90)
    print("保存评测结果...")
    evaluator.save_results(results, 'model_comparison_results.json')
    evaluator.export_to_csv(results, 'model_comparison_results.csv')
    
    # 打印对比表格
    evaluator.print_comparison_table(results)
    
    print("\n" + "="*90)
    print("✅ 所有评测任务完成！")
    print("="*90)