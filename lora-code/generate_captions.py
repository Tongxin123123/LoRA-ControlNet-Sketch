import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import os
import json
from tqdm import tqdm

def generate_captions_for_metadata(metadata_input_path, metadata_output_path):
    """
    读取元数据JSONL文件，为其中的高质量图像生成BLIP描述，并保存更新后的元数据。

    Args:
        metadata_input_path (str): 包含图像路径但文本描述为空的JSONL文件路径。
        metadata_output_path (str): 保存更新后元数据（包含文本描述）的JSONL文件路径。
    """
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    # 检查是否有GPU可用，并移动模型到GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    print(f"BLIP模型已加载到: {device}")

    updated_metadata = []
    
    # 读取原始元数据
    with open(metadata_input_path, 'r', encoding='utf-8') as f_in:
        raw_metadata = [json.loads(line) for line in f_in]

    print(f"开始为 {len(raw_metadata)} 张图像生成描述...")
    for item in tqdm(raw_metadata, desc="生成图像描述"):
        image_path = item["image_path"]
        
        # 确保只为那些还没有文本描述的条目生成
        if item.get("text", ""): # 如果text字段已经存在且不为空，则跳过
            updated_metadata.append(item)
            continue

        try:
            raw_image = Image.open(image_path).convert("RGB")

            # 无条件图像字幕
            inputs = processor(raw_image, return_tensors="pt").to(device)
            # max_length=77 是 Stable Diffusion CLIP 编码器通常的最大 token 数
            # num_beams=5 提高生成质量，但会慢一些
            out = model.generate(**inputs, max_length=77, min_length=5, num_beams=5) 
            caption = processor.decode(out[0], skip_special_tokens=True)
            
            item["text"] = caption # 更新text字段
            updated_metadata.append(item)

        except Exception as e:
            print(f"处理图像 {image_path} 时发生错误: {e}")
            item["text"] = "" # 发生错误时，将文本设为空或特定错误标记
            updated_metadata.append(item)

    print(f"正在处理图片: {image_path}")
    # 保存更新后的元数据到新的文件
    with open(metadata_output_path, 'w', encoding='utf-8') as f_out:
        for item in updated_metadata:
            f_out.write(json.dumps(item, ensure_ascii=False) + '\n')

    print(f"\n图像描述生成完成！更新后的元数据已保存到: {metadata_output_path}")

# --- 使用示例 ---
if __name__ == "__main__":
    # 我们刚刚生成的元数据文件
    # 确保这个路径与你上一步脚本生成的路径一致
    input_metadata_path = r"F:\data\Object\sketchycoco_object_all_metadata.jsonl"
    
    # 生成带有描述的新元数据文件路径
    # 建议保存为一个新的文件，以便保留原始未带描述的版本
    output_metadata_path = r"F:\data\Object\sketchycoco_object_all_metadata_with_captions.jsonl"

    generate_captions_for_metadata(input_metadata_path, output_metadata_path)

    print("\n请确保你已经安装了必要的库：")
    print("pip install transformers accelerate Pillow")