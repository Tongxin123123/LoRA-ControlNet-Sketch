import torch
from diffusers import (StableDiffusionControlNetPipeline, ControlNetModel,
                       UNet2DConditionModel, AutoencoderKL, DPMSolverMultistepScheduler)
from diffusers.pipelines.stable_diffusion import StableDiffusionSafetyChecker
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor
from PIL import Image, ImageOps
import os
# import argparse # <--- 不再需要，已删除
import json
from tqdm import tqdm

class BatchConfig:
    # --- 路径配置 (遵照您的设置) ---
    base_model_id = r"C:\Users\12629\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5"
    controlnet_id = r"C:\Users\12629\.cache\huggingface\hub\models--lllyasviel--sd-controlnet-scribble"
    vae_path = r"F:\lora\vae\vae-ft-mse-840000-ema-pruned.safetensors"
    
    # *** 您的 Rank 128 LoRA 路径 ***
    lora_weights_path = r"F:\lora\lora_output_rank128\final_lora.safetensors"

    # --- 批量处理所需路径 ---
    master_output_folder = r"F:\lora\batch_output_all_14_categories" 

    # --- 提示词模板 ---
    prompt_prefix = "photorealistic, masterpiece, best quality, high detail,"
    prompt_suffix = ", detailed texture, studio lighting, (simple plain white background:1.2)"

    # --- 生成参数 (保持您的原始设置不变) ---
    negative_prompt = "close-up, cropped, only head, Half an ear,partial body, cut-off, deformed, blurry,cartoon, sketch, anime, painting, illustration, unrealistic, low quality, watermark, extra limbs, malformed, deformed, cropped, zoomed in,(cropped:1.5), (zoomed in:1.5), close-up, portrait, partial body, ugly, deformed, blurry, low quality, watermark"
    num_inference_steps = 20
    guidance_scale = 10.0
    controlnet_conditioning_scale = 0.75
    torch_dtype = torch.float16

config = BatchConfig()

def preprocess_input_image(image_path):
    # (此函数保持不变)
    with Image.open(image_path) as input_image:
        input_image = input_image.convert("RGB")
        input_image = ImageOps.exif_transpose(input_image)
        
        input_image = input_image.resize((512, 512), Image.Resampling.LANCZOS)
        
        padded_image = Image.new("RGB", (512, 512), (255, 255, 255))
        paste_coords = ((512 - input_image.width) // 2, (512 - input_image.height) // 2)
        
        padded_image.paste(input_image, paste_coords)
        return padded_image


# *** 函数现在接受一个布尔值参数 ***
def run_batch_inference(use_lora: bool):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True

    # --- 动态设置文件夹后缀和模式 ---
    if use_lora:
        run_mode = "ControlNet + LoRA"
        output_suffix = "with_lora" # 文件夹后缀
    else:
        run_mode = "ControlNet Only (No LoRA)"
        output_suffix = "no_lora" # 文件夹后缀
        
    print(f"--- 启动模式: {run_mode} ---")
    print(f"--- 推理设备: {device}, 数据类型: {config.torch_dtype} ---")
    print(f"--- 主输出文件夹: {config.master_output_folder} ---")

    # *** 模型加载 (只加载一次) ***
    try:
        print("--- 正在预加载所有模型组件 (此过程仅一次) ---")
        tokenizer = CLIPTokenizer.from_pretrained(config.base_model_id, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(config.base_model_id, subfolder="text_encoder", torch_dtype=config.torch_dtype)
        controlnet = ControlNetModel.from_pretrained(config.controlnet_id, torch_dtype=config.torch_dtype)
        vae = AutoencoderKL.from_single_file(config.vae_path, torch_dtype=config.torch_dtype)
        
        unet = UNet2DConditionModel.from_pretrained(config.base_model_id, subfolder="unet", torch_dtype=config.torch_dtype)
        
        feature_extractor = CLIPImageProcessor.from_pretrained(config.base_model_id, subfolder="feature_extractor")
        safety_checker = StableDiffusionSafetyChecker.from_pretrained(config.base_model_id, subfolder="safety_checker", torch_dtype=config.torch_dtype)
        
        # *** 根据 "开关" 决定是否加载 LoRA ***
        if use_lora:
            if not os.path.exists(config.lora_weights_path):
                print(f"错误: LoRA 文件未找到: {config.lora_weights_path}")
                print("请在 BatchConfig 中检查 'lora_weights_path'。")
                return
            
            print(f"正在加载 LoRA 权重 (Rank 128): {config.lora_weights_path}")
            unet.load_attn_procs(config.lora_weights_path)
            print("✅ 所有模型和LoRA加载成功。")
        else:
            print("✅ 所有模型加载成功 (未加载 LoRA)。")
            
    except Exception as e:
        print(f"加载模型或LoRA时出错: {e}")
        return

    pipe = StableDiffusionControlNetPipeline(
        vae=vae, text_encoder=text_encoder, tokenizer=tokenizer,
        unet=unet, controlnet=controlnet,
        scheduler=DPMSolverMultistepScheduler.from_pretrained(config.base_model_id, subfolder="scheduler", use_karras_sigmas=True),
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
    ).to(device)
    
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("xFormers 内存优化已启用。")
    except Exception:
        print("警告：xFormers 未安装或不可用。")

    print("推理流程准备完毕。")

    # --- 1. 定义14个类别的元数据列表 ---
    metadata_paths = [
       
        r"F:\lora\split_categories\airplane.jsonl" # 假设飞机的路径
    ]

    print(f"\n--- 发现 {len(metadata_paths)} 个类别。开始批量处理 ({run_mode}) ---")

    # --- 2. 外层循环：遍历所有类别 ---
    for current_metadata_path in metadata_paths:
        
        # --- 3. 动态生成类别名称和输出文件夹 ---
        try:
            category_name = os.path.splitext(os.path.basename(current_metadata_path))[0]
        except Exception:
            print(f"路径 {current_metadata_path} 格式错误，跳过。")
            continue
        
        # *** 动态组合输出路径 (包含 'no_lora' 或 'with_lora') ***
        current_output_folder = os.path.join(config.master_output_folder, category_name, output_suffix)
        
        print(f"\n--- 正在处理类别: {category_name} ---")
        print(f"--- 输出将保存到: {current_output_folder} ---")

        # --- 批量处理核心逻辑 (保持不变) ---
        if not os.path.exists(current_metadata_path):
            print(f"错误：元数据文件不存在 at {current_metadata_path}，跳过此类别。")
            continue
            
        try:
            with open(current_metadata_path, 'r', encoding='utf-8') as f:
                metadata = [json.loads(line) for line in f]
        except Exception as e:
            print(f"读取元数据 {current_metadata_path} 时出错: {e}，跳过此类别。")
            continue
        
        os.makedirs(current_output_folder, exist_ok=True)
        
        print(f"--- 为 {len(metadata)} 条数据开始生成 ({category_name}) ---")
        for item in tqdm(metadata, desc=f"生成 {category_name}"):
            sketch_path = item.get("sketch_path")
            original_caption = item.get("text", "a cat") 
            base_filename = os.path.basename(item.get("image_path"))
            output_image_path = os.path.join(current_output_folder, base_filename)
            
            if not sketch_path or not os.path.exists(sketch_path):
                continue
            if os.path.exists(output_image_path):
                continue

            final_prompt = f"{config.prompt_prefix}{original_caption}{config.prompt_suffix}"
            
            input_image = preprocess_input_image(sketch_path)
            generator = torch.Generator(device=device) 

            with torch.inference_mode(), torch.autocast(device, dtype=config.torch_dtype):
                generated_images = pipe(
                    prompt=final_prompt,
                    image=input_image,
                    negative_prompt=config.negative_prompt,
                    num_inference_steps=config.num_inference_steps,
                    guidance_scale=config.guidance_scale,
                    controlnet_conditioning_scale=config.controlnet_conditioning_scale,
                    width=512,
                    height=512,
                    generator=generator,
                ).images

            if generated_images:
                generated_images[0].convert("RGB").save(output_image_path)
                
        print(f"--- 类别 {category_name} 处理完成 ---")
        
    print(f"\n--- 所有 {len(metadata_paths)} 个类别的批量生成全部完成！ ---")


if __name__ == "__main__":
    
    # --- !! 手动开关 !! ---
    #
    # 设置为 True  -> 运行 "with_lora" (加载LoRA)
    # 设置为 False -> 运行 "no_lora" (不加载LoRA)
    #
    USE_LORA_NOW = True
    #
    # ---------------------

    # (已移除所有 argparse 代码)
    print(f"--- 手动开关已设置: LoRA 模式 = {USE_LORA_NOW} ---")
    run_batch_inference(USE_LORA_NOW)