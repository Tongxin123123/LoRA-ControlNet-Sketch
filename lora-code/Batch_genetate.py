import torch
from diffusers import (
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    StableDiffusionAdapterPipeline,
    T2IAdapter,
    StableDiffusionPipeline,
    AutoencoderKL,
    UNet2DConditionModel,
    DPMSolverMultistepScheduler,
)
from diffusers.pipelines.stable_diffusion import StableDiffusionSafetyChecker
from transformers import CLIPTextModel, CLIPTokenizer, CLIPImageProcessor, CLIPVisionModelWithProjection
from PIL import Image, ImageOps, ImageFilter
import os
import argparse
import json
from tqdm import tqdm
import warnings
import numpy as np

# ============ 屏蔽 Triton 警告 ============
warnings.filterwarnings("ignore", message="A matching Triton is not available, some optimizations will not be enabled")
warnings.filterwarnings("ignore", message="No module named 'triton'")
# ==========================================


# ============ 配置类 ============
class BatchConfig:
    # --- 运行模式，可选 ["t2i_adapter", "ip_adapter", "controlnet", "baseline"]
    # --- 你只需要修改这里来切换模型 ---
    method = "ip_adapter" # <--- 在这里切换 "t2i_adapter", "ip_adapter", "controlnet" 或 "baseline"

    # --- 模型路径 ---
    base_model_id = r"C:\Users\12629\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5"
    controlnet_id = r"C:\Users\12629\.cache\huggingface\hub\models--lllyasviel--sd-controlnet-scribble"
    adapter_id = "TencentARC/t2iadapter_sketch_sd15v2"
    ip_adapter_id = "h94/IP-Adapter"
    ip_adapter_subfolder = "models"
    ip_adapter_weight_name = "ip-adapter_sd15.bin"
    vae_path = r"F:\lora\vae\vae-ft-mse-840000-ema-pruned.safetensors"

    # --- 批量处理所需路径 (来自你的 ControlNet 脚本) ---
    metadata_paths = [
       r"F:\lora\split_categories\motorcycle.jsonl",      # 第1项
        r"F:\lora\split_categories\bicycle.jsonl",         # 第2项
        r"F:\lora\split_categories\car.jsonl",             # 第3项
        r"F:\lora\split_categories\cow.jsonl",
        r"F:\lora\split_categories\dog.jsonl",
        r"F:\lora\split_categories\elephant.jsonl",
        r"F:\lora\split_categories\giraffa.jsonl",
        r"F:\lora\split_categories\horse.jsonl",
        r"F:\lora\split_categories\hydrant.jsonl",
        r"F:\lora\split_categories\sheep.jsonl",
        r"F:\lora\split_categories\traffic_light.jsonl",
        r"F:\lora\split_categories\zebra.jsonl",
        r"F:\lora\split_categories\cat.jsonl",             # 第13项
        r"F:\lora\split_categories\airplane.jsonl",
    ]

    # --- 基础输出文件夹 (脚本会自动添加方法后缀) ---
    output_folder_bases = [
        r"F:\lora\batch_output_motorcycles",      # 第1项 (对应 motorcycle.jsonl)
        r"F:\lora\batch_output_bicycle",         # 第2项 (对应 bicycle.jsonl)
        r"F:\lora\batch_output_car",             # 第3项 (对应 car.jsonl)
        r"F:\lora\batch_output_cow",
        r"F:\lora\batch_output_dog",
        r"F:\lora\batch_output_elephant",
        r"F:\lora\batch_output_giraffa",
        r"F:\lora\batch_output_horse",
        r"F:\lora\batch_output_hydrant",
        r"F:\lora\batch_output_sheep",
        r"F:\lora\batch_output_traffic_light",
        r"F:\lora\batch_output_zebra",
        r"F:\lora\batch_output_cat",             # 第13项 (对应 cat.jsonl)
        r"F:\lora\batch_output_airplane",
    ]
    
    # --- Prompt 模板 ---
    prompt_prefix = "photorealistic, masterpiece, best quality, high detail,"
    prompt_suffix = ", detailed texture, studio lighting, (simple plain white background:1.2)"
    negative_prompt = (
        "close-up, cropped, only head, partial body, cut-off, deformed, blurry, "
        "cartoon, sketch, anime, painting, illustration, low quality, watermark, "
        "extra limbs, malformed, (cropped:1.5), (zoomed in:1.5), portrait"
    )

    # --- 推理参数 ---
    num_inference_steps = 20
    guidance_scale = 10.0
    controlnet_conditioning_scale = 0.75
    ip_adapter_scale = 0.6
    torch_dtype = torch.float16


config = BatchConfig()


# ============ 图像预处理函数 ============
def preprocess_input_image(image_path, method="controlnet"):
    """
    根据不同方法预处理输入图像
    - controlnet/ip_adapter: RGB 图像
    - t2i_adapter: 单通道灰度图（sketch）
    """
    # Baseline 模式不应该调用这个函数，但作为安全检查
    if method == "baseline":
        return None 
        
    with Image.open(image_path) as input_image:
        input_image = input_image.convert("RGB")
        input_image = ImageOps.exif_transpose(input_image)
        input_image = input_image.resize((512, 512), Image.Resampling.LANCZOS)
        
        # 对于 T2I-Adapter，需要转换为灰度图
        if method == "t2i_adapter":
            # 转换为灰度图
            input_image = input_image.convert("L")
            # 可选：应用边缘检测使 sketch 更明显
            # input_image = input_image.filter(ImageFilter.FIND_EDGES)
        
        # 创建白色背景
        if method == "t2i_adapter":
            padded_image = Image.new("L", (512, 512), 255)  # 灰度模式
        else:
            padded_image = Image.new("RGB", (512, 512), (255, 255, 255))
        
        paste_coords = ((512 - input_image.width) // 2, (512 - input_image.height) // 2)
        padded_image.paste(input_image, paste_coords)
        
        return padded_image


# ============ 主推理函数 ============
def run_batch_inference():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"--- 推理设备: {device}, 当前方法: {config.method} ---")

    # --- 统一加载文本和tokenizer ---
    tokenizer = CLIPTokenizer.from_pretrained(config.base_model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(config.base_model_id, subfolder="text_encoder", torch_dtype=config.torch_dtype)
    vae = AutoencoderKL.from_single_file(config.vae_path, torch_dtype=config.torch_dtype)
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        config.base_model_id, subfolder="scheduler", use_karras_sigmas=True
    )
    
    pipe = None
    image_encoder = None

    # --- 根据 method 选择不同模型 ---
    if config.method == "controlnet":
        print("加载 ControlNet 模型...")
        controlnet = ControlNetModel.from_pretrained(config.controlnet_id, torch_dtype=config.torch_dtype)
        unet = UNet2DConditionModel.from_pretrained(config.base_model_id, subfolder="unet", torch_dtype=config.torch_dtype)

        pipe = StableDiffusionControlNetPipeline(
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            unet=unet,
            controlnet=controlnet,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
        ).to(device)

    elif config.method == "t2i_adapter":
        print("加载 T2I-Adapter 模型...")
        adapter = T2IAdapter.from_pretrained(config.adapter_id, torch_dtype=config.torch_dtype).to(device)
        pipe = StableDiffusionAdapterPipeline.from_pretrained(
            config.base_model_id,
            adapter=adapter,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
            torch_dtype=config.torch_dtype,
        ).to(device)

    elif config.method == "ip_adapter":
        print("加载 IP-Adapter 模型...")
        pipe = StableDiffusionPipeline.from_pretrained(
            config.base_model_id,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
            torch_dtype=config.torch_dtype,
        ).to(device)
        
        image_encoder = CLIPVisionModelWithProjection.from_pretrained(
            config.ip_adapter_id,
            subfolder="models/image_encoder",
            torch_dtype=config.torch_dtype,
        ).to(device)
        
        pipe.load_ip_adapter(
            config.ip_adapter_id,
            subfolder=config.ip_adapter_subfolder,
            weight_name=config.ip_adapter_weight_name,
        )
        
        pipe.image_encoder = image_encoder
        pipe.feature_extractor = CLIPImageProcessor()
        pipe.set_ip_adapter_scale(config.ip_adapter_scale)

    # ============ 新增：Baseline 模型加载 ============
    elif config.method == "baseline":
        print("加载 Baseline (StableDiffusion) 模型...")
        pipe = StableDiffusionPipeline.from_pretrained(
            config.base_model_id,
            vae=vae,
            text_encoder=text_encoder,
            tokenizer=tokenizer,
            scheduler=scheduler,
            safety_checker=None,
            feature_extractor=None,
            requires_safety_checker=False,
            torch_dtype=config.torch_dtype,
        ).to(device)
    # ===============================================

    else:
        raise ValueError(f"未知方法: {config.method}")

    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("✅ xFormers 内存优化已启用")
    except Exception:
        print("⚠️ xFormers 未启用")
        
    
    # --- 遍历所有种类 ---
    if len(config.metadata_paths) != len(config.output_folder_bases):
        print("错误：metadata_paths 和 output_folder_bases 列表长度不匹配！")
        return

    for metadata_path, output_folder_base in zip(config.metadata_paths, config.output_folder_bases):
        
        output_folder = f"{output_folder_base}_{config.method}"
        
        if not os.path.exists(metadata_path):
            print(f"❌ 跳过 {metadata_path}，文件不存在")
            continue

        os.makedirs(output_folder, exist_ok=True)

        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = [json.loads(line) for line in f]

        print(f"\n--- 为 {os.path.basename(metadata_path)} 使用 {config.method} 生成 {len(metadata)} 张图 ---")
        print(f"--- 输出到: {output_folder} ---")

        for item in tqdm(metadata, desc=f"生成中 {os.path.basename(metadata_path)}"):
            sketch_path = item.get("sketch_path")
            original_caption = item.get("text", "an object")
            base_filename = os.path.basename(item.get("image_path"))
            output_image_path = os.path.join(output_folder, base_filename)

            # --- 修改：检查逻辑 ---
            # 1. 如果输出已存在，则跳过
            if os.path.exists(output_image_path):
                continue
            
            # 2. 如果不是 baseline，则必须检查 sketch_path
            if config.method != "baseline":
                if not sketch_path or not os.path.exists(sketch_path):
                    print(f"⚠️ 找不到 sketch_path {sketch_path} (方法: {config.method})，跳过")
                    continue
            # 3. 如果是 baseline，我们不需要 sketch_path，可以继续
            # --- 检查逻辑结束 ---

            final_prompt = f"{config.prompt_prefix}{original_caption}{config.prompt_suffix}"
            
            # --- 修改：预处理调用移入下面 ---
            # input_image_pil = preprocess_input_image(sketch_path, method=config.method)
            
            generator = torch.Generator(device=device)

            with torch.inference_mode(), torch.autocast(device, dtype=config.torch_dtype):
                result = None
                if config.method == "controlnet":
                    # 在这里预处理
                    input_image_pil = preprocess_input_image(sketch_path, method="controlnet")
                    result = pipe(
                        prompt=final_prompt,
                        image=input_image_pil,
                        negative_prompt=config.negative_prompt,
                        num_inference_steps=config.num_inference_steps,
                        guidance_scale=config.guidance_scale,
                        controlnet_conditioning_scale=config.controlnet_conditioning_scale,
                        width=512,
                        height=512,
                        generator=generator,
                    )
                elif config.method == "t2i_adapter":
                    # 在这里预处理
                    input_image_pil = preprocess_input_image(sketch_path, method="t2i_adapter")
                    result = pipe(
                        prompt=final_prompt,
                        image=input_image_pil,  # 现在是灰度图
                        negative_prompt=config.negative_prompt,
                        num_inference_steps=config.num_inference_steps,
                        guidance_scale=config.guidance_scale,
                        adapter_conditioning_scale=config.controlnet_conditioning_scale,
                        width=512,
                        height=512,
                        generator=generator,
                    )
                elif config.method == "ip_adapter":
                    # 在这里预处理
                    input_image_pil = preprocess_input_image(sketch_path, method="ip_adapter")
                    result = pipe(
                        prompt=final_prompt,
                        ip_adapter_image=input_image_pil,
                        negative_prompt=config.negative_prompt,
                        num_inference_steps=config.num_inference_steps,
                        guidance_scale=config.guidance_scale,
                        width=512,
                        height=512,
                        generator=generator,
                    )
                
                # ============ 新增：Baseline 推理 ============
                elif config.method == "baseline":
                    # Baseline 不需要 input_image_pil
                    result = pipe(
                        prompt=final_prompt,
                        negative_prompt=config.negative_prompt,
                        num_inference_steps=config.num_inference_steps,
                        guidance_scale=config.guidance_scale,
                        width=512,
                        height=512,
                        generator=generator,
                    )
                # ===============================================

            if result and hasattr(result, "images"):
                result.images[0].convert("RGB").save(output_image_path)
        
        print(f"✅ 完成: {output_folder}")

    print(f"\n--- {config.method} 批量生成完成！---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SOTA 批量推理脚本 (ControlNet / T2I-Adapter / IP-Adapter / Baseline)")
    args = parser.parse_args()
    run_batch_inference()