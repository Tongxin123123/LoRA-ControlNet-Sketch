import torch
from diffusers import StableDiffusionPipeline, UNet2DConditionModel, AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict # set_peft_model_state_dict 这个可能暂时用不上，但留着也没关系
import os

def setup_stable_diffusion_with_lora(
    model_id: str = "runwayml/stable-diffusion-v1-5", # 基础Stable Diffusion模型ID
    lora_rank: int = 4, # LoRA的秩，影响模型大小和表达能力，通常4-32
    lora_alpha: int = 4, # LoRA的缩放因子，通常与rank相同
    device: str = "cuda" # 运行设备 'cuda' 或 'cpu'
):
    """
    加载预训练的Stable Diffusion模型，并注入LoRA模块。

    Args:
        model_id (str): Hugging Face Hub上的Stable Diffusion模型ID。
        lora_rank (int): LoRA的秩，决定其参数量和表达能力。
        lora_alpha (int): LoRA的缩放因子。
        device (str): 运行模型所使用的设备 ('cuda' 或 'cpu')。

    Returns:
        tuple: 包含tokenizer, text_encoder, vae, unet (已注入LoRA)
    """
    print(f"--- 1. 加载 Stable Diffusion 模型组件 ({model_id}) ---")

    # 1. 加载 Tokenizer 和 Text Encoder (CLIP模型)
    # 用于将文本提示转换为模型可以理解的嵌入
    tokenizer = CLIPTokenizer.from_pretrained(model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(model_id, subfolder="text_encoder")

    # 2. 加载 Variational AutoEncoder (VAE)
    # 用于在高维图像像素空间和低维潜在空间之间进行转换
    vae = AutoencoderKL.from_pretrained(model_id, subfolder="vae")

    # 3. 加载 UNet (U-shaped Network)
    # 这是扩散模型的核心，负责根据潜在表示、时间步和文本嵌入预测噪声
    unet = UNet2DConditionModel.from_pretrained(model_id, subfolder="unet")

    print("模型组件加载完毕。")

    # 移动模型到指定设备 (GPU 或 CPU)
    print(f"--- 2. 将模型移动到 {device} ---")
    text_encoder.to(device)
    vae.to(device)
    unet.to(device)
    print("模型已移至设备。")

    print(f"--- 3. 注入 LoRA 到 UNet 模型 (rank={lora_rank}, alpha={lora_alpha}) ---")

    # 配置 LoRA
    # target_modules 定义了 LoRA 应该注入到 UNet 的哪些层。
    # 对于 Stable Diffusion UNet，通常是注意力机制中的 'q' (query) 和 'v' (value) 投影层，
    # 以及 'to_out.0' (输出投影层)，这些层是文本条件和图像特征交互的关键点。
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        init_lora_weights="gaussian", # 初始化 LoRA 权重的方式
        target_modules=["to_q", "to_v", "to_k", "to_out.0"], # 注意：这里通常包括 to_k, to_q, to_v, to_out.0
        # target_modules=["to_q", "to_v", "to_k"] 也可以，具体看微调目标
    )

    # 将 LoRA 配置添加到 UNet 模型中
    # unet 会被修改，其内部的 target_modules 会被 LoRA 包装器替换
    unet.add_adapter(lora_config)

    # 手动计算并打印可训练参数数量
    total_params = 0
    trainable_params = 0
    for name, param in unet.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()

    print(f"trainable params: {trainable_params} || all params: {total_params} || trainable%: {100 * trainable_params / total_params:.2f}%")

    print("LoRA 模块注入完成。")
    print("UNet 的大部分参数已被冻结，只训练 LoRA 层。")

    return tokenizer, text_encoder, vae, unet

if __name__ == "__main__":
    # 配置
    # 确保你的环境中有GPU，否则设置为'cpu'
    compute_device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # LoRA 参数
    lora_r = 4 # 秩
    lora_alpha_val = 4 # 缩放因子

    print(f"当前使用的设备: {compute_device}")
    
    # 调用函数设置模型
    tokenizer, text_encoder, vae, unet_with_lora = setup_stable_diffusion_with_lora(
        device=compute_device,
        lora_rank=lora_r,
        lora_alpha=lora_alpha_val
    )

    print("\n--- 模型设置成功！ ---")
    print("你可以使用这些模型组件进行后续的训练。")
    print(f"UNet (带有LoRA): {unet_with_lora.__class__.__name__}")
    # 注意：此时 unet_with_lora.peft_config 属性可能不直接存在，因为 add_adapter 不会返回一个PEFT模型对象
    # 更好的检查 LoRA 配置的方式是 unet_with_lora.peft_config (如果 peft 版本支持) 或检查其内部模块
    # 但我们已经打印了可训练参数，这足够确认 LoRA 注入成功了