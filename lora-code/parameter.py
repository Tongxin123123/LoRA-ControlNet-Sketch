import torch
from diffusers import UNet2DConditionModel
from peft import LoraConfig # <--- 核心修正1：只导入 LoraConfig

def calculate_lora_parameters():
    # --- 配置 ---
    # 使用您本地的、不带哈希值的模型路径
    base_model_id = r"C:\\Users\\12629\\.cache\\huggingface\\hub\\models--runwayml--stable-diffusion-v1-5"
    
    # 设置您训练时使用的rank
    lora_rank_to_check = 128

    print(f"--- 正在加载基础UNet模型: {base_model_id} ---")
    try:
        unet = UNet2DConditionModel.from_pretrained(base_model_id, subfolder="unet")
        print("✅ UNet加载成功。")
    except Exception as e:
        print(f"加载UNet时出错: {e}")
        print("提示：请确保 base_model_id 路径正确，并且其中包含 unet 子文件夹。")
        return

    # --- 计算总参数量 ---
    total_params = sum(p.numel() for p in unet.parameters())
    print(f"基础UNet模型的总参数量: {total_params:,}")

    # --- 定义LoRA配置并注入 ---
    print(f"\n--- 正在注入 Rank={lora_rank_to_check} 的LoRA模块 ---")
    lora_config = LoraConfig(
        r=lora_rank_to_check,
        lora_alpha=lora_rank_to_check,
        target_modules=["to_q", "to_v", "to_k", "to_out.0"],
    )
    
    # --- 核心修正2：在unet对象上直接调用add_adapter方法 ---
    unet.add_adapter(lora_config)
    print("✅ LoRA模块已成功注入。")

    # --- 计算可训练的参数量 ---
    trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    print(f"可训练的LoRA参数量: {trainable_params:,}")

    # --- 计算并打印定量分析结果 ---
    percentage = (trainable_params / total_params) * 100
    frozen_percentage = 100 - percentage

    print("\n--- 定量分析结果 ---")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"可训练参数占总参数的百分比: {percentage:.4f}%")
    print(f"被冻结的基础模型参数百分比: {frozen_percentage:.2f}%")

if __name__ == "__main__":
    calculate_lora_parameters()