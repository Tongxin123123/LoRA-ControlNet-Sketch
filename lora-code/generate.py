"""
多模型对比推理：输入草图，生成5种模型的输出
- Baseline (Stable Diffusion)
- ControlNet
- ControlNet + LoRA
- T2I-Adapter
- IP-Adapter
"""

import os
import torch
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionControlNetPipeline,
    ControlNetModel,
    T2IAdapter,
    StableDiffusionAdapterPipeline,
    AutoPipelineForText2Image,
)
from transformers import CLIPVisionModelWithProjection
from diffusers.utils import load_image
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')


class MultiModelInference:
    def __init__(
        self,
        base_model_path=r"C:\Users\12629\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5",
        controlnet_path=r"C:\Users\12629\.cache\huggingface\hub\models--lllyasviel--sd-controlnet-scribble",
        lora_path=r"F:\lora\lora_output_rank128\final_lora.safetensors",
        t2i_adapter_path="TencentARC/t2iadapter_sketch_sd15v2",
        ip_adapter_path="h94/IP-Adapter",
        ip_adapter_subfolder="models",
        ip_adapter_weight_name="ip-adapter_sd15.bin",
        device="cuda",
    ):
        self.device = device
        self.base_model_path = base_model_path
        self.lora_path = lora_path
        
        print("Loading models...")
        
        # 1. Baseline: Stable Diffusion (text-only)
        print("  - Loading Baseline SD...")
        self.pipe_baseline = StableDiffusionPipeline.from_pretrained(
            base_model_path,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(device)
        
        # 2. ControlNet
        print("  - Loading ControlNet...")
        controlnet = ControlNetModel.from_pretrained(
            controlnet_path,
            torch_dtype=torch.float16,
        )
        self.pipe_controlnet = StableDiffusionControlNetPipeline.from_pretrained(
            base_model_path,
            controlnet=controlnet,
            torch_dtype=torch.float16,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(device)
        
        # 3. ControlNet + LoRA
        print("  - Loading ControlNet + LoRA...")
        if lora_path and os.path.exists(lora_path):
            controlnet_lora = ControlNetModel.from_pretrained(
                controlnet_path,
                torch_dtype=torch.float16,
            )
            self.pipe_controlnet_lora = StableDiffusionControlNetPipeline.from_pretrained(
                base_model_path,
                controlnet=controlnet_lora,
                torch_dtype=torch.float16,
                safety_checker=None,
                requires_safety_checker=False,
            ).to(device)
            # 加载 LoRA 权重
            from safetensors.torch import load_file
            lora_state_dict = load_file(lora_path)
            # 尝试加载到 UNet (使用 strict=False 允许部分匹配)
            missing, unexpected = self.pipe_controlnet_lora.unet.load_state_dict(lora_state_dict, strict=False)
            print(f"    LoRA loaded: {len(lora_state_dict)} keys")
            if missing:
                print(f"    Missing keys: {len(missing)}")
            if unexpected:
                print(f"    Unexpected keys: {len(unexpected)}")
        else:
            print(f"    Warning: LoRA path not found: {lora_path}")
            self.pipe_controlnet_lora = None
        
        # 4. T2I-Adapter
        print("  - Loading T2I-Adapter...")
        try:
            # 尝试不同的 T2I-Adapter 版本
            adapter_paths = [
                "TencentARC/t2iadapter_sketch_sd15v2",
                "TencentARC/t2i-adapter-sketch-sdxl-1.0",
                "TencentARC/t2iadapter_sketch_sd14v1",
            ]
            
            adapter_loaded = False
            for adapter_path in adapter_paths:
                try:
                    adapter = T2IAdapter.from_pretrained(
                        adapter_path,
                        torch_dtype=torch.float16,
                    )
                    self.pipe_t2i = StableDiffusionAdapterPipeline.from_pretrained(
                        base_model_path,
                        adapter=adapter,
                        torch_dtype=torch.float16,
                        safety_checker=None,
                        requires_safety_checker=False,
                    ).to(device)
                    print(f"    Loaded T2I-Adapter: {adapter_path}")
                    adapter_loaded = True
                    break
                except Exception as e:
                    continue
            
            if not adapter_loaded:
                print("    Warning: Could not load any T2I-Adapter")
                self.pipe_t2i = None
                
        except Exception as e:
            print(f"    Warning: T2I-Adapter loading failed: {e}")
            self.pipe_t2i = None
        
        # 5. IP-Adapter
        print("  - Loading IP-Adapter...")
        try:
            self.pipe_ip = StableDiffusionPipeline.from_pretrained(
                base_model_path,
                torch_dtype=torch.float16,
                safety_checker=None,
                requires_safety_checker=False,
            ).to(device)
            
            # 尝试加载 IP-Adapter
            try:
                self.pipe_ip.load_ip_adapter(
                    ip_adapter_path,
                    subfolder=ip_adapter_subfolder,
                    weight_name=ip_adapter_weight_name,
                )
                print(f"    IP-Adapter loaded successfully")
            except Exception as e:
                print(f"    Warning: IP-Adapter weights loading failed: {e}")
                print(f"    Will use base pipeline without IP-Adapter")
                
        except Exception as e:
            print(f"    Warning: IP-Adapter pipeline failed: {e}")
            self.pipe_ip = None
        
        print("All models loaded!\n")
    
    def generate_all(
        self,
        sketch_path,
        prompt,
        negative_prompt="low quality, blurry, distorted",
        num_inference_steps=50,
        guidance_scale=7.5,
        seed=42,
        output_dir="comparison_results",
    ):
        """
        对比生成所有模型的输出
        
        Args:
            sketch_path: 草图路径
            prompt: 文本提示词
            negative_prompt: 负面提示词
            num_inference_steps: 推理步数
            guidance_scale: CFG scale
            seed: 随机种子
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # 加载草图
        sketch = load_image(sketch_path).convert("RGB")
        sketch = sketch.resize((512, 512))
        
        generator = torch.Generator(device=self.device).manual_seed(seed)
        results = {}
        
        # 1. Baseline (不使用草图)
        print("Generating: Baseline SD...")
        with torch.no_grad():
            output = self.pipe_baseline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]
            results["baseline"] = output
            output.save(os.path.join(output_dir, "baseline.png"))
        
        # 2. ControlNet
        print("Generating: ControlNet...")
        with torch.no_grad():
            output = self.pipe_controlnet(
                prompt=prompt,
                image=sketch,
                negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
            ).images[0]
            results["controlnet"] = output
            output.save(os.path.join(output_dir, "controlnet.png"))
        
        # 3. ControlNet + LoRA
        if self.pipe_controlnet_lora is not None:
            print("Generating: ControlNet + LoRA...")
            with torch.no_grad():
                output = self.pipe_controlnet_lora(
                    prompt=prompt,
                    image=sketch,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                ).images[0]
                results["controlnet_lora"] = output
                output.save(os.path.join(output_dir, "controlnet_lora.png"))
        
        # 4. T2I-Adapter
        if self.pipe_t2i is not None:
            print("Generating: T2I-Adapter...")
            with torch.no_grad():
                output = self.pipe_t2i(
                    prompt=prompt,
                    image=sketch,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                ).images[0]
                results["t2i_adapter"] = output
                output.save(os.path.join(output_dir, "t2i_adapter.png"))
        
        # 5. IP-Adapter
        if self.pipe_ip is not None:
            print("Generating: IP-Adapter...")
            with torch.no_grad():
                # IP-Adapter 使用草图作为图像引导
                output = self.pipe_ip(
                    prompt=prompt,
                    ip_adapter_image=sketch,
                    negative_prompt=negative_prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                    generator=generator,
                ).images[0]
                results["ip_adapter"] = output
                output.save(os.path.join(output_dir, "ip_adapter.png"))
        
        # 保存草图
        sketch.save(os.path.join(output_dir, "input_sketch.png"))
        
        # 生成对比图
        self.create_comparison_grid(sketch, results, output_dir)
        
        print(f"\nAll results saved to: {output_dir}")
        return results
    
    def create_comparison_grid(self, sketch, results, output_dir):
        """创建对比网格图"""
        n_models = len(results) + 1  # +1 for input sketch
        fig, axes = plt.subplots(1, n_models, figsize=(4*n_models, 4))
        
        # 输入草图
        axes[0].imshow(sketch)
        axes[0].set_title("Input Sketch", fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # 各模型输出
        for idx, (model_name, image) in enumerate(results.items(), 1):
            axes[idx].imshow(image)
            title = model_name.replace('_', ' ').title()
            axes[idx].set_title(title, fontsize=12, fontweight='bold')
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "comparison_grid.png"), dpi=150, bbox_inches='tight')
        plt.close()
        print("Comparison grid saved!")


# -------------------- 使用示例 --------------------
if __name__ == "__main__":
    # 配置路径
    SKETCH_PATH = r"F:\data\Object\Sketch\train\17\46260.png"  # 输入草图路径
    PROMPT = "a cute cat sitting on a sofa, photorealistic, high quality"
    
    # 初始化推理器（使用默认路径）
    inferencer = MultiModelInference(
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    
    # 生成对比结果
    results = inferencer.generate_all(
        sketch_path=SKETCH_PATH,
        prompt=PROMPT,
        negative_prompt="low quality, blurry, distorted, ugly",
        num_inference_steps=50,
        guidance_scale=7.5,
        seed=42,
        output_dir="comparison_results",
    )
    
    print("\n✅ Generation completed!")
    print("Results:")
    for model_name in results.keys():
        print(f"  - {model_name}")