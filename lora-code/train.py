import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import json
import os
from tqdm.auto import tqdm
import argparse
from contextlib import nullcontext
import itertools

from diffusers import StableDiffusionPipeline, UNet2DConditionModel, AutoencoderKL, ControlNetModel, DDPMScheduler
from transformers import CLIPTextModel, CLIPTokenizer
from peft import LoraConfig, get_peft_model_state_dict, get_peft_model
import safetensors.torch

from accelerate import Accelerator

class TrainingConfig:
    model_id = r"C:\Users\12629\.cache\huggingface\hub\models--runwayml--stable-diffusion-v1-5"
    controlnet_id = r"C:\Users\12629\.cache\huggingface\hub\models--lllyasviel--sd-controlnet-scribble"
    metadata_path = r"F:\data\Object\sketchycoco_object_all_metadata_with_captions.jsonl"
    output_dir = "lora_output_rank128"

    image_size = 512
    train_batch_size = 8
    gradient_accumulation_steps = 1
    num_train_epochs = 1
    learning_rate = 1e-4
    lr_scheduler_type = "cosine_annealing"
    num_warmup_steps = 500
    mixed_precision = "fp16"
    seed = 42
    num_workers = 4

    lora_rank = 128
    lora_alpha = 128

    log_file_name = "training_log_r128_unet_controlnet.jsonl"

config = TrainingConfig()

class SketchyCocoDataset(Dataset):
    def __init__(self, metadata_path: str, image_size: int = 512):
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
        self.data = []
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f: self.data.append(json.loads(line))
        self.data = [item for item in self.data if item.get('text') and os.path.exists(item['image_path']) and os.path.exists(item['edge_path'])]
        if not self.data: raise ValueError("No valid training data found, please check metadata and paths.")
        print(f"Successfully loaded {len(self.data)} valid data records.")
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.LANCZOS),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
    def __len__(self): return len(self.data)
    def __getitem__(self, idx: int):
        item = self.data[idx]
        image = self.transform(Image.open(item['image_path']).convert("RGB"))
        edge_image = self.transform(Image.open(item['edge_path']).convert("RGB"))
        return {"pixel_values": image, "conditioning_pixel_values": edge_image, "caption": item['text']}

def collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    conditioning_pixel_values = torch.stack([example["conditioning_pixel_values"] for example in examples])
    captions = [example["caption"] for example in examples]
    return {"pixel_values": pixel_values, "conditioning_pixel_values": conditioning_pixel_values, "caption": captions}

def train(args):
    accelerator = Accelerator(mixed_precision=config.mixed_precision, gradient_accumulation_steps=config.gradient_accumulation_steps)
    if torch.cuda.is_available() and accelerator.is_main_process:
        print(f"\n--- GPU/CUDA Status ---\nGPU Count: {accelerator.num_processes}, Device: {accelerator.device}\n--- Check Complete ---\n")
    if config.seed is not None: torch.manual_seed(config.seed)
    if accelerator.is_main_process: os.makedirs(config.output_dir, exist_ok=True)

    tokenizer = CLIPTokenizer.from_pretrained(config.model_id, subfolder="tokenizer")
    text_encoder = CLIPTextModel.from_pretrained(config.model_id, subfolder="text_encoder")
    vae = AutoencoderKL.from_pretrained(config.model_id, subfolder="vae")
    unet = UNet2DConditionModel.from_pretrained(config.model_id, subfolder="unet")
    controlnet = ControlNetModel.from_pretrained(config.controlnet_id)

    lora_target_modules = [
        "to_q", "to_v", "to_k", "to_out.0",
        "proj_in", "proj_out",
        "ff.net.0.proj", "ff.net.2.proj"
    ]

    lora_config_obj = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        init_lora_weights="gaussian",
        target_modules=lora_target_modules
    )

    unet.add_adapter(lora_config_obj)
    controlnet = get_peft_model(controlnet, lora_config_obj)

    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    unet_lora_params = [param for param in unet.parameters() if param.requires_grad]
    controlnet_lora_params = [param for param in controlnet.parameters() if param.requires_grad]

    if accelerator.is_main_process:
        print(f"\n--- Parameter Status ---\nUNet LoRA Params: {len(unet_lora_params)}\nControlNet LoRA Params: {len(controlnet_lora_params)}\n--- Check Complete ---\n")

    optimizer = torch.optim.AdamW(
        itertools.chain(unet_lora_params, controlnet_lora_params),
        lr=config.learning_rate
    )

    noise_scheduler = DDPMScheduler.from_pretrained(config.model_id, subfolder="scheduler")

    train_dataset = SketchyCocoDataset(config.metadata_path, image_size=config.image_size)
    train_dataloader = DataLoader(train_dataset, batch_size=config.train_batch_size, shuffle=True, collate_fn=collate_fn, num_workers=config.num_workers)

    num_update_steps_per_epoch = (len(train_dataloader) + config.gradient_accumulation_steps - 1) // config.gradient_accumulation_steps
    max_train_steps = config.num_train_epochs * num_update_steps_per_epoch

    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_train_steps, eta_min=0)

    unet, optimizer, train_dataloader, lr_scheduler, controlnet, text_encoder, vae = accelerator.prepare(
        unet, optimizer, train_dataloader, lr_scheduler, controlnet, text_encoder, vae)

    first_epoch, resume_step = 0, 0
    if args.resume_checkpoint_dir:
        try:
            accelerator.load_state(args.resume_checkpoint_dir)
            checkpoint_folder_name = os.path.basename(args.resume_checkpoint_dir)
            if checkpoint_folder_name.startswith("epoch-"):
                epoch_num = int(checkpoint_folder_name.replace("epoch-", ""))
                resume_step = (epoch_num + 1) * num_update_steps_per_epoch
            elif checkpoint_folder_name.startswith("checkpoint-"):
                resume_step = int(checkpoint_folder_name.replace("checkpoint-", ""))
            first_epoch = resume_step // num_update_steps_per_epoch
            print(f"Successfully resumed from {args.resume_checkpoint_dir} resuming from epoch {first_epoch}, step {resume_step}.")
        except Exception as e: print(f"Warning: Failed to load checkpoint state {args.resume_checkpoint_dir}: {e}. Starting training from scratch.")

    global_step = resume_step

    log_file_path = os.path.join(config.output_dir, config.log_file_name)
    log_mode = 'a' if args.resume_checkpoint_dir and os.path.exists(log_file_path) else 'w'
    f_log_context = open(log_file_path, mode=log_mode, encoding='utf-8') if accelerator.is_main_process else nullcontext()

    with f_log_context as f_log:
        for epoch in range(first_epoch, config.num_train_epochs):
            unet.train()
            controlnet.train()

            progress_bar = tqdm(total=num_update_steps_per_epoch, disable=not accelerator.is_main_process, desc=f"Epoch {epoch}")

            for step, batch in enumerate(train_dataloader):
                with accelerator.accumulate(unet, controlnet):
                    latents = vae.encode(batch["pixel_values"].to(unet.dtype)).latent_dist.sample() * vae.config.scaling_factor
                    input_ids = tokenizer(batch["caption"], max_length=tokenizer.model_max_length, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(accelerator.device)
                    encoder_hidden_states = text_encoder(input_ids)[0]
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=latents.device).long()
                    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                    down_block_res_samples, mid_block_res_sample = controlnet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=encoder_hidden_states,
                        controlnet_cond=batch["conditioning_pixel_values"].to(unet.dtype),
                        return_dict=False
                    )

                    model_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states,
                        down_block_additional_residuals=[d.to(unet.dtype) for d in down_block_res_samples],
                        mid_block_additional_residual=mid_block_res_sample.to(unet.dtype)
                    ).sample

                    loss = torch.nn.functional.mse_loss(model_pred.float(), noise.float(), reduction="mean")

                    accelerator.backward(loss)

                    if accelerator.sync_gradients:
                        accelerator.clip_grad_norm_(itertools.chain(unet_lora_params, controlnet_lora_params), 1.0)

                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    logs = {"global_step": global_step, "epoch": epoch, "loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
                    progress_bar.set_postfix(**logs)
                    if f_log: f_log.write(json.dumps(logs) + '\n'); f_log.flush()

            progress_bar.close()
            accelerator.wait_for_everyone()

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print("\n--- Training complete! Saving final model... ---")

        unwrapped_unet = accelerator.unwrap_model(unet)
        peft_format_path_unet = os.path.join(config.output_dir, "final_lora_unet_peft_format")
        unwrapped_unet.save_pretrained(peft_format_path_unet)
        print(f"UNet LoRA adapter (PEFT format) saved to: {peft_format_path_unet}")

        unwrapped_controlnet = accelerator.unwrap_model(controlnet)
        peft_format_path_controlnet = os.path.join(config.output_dir, "final_lora_controlnet_peft_format")
        unwrapped_controlnet.save_pretrained(peft_format_path_controlnet)
        print(f"ControlNet LoRA adapter (PEFT format) saved to: {peft_format_path_controlnet}")

        lora_state_dict_unet = get_peft_model_state_dict(unwrapped_unet)
        lora_state_dict_controlnet = get_peft_model_state_dict(unwrapped_controlnet)

        merged_lora_state_dict = {}
        for k, v in lora_state_dict_unet.items():
            merged_lora_state_dict[f"lora_unet_{k}"] = v
        for k, v in lora_state_dict_controlnet.items():
            merged_lora_state_dict[f"lora_controlnet_{k}"] = v

        single_file_path = os.path.join(config.output_dir, "final_lora_merged.safetensors")
        safetensors.torch.save_file(merged_lora_state_dict, single_file_path)

        print(f"✅ Final *merged* single-file LoRA weights saved to: {single_file_path}")
        print("This file now contains both UNet and ControlNet LoRA weights.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LoRA with ControlNet Training Script")
    parser.add_argument("--model_id", type=str, default=config.model_id, help="Base SD model directory path")
    parser.add_argument("--controlnet_id", type=str, default=config.controlnet_id, help="ControlNet model directory path")
    parser.add_argument("--metadata_path", type=str, default=config.metadata_path, help="Training metadata JSONL file path")
    parser.add_argument("--output_dir", type=str, default=config.output_dir, help="Output directory")
    parser.add_argument("--resume_checkpoint_dir", type=str, default=None, help="Checkpoint directory path to resume training")
    parser.add_argument("--lr", type=float, default=config.learning_rate, help="Learning rate")
    parser.add_argument("--rank", type=int, default=config.lora_rank, help="LoRA rank")
    parser.add_argument("--epochs", type=int, default=config.num_train_epochs, help="Total training epochs")
    parser.add_argument("--batch_size", type=int, default=config.train_batch_size, help="Batch size per GPU")
    parser.add_argument("--num_workers", type=int, default=config.num_workers, help="Number of DataLoader workers")

    args = parser.parse_args()

    config.model_id = args.model_id
    config.controlnet_id = args.controlnet_id
    config.metadata_path = args.metadata_path
    config.output_dir = args.output_dir
    config.learning_rate = args.lr
    config.lora_rank = args.rank
    config.lora_alpha = args.rank
    config.num_train_epochs = args.epochs
    config.train_batch_size = args.batch_size
    config.num_workers = args.num_workers

    train(args)