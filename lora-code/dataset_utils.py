import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import json
import os

class SketchyCocoDataset(Dataset):
    """
    用于加载 SketchyCOCO 数据集的自定义 PyTorch Dataset。
    该数据集加载图像、边缘图和文本描述。
    """
    def __init__(self, metadata_path: str, image_size: int = 512):
        """
        初始化数据集。

        Args:
            metadata_path (str): 包含图像路径、边缘图路径和文本描述的 JSONL 元数据文件的路径。
            image_size (int): 图像将被调整到的尺寸（正方形）。
        """
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"元数据文件未找到: {metadata_path}")

        self.data = []
        with open(metadata_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))
        
        print(f"成功加载 {len(self.data)} 条数据记录。")

        # 定义图像预处理转换
        # 对于 Stable Diffusion，图像通常需要调整大小、中心裁剪（如果需要）、转换为张量，并归一化到 [-1, 1] 范围。
        self.transform = transforms.Compose([
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.LANCZOS), # 调整大小
            transforms.CenterCrop(image_size), # 中心裁剪，确保是正方形
            transforms.ToTensor(), # 转换为 [0, 1] 的 Tensor
            transforms.Normalize([0.5], [0.5]), # 归一化到 [-1, 1]
        ])

    def __len__(self):
        """返回数据集中的样本数量。"""
        return len(self.data)

    def __getitem__(self, idx: int):
        """
        根据索引获取一个样本。

        Args:
            idx (int): 样本的索引。

        Returns:
            dict: 包含处理后的图像、边缘图和文本描述的字典。
        """
        item = self.data[idx]

        # 加载真实图像 (GT Image)
        # 确保路径是绝对路径或相对于脚本的正确路径
        image_path = item['image_path']
        try:
            image = Image.open(image_path).convert("RGB")
            image = self.transform(image)
        except Exception as e:
            print(f"警告: 无法加载或处理图像 {image_path}: {e}")
            # 返回一个空或占位符，或者跳过此样本（在实际训练中可能需要更复杂的错误处理）
            # 这里为了演示，我们返回一个全零的张量和空文本
            return {
                "pixel_values": torch.zeros(3, self.transform.transforms[0].size, self.transform.transforms[0].size),
                "edge_pixel_values": torch.zeros(3, self.transform.transforms[0].size, self.transform.transforms[0].size),
                "caption": ""
            }


        # 加载边缘图 (Edge Map)
        # 边缘图通常是灰度图，但为了与模型输入兼容，我们转换为 RGB
        edge_path = item['edge_path']
        try:
            edge_image = Image.open(edge_path).convert("RGB")
            edge_image = self.transform(edge_image)
        except Exception as e:
            print(f"警告: 无法加载或处理边缘图 {edge_path}: {e}")
            # 返回一个空或占位符
            return {
                "pixel_values": torch.zeros(3, self.transform.transforms[0].size, self.transform.transforms[0].size),
                "edge_pixel_values": torch.zeros(3, self.transform.transforms[0].size, self.transform.transforms[0].size),
                "caption": ""
            }

        # 获取文本描述
        caption = item['text']

        return {
            "pixel_values": image,             # 真实图像的像素值 (GT Image)
            "edge_pixel_values": edge_image,   # 边缘图的像素值 (Conditional Input)
            "caption": caption                 # 文本描述
        }

if __name__ == "__main__":
    # 示例用法
    # 请根据你的实际路径修改这里
    metadata_file = "F:\\data\\Object\\sketchycoco_object_all_metadata_with_captions.jsonl"
    image_output_size = 512 # Stable Diffusion 通常使用 512x512 或 768x768

    print(f"--- 1. 初始化数据集 ({metadata_file}) ---")
    dataset = SketchyCocoDataset(metadata_file, image_size=image_output_size)
    print(f"数据集大小: {len(dataset)} 样本")

    print("\n--- 2. 初始化数据加载器 ---")
    # batch_size: 每次训练迭代处理的样本数量
    # shuffle: 是否在每个 epoch 开始时打乱数据
    # num_workers: 用于数据加载的子进程数量，0 表示主进程加载，Windows 上通常建议设置为 0
    # collate_fn: 用于将样本列表合并为批处理张量的函数 (这里我们不需要自定义，默认即可)
    data_loader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    print(f"数据加载器批处理大小: {data_loader.batch_size}")

    print("\n--- 3. 遍历一个批次的数据进行测试 ---")
    for i, batch in enumerate(data_loader):
        print(f"批次 {i+1} 的数据结构:")
        print(f"  真实图像批次形状: {batch['pixel_values'].shape}")
        print(f"  边缘图批次形状: {batch['edge_pixel_values'].shape}")
        print(f"  文本描述批次数量: {len(batch['caption'])}")
        print(f"  第一个文本描述: {batch['caption'][0]}")
        
        # 仅打印第一个批次进行演示
        if i == 0:
            break
    
    print("\n--- 数据集和数据加载器设置成功！ ---")
    print("现在我们可以使用这个数据加载器来为模型训练提供数据。")