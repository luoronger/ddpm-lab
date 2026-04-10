from torchvision import datasets, transforms 
import torch

def get_loader(batch_size=64, root='./data'):
    """MNIST数据加载器"""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))  # 归一化到[-1, 1]
    ])
    # 下载并加载
    train_dataset = datasets.MNIST(
        root=root, 
        train=True,
        download=True,
        transform=transform
    )    
    # 创建加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True
    )
    return train_loader

