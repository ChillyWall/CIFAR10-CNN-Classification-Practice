from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np


mean = (0.4913996927399561, 0.4821584222899936, 0.4465309280202538)
std = (0.24703223297351337, 0.2434851287896555, 0.26158784042441807)

transform = transforms.Compose(
    [
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ]
)


train_dataset = datasets.CIFAR10(
    root="./dataset",
    train=True,
    download=True,
    transform=transform,
)
test_dataset = datasets.CIFAR10(root="./dataset", train=False, transform=transform)
train_loader = DataLoader(
    dataset=train_dataset, batch_size=128, shuffle=True, num_workers=16
)
test_loader = DataLoader(
    dataset=test_dataset, batch_size=128, shuffle=False, num_workers=16
)

# 展示 10 个样本
class_names = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

denormalize = transforms.Compose(
    [
        transforms.Normalize(
            mean=[-m / s for m, s in zip(mean, std)],  # 反归一化均值：-mean/std
            std=[1 / s for s in std],  # 反归一化标准差：1/std
        )
    ]
)

if __name__ == "__main__":
    data_iter = iter(train_loader)
    images, labels = next(data_iter)

    plt.figure(figsize=(12, 6))
    for i in range(10):
        # 反归一化后转换为numpy数组并调整通道顺序 (C, H, W) -> (H, W, C)
        img = denormalize(images[i]).numpy().transpose(1, 2, 0)
        # 确保像素值在 [0, 255] 范围内，并转换为uint8类型
        img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        plt.subplot(2, 5, i + 1)
        plt.imshow(img)
        plt.title(class_names[labels[i].item()])
        plt.axis("off")

    plt.suptitle("CIFAR-10", fontsize=16)
    plt.tight_layout()
    plt.savefig("cifar10_samples.png", dpi=300)
