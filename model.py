import torch.nn as nn
import torch
from torchinfo import summary
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.optim as optim


class CIFAR10_CNN(nn.Module):
    def __init__(self):
        super(CIFAR10_CNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 6, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(6, 16, 5),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        x = self.net(x)
        return x


class CIFAR10_CNN_Optimized(nn.Module):
    def __init__(self):
        super(CIFAR10_CNN_Optimized, self).__init__()
        self.features = nn.Sequential(
            # 第1层：保留32通道，3x3卷积（比5x5更易捕捉细节）
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32→16
            # 第2层：增加到64通道
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16→8
            # 第三层：增加到128通道
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # 不池化，保留8x8尺寸以保留更多细节
            # 第四层：增加到256通道
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            # 不池化，保留8x8尺寸以保留更多细节
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),  # 全局池化压缩为4x4
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),  # 增强正则化
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


class SpatialAttention(nn.Module):
    """空间注意力模块：聚焦猫/狗等类别的关键区域（如头部、耳部）"""

    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)  # 通道平均池化
        max_pool = torch.max(x, dim=1, keepdim=True)[0]  # 通道最大池化
        attn = torch.cat([avg_pool, max_pool], dim=1)  # 融合两种池化结果
        attn = self.conv(attn)  # 生成注意力图
        return x * self.sigmoid(attn)  # 特征加权


class CIFAR10_CNN_Optimized_v2(nn.Module):
    def __init__(self):
        super().__init__()
        # 第一层：基础特征提取
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 32→16
        )

        # 第二层：特征增强+残差连接（解决深层梯度问题）
        self.layer2_conv = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 16→8
        )
        self.layer2_residual = nn.Conv2d(
            32, 64, kernel_size=1, stride=2
        )  # 适配残差维度

        # 第三层：高维特征提取
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )

        # 第四层：特征精炼+空间注意力（聚焦关键区域）
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.attention = SpatialAttention()  # 新增注意力模块

        # 分类器：优化梯度传播+平衡正则化
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            # 第一层全连接+残差（避免特征压缩丢失）
            nn.Linear(256 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            # 第二层全连接（保留128维，减少过拟合）
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),  # 从0.3→0.4，增强对深层分类器的正则化
            # 输出层
            nn.Linear(128, 10),
        )

    def forward(self, x):
        # 第一层
        x1 = self.layer1(x)

        # 第二层（残差连接）
        x2_conv = self.layer2_conv(x1)
        x2_res = self.layer2_residual(x1)  # 残差路径
        x2 = x2_conv  # + x2_res  # 残差融合

        # 第三层
        x3 = self.layer3(x2)

        # 第四层（注意力增强）
        x4 = self.layer4(x3)
        x4 = self.attention(x4)  # 应用空间注意力

        # 分类器
        out = self.classifier(x4)
        return out


# 模型初始化（适配LeakyReLU的参数分布）
def init_model(model):
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            # He初始化更适合LeakyReLU，避免梯度稀疏
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="leaky_relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, nonlinearity="leaky_relu")
            nn.init.constant_(m.bias, 0)
    return model


def load_model_params(model, checkpoint_file: str):
    checkpoint = torch.load(checkpoint_file)
    model.load_state_dict(checkpoint)


def load_check_point(model, optimizer, checkpoint_file: str):
    checkpoint = torch.load(checkpoint_file)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


# 模型实例化与设备部署
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = CIFAR10_CNN_Optimized_v2().to(device)

# class_acc = [0.784, 0.872, 0.772, 0.706, 0.778, 0.726, 0.828, 0.852, 0.817, 0.871]
# class_weights = torch.FloatTensor([1.0 / acc for acc in class_acc]).to(device)
# criterion = nn.CrossEntropyLoss(weight=class_weights)
criterion = nn.CrossEntropyLoss()
optimizer = optim.SGD(
    model.parameters(),
    lr=0.01,
    momentum=0.9,
    weight_decay=2e-4,
)
scheduler = CosineAnnealingLR(
    optimizer,
    T_max=150,  # 深层网络建议150（更多epoch收敛）
    eta_min=1e-5,  # 最小学习率不低于1e-5，避免完全停滞
)

if __name__ == "__main__":
    # 使用 torchinfo 输出模型摘要
    summary(model, (64, 3, 32, 32))
