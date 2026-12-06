import torch.nn as nn


def block(c_in, c_out):
    # 3x3 conv (keeps H and W), batch norm, ReLU, then 2x2 max pool (halves H and W)
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SignCNN(nn.Module):
    """3x64x64 hand crop -> 24 letter scores.
    Shapes: 3x64x64 -> 32x32x32 -> 64x16x16 -> 128x8x8 -> 256x4x4
            -> global avg pool 256x1x1 -> 256 -> 128 -> 24"""

    def __init__(self, n_classes=24, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def make_model(arch="cnn", n_classes=24, dropout=0.5, freeze=False, pretrained=True):
    """arch 'cnn' = the scratch model above; 'resnet18' = ImageNet-pretrained ResNet-18
    with a new 24-way output layer (freeze=True trains only that new layer)."""
    if arch == "cnn":
        return SignCNN(n_classes, dropout)
    from torchvision import models
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    net = models.resnet18(weights=weights)
    if freeze:
        for p in net.parameters():
            p.requires_grad = False
    net.fc = nn.Linear(net.fc.in_features, n_classes)  # new head, always trainable
    return net


if __name__ == "__main__":
    import torch
    model = SignCNN()
    print("output shape:", model(torch.randn(8, 3, 64, 64)).shape)  # expect (8, 24)
    print("parameters:", sum(p.numel() for p in model.parameters()))
