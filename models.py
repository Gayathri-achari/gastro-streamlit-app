import torch
import torch.nn as nn
from torchvision import models


# ================================
# ResNet50
# ================================
class Resnet50Model(nn.Module):
    def __init__(self, num_classes=27):
        super().__init__()
        self.model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


# ================================
# DenseNet121
# ================================
class DenseNet121Model(nn.Module):
    def __init__(self, num_classes=27):
        super().__init__()
        self.model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        in_features = self.model.classifier.in_features
        self.model.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)


# ================================
# Inception-ResNet-V2 (timm)
# ================================
class InceptionResNetModel(nn.Module):
    def __init__(self, num_classes=27):
        super().__init__()
        import timm
        self.model = timm.create_model(
            "inception_resnet_v2",
            pretrained=True,
            num_classes=num_classes
        )

    def forward(self, x):
        return self.model(x)


# ================================
# Backward-compatibility aliases
# ================================
Resnet50 = Resnet50Model
ResNet50Model = Resnet50Model
