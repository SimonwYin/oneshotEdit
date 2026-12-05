"""ResNet models for CIFAR-10/100.
Matches our models.py implementation: based on torchvision ResNet18/50,
modified for CIFAR (kernel=3, stride=1, padding=1, no maxpool).
"""
import torch.nn as nn
import torchvision.models


def ResNet18_pretrained_cifar10(num_classes=10):
    """ResNet18 pretrained on ImageNet, adapted for CIFAR-10.
    Matches our models.py ResNet18_pretrained.
    """
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.DEFAULT)
    net.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )
    net.maxpool = nn.Identity()
    net.fc = nn.Linear(net.fc.in_features, num_classes)
    return net
