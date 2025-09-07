"""
EECS 445 - Introduction to Machine Learning
Winter 2025 - Project 2

Target CNN
    Constructs a pytorch model for a convolutional neural network
    Usage: from model.target import Target
"""

from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ["Target"]


class Target(nn.Module):
    def __init__(self) -> None:
        """Define model architecture."""
        super().__init__()

        # Layer 1: Conv2D 3 → 16
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=2)

        # Shared MaxPooling layer (used twice)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Layer 3: Conv2D 16 → 64
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=64, kernel_size=5, stride=2, padding=2)

        # Layer 5: Conv2D 64 → 8
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=8, kernel_size=5, stride=2, padding=2)

        # Layer 6: Fully connected layer (8×2×2 = 32 input units → 2 output classes)
        self.fc_1 = nn.Linear(in_features=32, out_features=2)

        self.init_weights()

    def init_weights(self) -> None:
        """Initialize model weights."""
        torch.manual_seed(42)
        for conv in [self.conv1, self.conv2, self.conv3]:
            std = sqrt(1.0 / (5 * 5 * conv.in_channels))
            nn.init.normal_(conv.weight, mean=0.0, std=std)
            nn.init.constant_(conv.bias, 0.0)

        # Initialize fc_1
        std_fc = sqrt(1.0 / self.fc_1.in_features)
        nn.init.normal_(self.fc_1.weight, mean=0.0, std=std_fc)
        nn.init.constant_(self.fc_1.bias, 0.0)


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C, H, W = x.shape

        # Conv1 + ReLU + Pool
        x = F.relu(self.conv1(x))
        x = self.pool(x)

        # Conv2 + ReLU + Pool
        x = F.relu(self.conv2(x))
        x = self.pool(x)

        # Conv3 + ReLU
        x = F.relu(self.conv3(x))

        # Flatten
        x = torch.flatten(x, 1)

        # Fully connected
        x = self.fc_1(x)

        return x
