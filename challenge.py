"""
EECS 445 - Introduction to Machine Learning
Winter 2025 - Project 2

Challenge CNN
    Constructs a pytorch model for a convolutional neural network
    Usage: from model.challenge import Challenge
"""
from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn as nn
import torch.nn.init as init

__all__ = ["Challenge"]


class Challenge(nn.Module):
    def __init__(self) -> None:
        """Define model architecture."""
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(32, 128, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(128, 16, kernel_size=5, stride=2, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)

        self.fc1 = nn.Linear(64, 64)
        self.fc2 = nn.Linear(64, 2)

        self.init_weights()

    def init_weights(self):
        torch.manual_seed(42)
        for conv in [self.conv1, self.conv2, self.conv3]:
            std = sqrt(1.0 / (5 * 5 * conv.in_channels))
            nn.init.normal_(conv.weight, mean=0.0, std=std)
            nn.init.constant_(conv.bias, 0.0)

        for fc in [self.fc1, self.fc2]:
            std_fc = sqrt(1.0 / fc.in_features)
            nn.init.normal_(fc.weight, mean=0.0, std=std_fc)
            nn.init.constant_(fc.bias, 0.0)

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x))
        x = torch.flatten(x, 1)
        x = self.dropout(self.relu(self.fc1(x)))
        x = self.fc2(x)
        return x