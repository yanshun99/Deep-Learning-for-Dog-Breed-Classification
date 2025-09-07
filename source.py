"""
EECS 445 - Introduction to Machine Learning
Winter 2025 - Project 2

Source CNN
    Constructs a pytorch model for a convolutional neural network
    Usage: from model.source import Source
"""

from math import sqrt

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import set_random_seed


__all__ = ["Source"]


class Source(nn.Module):
    def __init__(self) -> None:
        """Define model architecture."""
        super().__init__()

        # TODO: define each layer
        # Convolutional Layer 1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=5, stride=2, padding=2)
        # MaxPooling Layer 1
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Convolutional Layer 2
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=64, kernel_size=5, stride=2, padding=2)

        # Convolutional Layer 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=8, kernel_size=5, stride=2, padding=2)

        # Fully connected layer
        self.fc1 = nn.Linear(32, 8)  # 8*2*2 = 32

        self.init_weights()

    def init_weights(self) -> None:
        """Initialize model weights."""
        set_random_seed()

        for conv in [self.conv1, self.conv2, self.conv3]:
            in_channels = conv.in_channels
            kernel_size = conv.kernel_size[0]
            sigma = (1/(kernel_size*kernel_size*in_channels))**0.5
            nn.init.normal_(conv.weight, mean=0, std=sigma)
            nn.init.constant_(conv.bias, 0.0)

        # TODO: initialize the parameters for [self.fc1]
        fc_in_features = self.fc1.in_features
        sigma_fc = (1/fc_in_features)**0.5
        nn.init.normal_(self.fc1.weight, mean=0, std=sigma_fc)
        nn.init.constant_(self.fc1.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Perform forward propagation for a batch of input examples. Pass the input array
        through layers of the model and return the output after the final layer.

        Args:
            x: array of shape (N, C, H, W) 
                N = number of samples
                C = number of channels
                H = height
                W = width

        Returns:
            z: array of shape (1, # output classes)
        """
        N, C, H, W = x.shape

        x = F.relu(self.conv1(x))   # Output shape: (N, 16, 32, 32)
        x = self.pool(x)            # (N, 16, 16, 16)

        x = F.relu(self.conv2(x))   # (N, 64, 8, 8)
        x = self.pool(x)            # (N, 64, 4, 4)

        x = F.relu(self.conv3(x))   # (N, 8, 2, 2)

        x = torch.flatten(x,1)           # Flatten to (N, 32)
        x = self.fc1(x)             # Output shape: (N, 8)

        return x
