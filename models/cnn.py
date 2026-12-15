"""Local branch: the lightweight patch-wise CNN.

A convolution whose kernel size and stride both equal the backbone stride splits the image
into the same grid as the backbone feature map: 32 x 32 patches and a 12 x 12 grid for Swin
at 384 x 384, 16 x 16 patches and a 24 x 24 grid for ViT-B/16. Each output channel is tied
to one class, so the output is a per-patch class score map, and its global average is a
classifier on its own (the auxiliary head).
"""

import torch.nn as nn


class PatchCNN(nn.Module):
    def __init__(self, num_classes=200, patch_size=32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, num_classes, kernel_size=patch_size, stride=patch_size)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(num_classes, num_classes, kernel_size=1)

    def forward(self, x):
        x = self.conv1(x)   # (B, num_classes, 12, 12) for a 384x384 input and patch_size 32
        x = self.relu(x)
        x = self.conv2(x)   # (B, num_classes, 12, 12)
        return x


CNNFeatureExtractor = PatchCNN  # name used by the original code
