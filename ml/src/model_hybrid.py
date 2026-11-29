"""Hybrid 3D-CNN + transformer for 9 x 9 x 20 patches.

A small 3D convolutional stem learns local spectral-spatial features; then each of the 20 spectral components becomes one token
(its 16 convolutional features, averaged over the patch area), and a transformer encoder lets the components attend to each other
before the class is read out. Input (N, 1, components, height, width), output (N, num_classes). Does not change model_3dcnn.py or model_vit.py.
"""
import torch
import torch.nn as nn


class HybridCNNViT(nn.Module):
    def __init__(self, num_classes=3, components=20, channels=16, embed_dim=32, num_heads=4, num_layers=2, dropout=0.1):
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.stem = nn.Sequential(nn.Conv3d(1, 8, 3, padding=1), nn.ReLU(), nn.Conv3d(8, channels, 3, padding=1), nn.ReLU())
        self.project = nn.Linear(channels, embed_dim)
        self.position = nn.Parameter(torch.zeros(1, components, embed_dim))          # which spectral component a token is
        nn.init.trunc_normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=2 * embed_dim, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        if x.ndim != 5:
            raise ValueError("Expected input (N, 1, components, height, width)")
        f = self.stem(x).mean(dim=(3, 4))                  # (N, channels, components)
        tokens = self.project(f.transpose(1, 2)) + self.position
        return self.head(self.encoder(tokens).mean(dim=1))
