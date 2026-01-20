import torch
import torch.nn as nn

class CNNTeacher(nn.Module):
    def __init__(self, embed_dim=192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU()
        )
        self.proj = nn.Linear(256, embed_dim)

    def forward(self, x):
        fmap = self.net(x)
        pooled = fmap.mean(dim=(2, 3))
        feat = self.proj(pooled)
        return fmap, feat
