import torch
import torch.nn as nn


class TokenPruner(nn.Module):
    def __init__(self, keep_ratio=0.85):
        super().__init__()
        self.keep_ratio = keep_ratio

    def forward(self, x):
        if not self.training:
            return x  # IMPORTANT: disable pruning at eval/vis time

        B, N, C = x.shape
        keep_tokens = int(N * self.keep_ratio)
        return x[:, :keep_tokens, :]
