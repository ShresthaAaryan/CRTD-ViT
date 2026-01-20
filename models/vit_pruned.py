import torch
import torch.nn as nn
import timm

from models.pruner import TokenPruner


class PrunedViT(nn.Module):
    def __init__(self, num_classes=100, keep_ratio=0.85):
        super().__init__()

        self.vit = timm.create_model(
            "vit_tiny_patch16_224",
            pretrained=True,
            num_classes=num_classes
        )

        self.pruner = TokenPruner(keep_ratio)

    def forward(self, x):
        B = x.size(0)

        x = self.vit.patch_embed(x)
        cls_token = self.vit.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.vit.pos_drop(x + self.vit.pos_embed)

        for i, blk in enumerate(self.vit.blocks):
            if i == 0:
                x = self.pruner(x)
            x = blk(x)

        x = self.vit.norm(x)
        logits = self.vit.head(x[:, 0])
        return logits
