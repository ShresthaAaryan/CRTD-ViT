import torch
from fvcore.nn import FlopCountAnalysis

def compute_flops(model):
    x = torch.randn(1, 3, 224, 224)
    flops = FlopCountAnalysis(model, x)
    return flops.total() / 1e9

def compute_params(model):
    return sum(p.numel() for p in model.parameters()) / 1e6
