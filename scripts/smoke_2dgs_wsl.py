#!/usr/bin/env python3
"""CUDA kernel smoke for the isolated official 2DGS runtime."""

import torch
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from simple_knn._C import distCUDA2


device = torch.device("cuda")
points = torch.randn(64, 3, device=device)
nearest = distCUDA2(points)
assert nearest.shape == (64,) and bool(torch.isfinite(nearest).all())
identity = torch.eye(4, device=device)
settings = GaussianRasterizationSettings(
    16,
    16,
    1.0,
    1.0,
    torch.zeros(3, device=device),
    1.0,
    identity,
    identity,
    0,
    torch.zeros(3, device=device),
    False,
    False,
)
visible = GaussianRasterizer(settings).markVisible(
    torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 2.0]], device=device)
)
assert visible.shape == (2,)
print(
    "2DGS torch",
    torch.__version__,
    "cuda",
    torch.cuda.is_available(),
    "simple_knn",
    tuple(nearest.shape),
    "visibility",
    tuple(visible.shape),
)
