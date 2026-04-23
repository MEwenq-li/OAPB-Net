import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardizeFeatures(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.register_buffer("mean", mean.reshape(1, -1))
        self.register_buffer("std", std.reshape(1, -1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class OAPBNet(nn.Module):
    """Occlusion-Aware Pseudorange Bias Network."""

    def __init__(self, input_mean: torch.Tensor, input_std: torch.Tensor):
        super().__init__()
        self.standardize = StandardizeFeatures(input_mean, input_std)
        self.trunk = nn.Sequential(
            nn.Linear(12, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.SiLU(),
        )
        self.bias_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        self.var_head = nn.Sequential(
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.constant_(self.bias_head[-1].bias, 0.5)
        nn.init.constant_(self.var_head[-1].bias, 0.5)

    def forward(self, x: torch.Tensor):
        feat = self.trunk(self.standardize(x))
        bias = F.softplus(self.bias_head(feat).reshape(-1))
        var = F.softplus(self.var_head(feat).reshape(-1)) + 1e-3
        weight = 1.0 / (1.0 + var)
        return weight, bias, var

