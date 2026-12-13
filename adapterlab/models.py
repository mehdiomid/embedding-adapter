"""Adapters that map a frozen embedding to an adapted, unit-length embedding.

All adapters start as the exact identity (their correction branch is zero-initialized), so an
untrained adapter reproduces the raw OpenAI embedding ranking.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualAdapter(nn.Module):
    """q' = normalize(e + Up(Dropout(act(Down(LayerNorm(e))))))"""

    def __init__(self, dim: int, rank: int = 128, dropout: float = 0.1, nonlinear: bool = True):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, rank)
        self.act = nn.GELU() if nonlinear else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(rank, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return F.normalize(e + self.up(self.drop(self.act(self.down(self.norm(e))))), dim=-1)


class FullLinearAdapter(nn.Module):
    """q' = normalize(W e + b) with W initialized to the identity (written as e + (W - I) e)."""

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.lin.weight)
        nn.init.zeros_(self.lin.bias)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        return F.normalize(e + self.lin(self.drop(e)), dim=-1)


def build_adapter(kind: str, dim: int, rank: int, dropout: float) -> nn.Module:
    if kind == "residual":
        return ResidualAdapter(dim, rank, dropout, nonlinear=True)
    if kind == "linear_residual":
        return ResidualAdapter(dim, rank, dropout, nonlinear=False)
    if kind == "full_linear":
        return FullLinearAdapter(dim, dropout=0.0)
    raise ValueError(kind)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
