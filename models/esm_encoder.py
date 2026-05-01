# models/esm_encoder.py
import torch.nn as nn


class ESMEncoder(nn.Module):
    """
    Residue embedding → box latent (64-dim)
    """
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        # x: [B, L, 640]
        return self.proj(x)
