# models/box_encoder.py
import torch
import torch.nn as nn
from models.positional_encoding import sinusoidal_encoding


class BoxEncoder(nn.Module):
    """
    Box + coord → embedding
    """
    def __init__(self, box_dim, emb_dim):
        super().__init__()
        self.box_proj = nn.Linear(box_dim, emb_dim)
        self.coord_proj = nn.Linear(emb_dim, emb_dim)

    def forward(self, boxes, coords):
        """
        boxes : [B, L, 10,10,10]
        coords: [B, L, 3]
        """
        boxes = torch.clamp(boxes, min=0.0, max=1.0)
        B, L = boxes.shape[:2]
        box_flat = boxes.view(B, L, -1)
        box_emb = self.box_proj(box_flat)

        pos_emb = sinusoidal_encoding(coords, box_emb.size(-1))
        pos_emb = self.coord_proj(pos_emb)

        return box_emb + pos_emb
