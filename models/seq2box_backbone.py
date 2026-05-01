# models/seq2box_backbone.py
import torch
import torch.nn as nn
from models.esm_encoder import ESMEncoder

class Seq2BoxBackbone(nn.Module):
    def __init__(self, esm_dim, emb_dim):
        super().__init__()
        self.esm_encoder = ESMEncoder(esm_dim, emb_dim)
        self.seq_box_pred = nn.Linear(emb_dim, emb_dim)

    def forward(self, esm_emb):
        seq_emb = self.esm_encoder(esm_emb)
        box_emb = self.seq_box_pred(seq_emb)
        return seq_emb, box_emb
