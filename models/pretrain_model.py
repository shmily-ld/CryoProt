# models/pretrain_model.py
import torch
import torch.nn as nn
from config import *

from models.esm_encoder import ESMEncoder
from models.box_encoder import BoxEncoder
from models.transformer import TransformerEncoder


class CryoEMPretrainModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.esm_encoder = ESMEncoder(ESM_DIM, EMB_DIM)
        self.box_encoder = BoxEncoder(BOX_FLAT_DIM, EMB_DIM)

        self.box_transformer = TransformerEncoder(
            EMB_DIM,
            NUM_LAYERS,
            NUM_HEADS,
            NUM_KV_HEADS,
            FFN_DIM,
            DROPOUT
        )

        self.seq_box_pred = nn.Linear(EMB_DIM, EMB_DIM)
        self.box_pred = nn.Linear(EMB_DIM, EMB_DIM)
        self.modality_classifier = nn.Sequential(
            nn.Linear(EMB_DIM, EMB_DIM),
            nn.ReLU(),
            nn.Linear(EMB_DIM, 2)  # seq / box
        )

    def forward(self, esm_emb, boxes, coords, attn_mask, box_mask=None):
        # task 1: seq → box
        seq_emb = self.esm_encoder(esm_emb)
        seq_box = self.seq_box_pred(seq_emb)

        # ground-truth box embedding
        box_gt = self.box_encoder(boxes, coords)

        # task 2: masked box modeling
        box_input = box_gt
        if box_mask is not None:
            box_input = box_gt.clone()
            box_input[box_mask] = 0.0

        box_ctx = self.box_transformer(box_input, attn_mask)
        box_ctx = self.box_pred(box_ctx)

        # task 2：modality classification
        # seq_emb: [B, L, D]
        # box_gt:  [B, L, D]

        seq_logits = self.modality_classifier(seq_emb)
        box_logits = self.modality_classifier(box_gt)

        return {
            "seq_box": seq_box, 
            "box_ctx": box_ctx,  
            "box_gt": box_gt,  
            "seq_logits": seq_logits,
            "box_logits": box_logits
        }

