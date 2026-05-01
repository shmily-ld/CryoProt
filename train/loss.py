import torch
import torch.nn.functional as F
from config import *


def compute_loss(out, attn_mask, box_mask):
    # ===== task1: seq → box =====
    loss1 = F.mse_loss(
        out["seq_box"][attn_mask.bool()],
        out["box_ctx"].detach()[attn_mask.bool()]
    )

    # ===== task2: masked box modeling =====
    loss2 = F.mse_loss(
        out["box_ctx"][box_mask],
        out["box_gt"][box_mask]
    )

    # ===== task3: modality classification =====
    seq_logits = out["seq_logits"]   # [B, L, 2]
    box_logits = out["box_logits"]   # [B, L, 2]

    seq_labels = torch.zeros_like(seq_logits[..., 0], dtype=torch.long)
    box_labels = torch.ones_like(box_logits[..., 0], dtype=torch.long)

    valid_mask = attn_mask.bool()

    loss_seq_cls = F.cross_entropy(
        seq_logits[valid_mask],
        seq_labels[valid_mask]
    )

    loss_box_cls = F.cross_entropy(
        box_logits[valid_mask],
        box_labels[valid_mask]
    )

    loss3 = loss_seq_cls + loss_box_cls

    # ===== total loss =====
    total_loss = (
        LOSS_W_SEQ2BOX * loss1 +
        LOSS_W_MASKBOX * loss2 +
        LOSS_W_MODALITY * loss3
    )

    return total_loss, loss1, loss2, loss3
