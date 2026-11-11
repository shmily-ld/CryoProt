

import torch
import torch.nn.functional as F
from config import *


# ===== uncertainty-based weighting =====

_initial_weights = torch.tensor([
    LOSS_W_SEQ2BOX,
    LOSS_W_MASKBOX,
    LOSS_W_MODALITY
], dtype=torch.float32)

if torch.any(_initial_weights <= 0):
    raise ValueError("Initial loss weights must be positive.")

# log(sigma^2)
_log_vars = -torch.log(2.0 * _initial_weights)

_UNCERTAINTY_LR = 1e-3


def compute_loss(out, attn_mask, box_mask):

    global _log_vars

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

    # 构造标签
    seq_labels = torch.zeros_like(
        seq_logits[..., 0], dtype=torch.long
    )
    box_labels = torch.ones_like(
        box_logits[..., 0], dtype=torch.long
    )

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

    # ===== uncertainty-based weighting =====
    losses = torch.stack([loss1, loss2, loss3])

    if _log_vars.device != losses.device:
        _log_vars = _log_vars.to(losses.device)

    weights = 0.5 * torch.exp(-_log_vars)

    # ===== total loss =====
    total_loss = torch.sum(
        weights * losses + 0.5 * _log_vars
    )

    # ===== update uncertainty weights =====

    # dL/ds = -0.5 * exp(-s) * loss + 0.5
    with torch.no_grad():
        grad_log_vars = 0.5 - weights * losses.detach()

        _log_vars -= _UNCERTAINTY_LR * grad_log_vars

    return total_loss, loss1, loss2, loss3
