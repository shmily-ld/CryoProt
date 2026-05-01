import os
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold
from sklearn.metrics import average_precision_score, matthews_corrcoef, confusion_matrix

from models.seq2box_backbone import Seq2BoxBackbone

# =====================
# Config
# =====================
SEED = 42
PKL_PATH = "downstream/active_site/dataset.pkl"
PRETRAIN_CKPT = "checkpoints/pretrain/pretrain_epoch_10.pt"

BATCH_SIZE = 128
EPOCHS = 50
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_FOLDS = 5

FREEZE_BACKBONE = True

ESM_DIM = 640
EMB_DIM = 240

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_ROOT = "checkpoints_active"

# =====================
# Utils
# =====================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

set_seed(SEED)

# =====================
# Dataset
# =====================
class ActiveSiteDataset(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path, "rb") as f:
            self.samples = pickle.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        esm = torch.tensor(item["esm_emb"], dtype=torch.float)
        label = torch.tensor(item["label"], dtype=torch.float)
        return esm, label


def collate_fn(batch):
    esms, labels = zip(*batch)

    lengths = [x.size(0) for x in esms]
    max_len = max(lengths)
    esm_dim = esms[0].size(-1)

    esm_pad = torch.zeros(len(batch), max_len, esm_dim)
    label_pad = torch.zeros(len(batch), max_len)
    mask = torch.zeros(len(batch), max_len)

    for i, (esm, label) in enumerate(zip(esms, labels)):
        L = esm.size(0)
        esm_pad[i, :L] = esm
        label_pad[i, :L] = label
        mask[i, :L] = 1

    return esm_pad, label_pad, mask


# =====================
# Model
# =====================
class ActiveSiteModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Seq2BoxBackbone(ESM_DIM, EMB_DIM)

        self.head = nn.Sequential(
            nn.Linear(EMB_DIM * 2, EMB_DIM),
            nn.ReLU(),
            nn.Linear(EMB_DIM, 1)
        )

    def forward(self, esm_emb):
        seq_emb, box_emb = self.backbone(esm_emb)
        x = torch.cat([seq_emb, box_emb], dim=-1)
        logits = self.head(x).squeeze(-1)  # [B, L]
        return logits


# =====================
# Metrics
# =====================
def compute_metrics(pred, target):
    prob = torch.sigmoid(pred).detach().cpu().numpy()
    target = target.detach().cpu().numpy()

    # AUPRC
    auprc = average_precision_score(target, prob)

    # threshold = 0.5
    pred_bin = (prob > 0.5).astype(int)

    # MCC
    mcc = matthews_corrcoef(target, pred_bin)

    # FPR
    tn, fp, fn, tp = confusion_matrix(target, pred_bin).ravel()
    fpr = fp / (fp + tn + 1e-8)

    return auprc, mcc, fpr


# =====================
# Train / Eval
# =====================
def run_fold(fold, train_idx, val_idx, dataset):
    print(f"\n===== Fold {fold} =====")

    train_loader = DataLoader(
        Subset(dataset, train_idx),
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn
    )

    val_loader = DataLoader(
        Subset(dataset, val_idx),
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn
    )

    model = ActiveSiteModel().to(DEVICE)

    # ---- load pretrained ----
    ckpt = torch.load(PRETRAIN_CKPT, map_location="cpu")
    model.backbone.load_state_dict(ckpt["model_state_dict"], strict=False)

    if FREEZE_BACKBONE:
        for p in model.backbone.parameters():
            p.requires_grad = False

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([5.0]).to(DEVICE))

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # ---- train ----
    for epoch in range(EPOCHS):
        model.train()

        for esm, label, mask in train_loader:
            esm = esm.to(DEVICE)
            label = label.to(DEVICE)
            mask = mask.to(DEVICE)

            pred = model(esm)

            loss = loss_fn(
                pred[mask.bool()],
                label[mask.bool()]
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ---- eval ----
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for esm, label, mask in val_loader:
            esm = esm.to(DEVICE)
            label = label.to(DEVICE)
            mask = mask.to(DEVICE)

            pred = model(esm)

            preds.append(pred[mask.bool()])
            gts.append(label[mask.bool()])

    preds = torch.cat(preds)
    gts = torch.cat(gts)

    auprc, mcc, fpr = compute_metrics(preds, gts)

    # ---- save ----
    mode = "finetune" if not FREEZE_BACKBONE else "unfinetune"
    save_dir = os.path.join(CKPT_ROOT, mode)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"active_site_fold{fold}.pt")

    torch.save({
        "model_state_dict": model.state_dict(),
        "metrics": {
            "auprc": auprc,
            "mcc": mcc,
            "fpr": fpr
        }
    }, save_path)

    print(f"✔ Saved: {save_path}")
    print(f"AUPRC={auprc:.4f}, MCC={mcc:.4f}, FPR={fpr:.4f}")

    return auprc, mcc, fpr


# =====================
# Main
# =====================
def main():
    dataset = ActiveSiteDataset(PKL_PATH)

    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

    all_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        metrics = run_fold(fold, train_idx, val_idx, dataset)
        all_metrics.append(metrics)

    all_metrics = np.array(all_metrics)

    print("\n===== Final =====")
    print(f"AUPRC: {all_metrics[:,0].mean():.4f} ± {all_metrics[:,0].std():.4f}")
    print(f"MCC:   {all_metrics[:,1].mean():.4f} ± {all_metrics[:,1].std():.4f}")
    print(f"FPR:   {all_metrics[:,2].mean():.4f} ± {all_metrics[:,2].std():.4f}")


if __name__ == "__main__":
    main()
