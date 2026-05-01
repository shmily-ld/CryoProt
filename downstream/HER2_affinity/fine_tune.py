import os
import pickle
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold
from scipy.stats import pearsonr, spearmanr

from models.seq2box_backbone import Seq2BoxBackbone

# =====================
# Config
# =====================
SEED = 42
PKL_PATH = "downstream/HER2_affinity/dataset.pkl"
PRETRAIN_CKPT = "checkpoints/pretrain/pretrain_epoch_10.pt"

BATCH_SIZE = 24
EPOCHS = 1000
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_FOLDS = 5

FREEZE_BACKBONE = True

ESM_DIM = 640
EMB_DIM = 240

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_ROOT = "checkpoints"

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
class AffinityDataset(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path, "rb") as f:
            self.samples = pickle.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        esm = torch.tensor(item["esm_emb"], dtype=torch.float)
        label = torch.tensor(item["label"], dtype=torch.float)  # scalar
        return esm, label


def collate_fn(batch):
    esms, labels = zip(*batch)

    lengths = [x.size(0) for x in esms]
    max_len = max(lengths)
    esm_dim = esms[0].size(-1)

    esm_pad = torch.zeros(len(batch), max_len, esm_dim)
    mask = torch.zeros(len(batch), max_len)

    for i, esm in enumerate(esms):
        L = esm.size(0)
        esm_pad[i, :L] = esm
        mask[i, :L] = 1

    labels = torch.stack(labels)

    return esm_pad, mask, labels


# =====================
# Model
# =====================
class AffinityModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = Seq2BoxBackbone(ESM_DIM, EMB_DIM)

        self.head = nn.Sequential(
            nn.Linear(EMB_DIM * 2, EMB_DIM),
            nn.ReLU(),
            nn.Linear(EMB_DIM, 1)
        )

    def forward(self, esm_emb, mask):
        seq_emb, box_emb = self.backbone(esm_emb)

        x = torch.cat([seq_emb, box_emb], dim=-1)  # [B, L, 2D]

        mask = mask.unsqueeze(-1)
        x = x * mask
        x = x.sum(dim=1) / (mask.sum(dim=1) + 1e-8)

        out = self.head(x).squeeze(-1)  # [B]
        return out


# =====================
# Metrics
# =====================
def compute_metrics(pred, target):
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()

    mse = ((pred - target) ** 2).mean()
    rmse = np.sqrt(mse)

    pearson = pearsonr(pred, target)[0]
    spearman = spearmanr(pred, target)[0]

    return rmse, pearson, spearman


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

    model = AffinityModel().to(DEVICE)

    # ---- load pretrained ----
    ckpt = torch.load(PRETRAIN_CKPT, map_location="cpu")
    model.backbone.load_state_dict(ckpt["model_state_dict"], strict=False)

    if FREEZE_BACKBONE:
        for p in model.backbone.parameters():
            p.requires_grad = False

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # =====================
    # Train
    # =====================
    for epoch in range(EPOCHS):
        model.train()

        for esm, mask, label in train_loader:
            esm = esm.to(DEVICE)
            mask = mask.to(DEVICE)
            label = label.to(DEVICE)

            pred = model(esm, mask)

            loss = F.mse_loss(pred, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # =====================
    # Eval
    # =====================
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for esm, mask, label in val_loader:
            esm = esm.to(DEVICE)
            mask = mask.to(DEVICE)
            label = label.to(DEVICE)

            pred = model(esm, mask)

            preds.append(pred)
            gts.append(label)

    preds = torch.cat(preds)
    gts = torch.cat(gts)

    rmse, pearson, spearman = compute_metrics(preds, gts)

    # =====================
    # Save
    # =====================
    mode = "finetune" if not FREEZE_BACKBONE else "unfinetune"
    save_dir = os.path.join(CKPT_ROOT, mode)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(save_dir, f"HER2_affinity_fold{fold}.pt")

    torch.save({
        "model_state_dict": model.state_dict(),
        "metrics": {
            "rmse": rmse,
            "pearson": pearson,
            "spearman": spearman
        }
    }, save_path)

    print(f"✔ Saved: {save_path}")
    print(f"RMSE={rmse:.4f}, Pearson={pearson:.4f}, Spearman={spearman:.4f}")

    return rmse, pearson, spearman


# =====================
# Main
# =====================
def main():
    dataset = AffinityDataset(PKL_PATH)

    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

    all_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        metrics = run_fold(fold, train_idx, val_idx, dataset)
        all_metrics.append(metrics)

    all_metrics = np.array(all_metrics)

    print("\n===== Final =====")
    print(f"RMSE:     {all_metrics[:,0].mean():.4f} ± {all_metrics[:,0].std():.4f}")
    print(f"Pearson:  {all_metrics[:,1].mean():.4f} ± {all_metrics[:,1].std():.4f}")
    print(f"Spearman: {all_metrics[:,2].mean():.4f} ± {all_metrics[:,2].std():.4f}")


if __name__ == "__main__":
    main()
