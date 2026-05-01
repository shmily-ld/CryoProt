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
PKT_DIR = "downstream/rmsf/datasets/RMSFNet_datasets/dataset"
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

# >>> MOD: checkpoint root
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
class RMSFDataset(Dataset):
    def __init__(self, pkt_dir):
        self.samples = []
        for fn in os.listdir(pkt_dir):
            if fn.endswith(".pkt"):
                with open(os.path.join(pkt_dir, fn), "rb") as f:
                    self.samples.append(pickle.load(f))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        esm = torch.tensor(item["esm_embedding"], dtype=torch.float)
        rmsf = torch.tensor(item["rmsf"], dtype=torch.float)
        return esm, rmsf

def collate_fn(batch):
    esms, rmsfs = zip(*batch)
    lengths = [x.size(0) for x in esms]
    max_len = max(lengths)

    esm_dim = esms[0].size(-1)

    esm_pad = torch.zeros(len(batch), max_len, esm_dim)
    rmsf_pad = torch.zeros(len(batch), max_len)
    mask = torch.zeros(len(batch), max_len)

    for i, (esm, rmsf) in enumerate(zip(esms, rmsfs)):
        L = esm.size(0)
        esm_pad[i, :L] = esm
        rmsf_pad[i, :L] = rmsf
        mask[i, :L] = 1

    return esm_pad, rmsf_pad, mask

# =====================
# Model
# =====================
class RMSFModel(nn.Module):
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
        rmsf = self.head(x).squeeze(-1)
        return rmsf

# =====================
# Metrics
# =====================
def compute_metrics(pred, target):
    mse = F.mse_loss(pred, target).item()
    rmse = mse ** 0.5
    pearson = pearsonr(
        pred.detach().cpu().numpy(),
        target.detach().cpu().numpy()
    )[0]
    spearman = spearmanr(
        pred.detach().cpu().numpy(),
        target.detach().cpu().numpy()
    )[0]
    return spearman, rmse, pearson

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

    model = RMSFModel().to(DEVICE)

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

    # ---- train ----
    for epoch in range(EPOCHS):
        model.train()
        for esm, rmsf, mask in train_loader:
            esm, rmsf, mask = esm.to(DEVICE), rmsf.to(DEVICE), mask.to(DEVICE)

            pred = model(esm)
            loss = F.mse_loss(
                pred[mask.bool()],
                rmsf[mask.bool()]
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ---- eval ----
    model.eval()
    preds, gts = [], []

    with torch.no_grad():
        for esm, rmsf, mask in val_loader:
            esm = esm.to(DEVICE)
            rmsf = rmsf.to(DEVICE)
            mask = mask.to(DEVICE)

            pred = model(esm)
            preds.append(pred[mask.bool()])
            gts.append(rmsf[mask.bool()])

    preds = torch.cat(preds)
    gts = torch.cat(gts)

    metrics = compute_metrics(preds, gts)

    # =====================
    # >>> MOD: save model
    # =====================
    mode = "finetune" if not FREEZE_BACKBONE else "unfinetune"
    save_dir = os.path.join(CKPT_ROOT, mode)
    os.makedirs(save_dir, exist_ok=True)

    save_path = os.path.join(
        save_dir,
        f"rmsf_RMSFNet_fold{fold}.pt"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "fold": fold,
            "freeze_backbone": FREEZE_BACKBONE,
            "metrics": {
                "spearman": metrics[0],
                "rmse": metrics[1],
                "pearson": metrics[2],
            }
        },
        save_path
    )

    print(f"✔ Model saved to {save_path}")

    return metrics

# =====================
# Main (5-fold CV)
# =====================
def main():
    dataset = RMSFDataset(PKT_DIR)
    kf = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)

    all_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(dataset)):
        metrics = run_fold(fold, train_idx, val_idx, dataset)
        all_metrics.append(metrics)
        print(f"Fold {fold}: spearman={metrics[0]:.4f}, RMSE={metrics[1]:.4f}, R={metrics[2]:.4f}")

    all_metrics = np.array(all_metrics)
    print("\n===== Final =====")
    print(f"spearman:  {all_metrics[:,0].mean():.4f} ± {all_metrics[:,0].std():.4f}")
    print(f"RMSE: {all_metrics[:,1].mean():.4f} ± {all_metrics[:,1].std():.4f}")
    print(f"R:    {all_metrics[:,2].mean():.4f} ± {all_metrics[:,2].std():.4f}")

if __name__ == "__main__":
    main()
