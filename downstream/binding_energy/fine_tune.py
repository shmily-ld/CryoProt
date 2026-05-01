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
PKL_PATH = "downstream/binding_energy/binding_ddG_dataset.pkl"
PRETRAIN_CKPT = "checkpoints/pretrain/pretrain_epoch_10.pt"
BATCH_SIZE = 256
EPOCHS = 500
LR = 1e-4
WEIGHT_DECAY = 1e-4
NUM_FOLDS = 5
FREEZE_BACKBONE = True  # fine-tune backbone

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CKPT_ROOT = "checkpoints"

WT_EMB_DIM = 640
MUT_EMB_DIM = 640
BACKBONE_OUT_DIM = 240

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
class BindingDDGDataset(Dataset):
    def __init__(self, pkl_path):
        with open(pkl_path, "rb") as f:
            self.samples = pickle.load(f)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        wt_emb = torch.tensor(item["wt_emb"], dtype=torch.float)
        mut_emb = torch.tensor(item["mut_emb"], dtype=torch.float)
        ddG = torch.tensor(item["ddG"], dtype=torch.float)
        return wt_emb, mut_emb, ddG

def collate_fn(batch):
    wt_embs, mut_embs, labels = zip(*batch)
    lengths = [x.size(0) for x in wt_embs]
    max_len = max(lengths)
    emb_dim = wt_embs[0].size(-1)

    wt_pad = torch.zeros(len(batch), max_len, emb_dim)
    mut_pad = torch.zeros(len(batch), max_len, emb_dim)
    mask = torch.zeros(len(batch), max_len)

    for i, (wt, mut) in enumerate(zip(wt_embs, mut_embs)):
        L = wt.size(0)
        wt_pad[i, :L] = wt
        mut_pad[i, :L] = mut
        mask[i, :L] = 1

    labels = torch.stack(labels)
    return wt_pad, mut_pad, mask, labels

# =====================
# Model
# =====================
class DDGModel(nn.Module):
    def __init__(self, pretrain_ckpt=None):
        super().__init__()
        self.wt_backbone = Seq2BoxBackbone(WT_EMB_DIM, BACKBONE_OUT_DIM)
        self.mut_backbone = Seq2BoxBackbone(MUT_EMB_DIM, BACKBONE_OUT_DIM)

        # ===== Load pretrain backbone =====
        if pretrain_ckpt and os.path.exists(pretrain_ckpt):
            print(f"🔹 Loading pretrain checkpoint: {pretrain_ckpt}")
            ckpt = torch.load(pretrain_ckpt, map_location="cpu")
            state_dict = ckpt["model_state_dict"]
            wt_dict = {k.replace("backbone.", ""): v for k, v in state_dict.items() if "backbone" in k}
            self.wt_backbone.load_state_dict(wt_dict, strict=False)
            self.mut_backbone.load_state_dict(wt_dict, strict=False)

        self.head = nn.Sequential(
            nn.Linear(BACKBONE_OUT_DIM*2, BACKBONE_OUT_DIM),
            nn.ReLU(),
            nn.Linear(BACKBONE_OUT_DIM, 1)
        )

    def forward(self, wt_emb, mut_emb, mask):
        seq_wt, box_wt = self.wt_backbone(wt_emb)
        seq_mut, box_mut = self.mut_backbone(mut_emb)

        x_wt = seq_wt + box_wt
        x_mut = seq_mut + box_mut

        x = torch.cat([x_wt, x_mut], dim=-1)  # [B, L, 2D]

        mask = mask.unsqueeze(-1)
        x = x * mask
        x = x.sum(dim=1) / (mask.sum(dim=1) + 1e-8)

        out = self.head(x).squeeze(-1)
        return out

# =====================
# Metrics
# =====================
def compute_metrics(pred, target):
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    rmse = np.sqrt(((pred - target) ** 2).mean())
    pearson = pearsonr(pred, target)[0]
    spearman = spearmanr(pred, target)[0]
    mae = np.mean(np.abs(pred - target))
    return rmse, pearson, spearman, mae

# =====================
# Training
# =====================
def run_fold(fold, train_idx, val_idx, dataset):
    print(f"\n===== Fold {fold} =====")
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    model = DDGModel(pretrain_ckpt=PRETRAIN_CKPT).to(DEVICE)

    if FREEZE_BACKBONE:
        for p in model.wt_backbone.parameters():
            p.requires_grad = False
        for p in model.mut_backbone.parameters():
            p.requires_grad = False

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR, weight_decay=WEIGHT_DECAY)

    # ===== Training loop =====
    for epoch in range(EPOCHS):
        print(epoch)
        model.train()
        for wt, mut, mask, label in train_loader:
            wt, mut, mask, label = wt.to(DEVICE), mut.to(DEVICE), mask.to(DEVICE), label.to(DEVICE)
            pred = model(wt, mut, mask)

            if torch.isnan(pred).any() or torch.isinf(pred).any():
                print("Pred contains NaN or Inf!")

            loss = F.mse_loss(pred, label)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # ===== Evaluation =====
    model.eval()
    preds, gts = [], []
    with torch.no_grad():
        for wt, mut, mask, label in val_loader:
            wt, mut, mask, label = wt.to(DEVICE), mut.to(DEVICE), mask.to(DEVICE), label.to(DEVICE)
            pred = model(wt, mut, mask)
            preds.append(pred)
            gts.append(label)

    preds = torch.cat(preds)
    gts = torch.cat(gts)
    rmse, pearson, spearman, mae = compute_metrics(preds, gts)

    # ===== Save =====
    mode = "finetune" if not FREEZE_BACKBONE else "unfinetune"
    save_dir = os.path.join(CKPT_ROOT, mode)
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"binding_ddG_fold{fold}.pt")
    torch.save({
        "model_state_dict": model.state_dict(),
        "metrics": {"rmse": rmse, "pearson": pearson, "spearman": spearman, "mae": mae}
    }, save_path)

    print(f"✔ Saved: {save_path}")
    print(f"RMSE={rmse:.4f}, Pearson={pearson:.4f}, Spearman={spearman:.4f}, MAE={mae:.4f}")
    return rmse, pearson, spearman, mae

# =====================
# Main
# =====================
def main():
    dataset = BindingDDGDataset(PKL_PATH)

    for idx, (_, _, ddG) in enumerate(dataset):
        if torch.isnan(ddG) or torch.isinf(ddG):
            print(f"NaN/Inf found in label at idx {idx}")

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
    print(f"MAE:      {all_metrics[:,3].mean():.4f} ± {all_metrics[:,3].std():.4f}")

if __name__ == "__main__":
    main()
