
import os
import torch
import pickle
import numpy as np
from scipy.stats import pearsonr, spearmanr

from models.seq2box_backbone import Seq2BoxBackbone
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ESM_DIM = 640
EMB_DIM = 240


# ===== model =====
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
        return self.head(x).squeeze(-1)


# ===== load pkt =====
def load_pkt(pkt_path):
    with open(pkt_path, "rb") as f:
        item = pickle.load(f)

    esm = torch.tensor(item["esm_embedding"], dtype=torch.float)
    rmsf = torch.tensor(item["rmsf"], dtype=torch.float)
    return esm, rmsf


# ===== metrics =====
def compute_metrics(pred, target):
    pred = pred.detach().cpu().numpy()
    target = target.detach().cpu().numpy()

    mse = ((pred - target) ** 2).mean()
    rmse = mse ** 0.5
    pearson = pearsonr(pred, target)[0]
    spearman = spearmanr(pred, target)[0]

    return rmse, pearson, spearman


# ===== evaluate one model =====
def eval_model(ckpt_path, esm, gt):
    model = RMSFModel().to(DEVICE)

    ckpt = torch.load(
        ckpt_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    esm = esm.unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        pred = model(esm).squeeze(0)

    return pred, compute_metrics(pred, gt)


# ===== select best fold =====
def select_best_fold(pkt_path):
    esm, gt = load_pkt(pkt_path)
    gt = gt.to(DEVICE)

    results = []

    for i in range(5):
        ckpt_path = f"checkpoints/finetune/rmsf_RMSFNet_fold{i}.pt"

        pred, (rmse, pearson, spearman) = eval_model(
            ckpt_path, esm, gt
        )

        print(
            f"Fold {i}: RMSE={rmse:.4f}, "
            f"R={pearson:.4f}, ρ={spearman:.4f}"
        )

        results.append((i, rmse, pearson, spearman, pred))

    best = sorted(results, key=lambda x: x[1])[0]

    print("\nBest fold:", best[0])
    print(
        f"RMSE={best[1]:.4f}, "
        f"R={best[2]:.4f}, ρ={best[3]:.4f}"
    )

    return best


# ===== write RMSF to PDB =====
def write_rmsf_to_pdb(pdb_in, pdb_out, rmsf_values):
    """
    rmsf_values: numpy array [L]
    """
    new_lines = []
    current_res_id = None
    res_idx = -1

    with open(pdb_in, "r") as f:
        for line in f:
            if line.startswith("ATOM"):
                res_id = int(line[22:26])

                if res_id != current_res_id:
                    current_res_id = res_id
                    res_idx += 1

                if res_idx < len(rmsf_values):
                    rmsf = rmsf_values[res_idx]
                else:
                    rmsf = 0.0

                # B-factor
                new_line = (
                    line[:60] +
                    f"{rmsf:6.2f}" +
                    line[66:]
                )
                new_lines.append(new_line)
            else:
                new_lines.append(line)

    with open(pdb_out, "w") as f:
        f.writelines(new_lines)


# ===== run =====
if __name__ == "__main__":

    # 三个蛋白质
    cases = [
        (
            "3J9D",
            "Case/emd_6239_3J9D_rmsf.pkt",
            "Case/3J9D_rmsf.pdb"
        ),
        (
            "3J9E",
            "Case/emd_6240_3J9E_rmsf.pkt",
            "Case/3J9E_rmsf.pdb"
        ),
        (
            "5I68",
            "Case/emd_8072_5I68_rmsf.pkt",
            "Case/5I68_rmsf.pdb"
        )
    ]

    output_dir = "Case/results"
    os.makedirs(output_dir, exist_ok=True)

    all_results = []

    for pdb_id, pkt_path, pdb_path in cases:

        print("\n" + "=" * 60)
        print(f"Processing protein: {pdb_id}")
        print("=" * 60)

        # ===== select best fold =====
        best = select_best_fold(pkt_path)

        best_pred = best[4].detach().cpu().numpy()

        # ===== ground truth =====
        _, gt = load_pkt(pkt_path)
        gt = gt.cpu().numpy()

        # ===== output paths =====
        pred_pdb = os.path.join(
            output_dir, f"{pdb_id}_pred_rmsf.pdb"
        )
        gt_pdb = os.path.join(
            output_dir, f"{pdb_id}_gt_rmsf.pdb"
        )

        # ===== write PDB =====
        write_rmsf_to_pdb(
            pdb_path,
            pred_pdb,
            best_pred
        )

        write_rmsf_to_pdb(
            pdb_path,
            gt_pdb,
            gt
        )

        print(f"\nGenerated: {pred_pdb}")
        print(f"Generated: {gt_pdb}")

        # 保存评估结果
        all_results.append({
            "PDB": pdb_id,
            "Fold": best[0],
            "RMSE": best[1],
            "Pearson": best[2],
            "Spearman": best[3]
        })

