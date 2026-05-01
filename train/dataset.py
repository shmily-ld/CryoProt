# train/dataset.py
import os
import pickle
import torch
from torch.utils.data import Dataset
from config import *


class PKTDataset(Dataset):
    def __init__(self, pkt_dir):
        self.samples = []
        total = 0
        bad = 0

        for fname in os.listdir(pkt_dir):
            if not fname.endswith(".pkt"):
                continue

            total += 1
            path = os.path.join(pkt_dir, fname)

            try:
                with open(path, "rb") as f:
                    data = pickle.load(f)

                if data.get("map_boxes") is None:
                    bad += 1
                    continue

                if not hasattr(data["map_boxes"], "shape"):
                    bad += 1
                    continue

                self.samples.append(path)

            except Exception as e:
                print(f"[PKTDataset] skip {fname}: {e}")
                bad += 1

        print(
            f"[PKTDataset] loaded {len(self.samples)} / {total} samples "
            f"(filtered {bad})"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        with open(self.samples[idx], "rb") as f:
            data = pickle.load(f)

        L = min(len(data["sequence"]), MAX_LEN)

        esm = torch.zeros(MAX_LEN, ESM_DIM)
        box = torch.zeros(MAX_LEN, BOX_SIZE, BOX_SIZE, BOX_SIZE)
        coord = torch.zeros(MAX_LEN, 3)
        mask = torch.zeros(MAX_LEN)

        esm[:L] = torch.from_numpy(data["esm_embedding"][:L])
        box[:L] = torch.from_numpy(data["map_boxes"][:L])
        coord[:L] = torch.from_numpy(data["ca_coords"][:L])
        mask[:L] = 1.0

        return esm, box, coord, mask
