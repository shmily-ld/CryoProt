import torch
from torch.utils.data import DataLoader
from tqdm import tqdm   
from config import *

from models.pretrain_model import CryoEMPretrainModel
from train.dataset import PKTDataset
from train.loss import compute_loss


print("Loading dataset...")
dataset = PKTDataset(PKT_DIR)
print(f"Dataset loaded. Total samples: {len(dataset)}")

loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = CryoEMPretrainModel().cuda()
opt = torch.optim.AdamW(
    model.parameters(),
    lr=PRETRAIN_LR,
    weight_decay=PRETRAIN_WEIGHT_DECAY
)

for epoch in range(PRETRAIN_EPOCHS):
    model.train()
    total_loss = total_l1 = total_l2 = total_l3 = 0.0

    print(f"\n===== Epoch {epoch} =====")

    pbar = tqdm(loader, desc=f"Epoch {epoch}", leave=False)

    for esm, box, coord, mask in pbar:
        esm, box, coord, mask = (
            esm.cuda(), box.cuda(), coord.cuda(), mask.cuda()
        )

        box_mask = (torch.rand_like(mask) < MASK_RATIO) & mask.bool()

        out = model(esm, box, coord, mask, box_mask)
        loss, l1, l2, l3 = compute_loss(out, mask, box_mask)

        opt.zero_grad()
        loss.backward()
        opt.step()

        total_loss += loss.item()
        total_l1 += l1.item()
        total_l2 += l2.item()
        total_l3 += l3.item()

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "l1": f"{l1.item():.4f}",
            "l2": f"{l2.item():.4f}",
            "l3": f"{l3.item():.4f}"
        })

    print(
        f"[Epoch {epoch:03d}] "
        f"loss={total_loss/len(loader):.4f} "
        f"seq2box={total_l1/len(loader):.4f} "
        f"maskbox={total_l2/len(loader):.4f} "
        f"MODALITY={total_l3 / len(loader):.4f}"
    )

    if (epoch + 1) % SAVE_EVERY == 0:
        import os
        os.makedirs(PRETRAIN_CKPT_DIR, exist_ok=True)
        SAVE_PATH = f"{PRETRAIN_CKPT_DIR}/pretrain_epoch_{epoch}.pt"

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "config": {
                    "EMB_DIM": EMB_DIM,
                    "MASK_RATIO": MASK_RATIO,
                    "PRETRAIN_LR": PRETRAIN_LR,
                }
            },
            SAVE_PATH
        )
