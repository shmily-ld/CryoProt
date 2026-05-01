# config.py
# config.py
import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

PKT_DIR = os.path.join(
    PROJECT_ROOT,
    "EMDB_datasets",
    "tmp_dataset"
)

# ========= data =========
MAX_LEN = 1024
BOX_SIZE = 10

# ========= dimensions =========
ESM_DIM = 640
EMB_DIM = 240
BOX_FLAT_DIM = BOX_SIZE ** 3

# ========= transformer =========
NUM_LAYERS = 6
NUM_HEADS = 8
NUM_KV_HEADS = 2
FFN_DIM = 256
DROPOUT = 0.1

# ========= training =========
PRETRAIN_EPOCHS = 10
PRETRAIN_LR = 1e-4
PRETRAIN_WEIGHT_DECAY = 1e-2

BATCH_SIZE = 48
MASK_RATIO = 0.15

LOSS_W_SEQ2BOX = 1.0
LOSS_W_MASKBOX = 0.5
LOSS_W_MODALITY = 0.3


# ========= save =========
PRETRAIN_CKPT_DIR = "checkpoints/pretrain"
SAVE_EVERY = 1