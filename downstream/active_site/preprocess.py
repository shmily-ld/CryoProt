import os
import pickle
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import EsmTokenizer, EsmModel


CSV_PATH = "dataset.csv"  
OUT_PATH = "dataset.pkl"         

ESM_LOCAL_DIR = "../../ESM_PLM/esm2_t30_150M_UR50D"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LEN = 1024


def load_esm():
    print("🔹 Loading local HuggingFace ESM-2 ...")
    tokenizer = EsmTokenizer.from_pretrained(
        ESM_LOCAL_DIR,
        local_files_only=True
    )
    model = EsmModel.from_pretrained(
        ESM_LOCAL_DIR,
        local_files_only=True
    )
    model.eval().to(DEVICE)
    return tokenizer, model



def get_esm_embedding(sequence, tokenizer, model):
    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True,
        truncation=True,
        max_length=MAX_LEN
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)


    emb = outputs.last_hidden_state[0, 1:-1]  # [L, D]

    return emb.cpu().numpy()



def parse_active_site(site_str, seq_len):

    label = np.zeros(seq_len, dtype=np.int64)

    if not isinstance(site_str, str) or site_str.strip() == "":
        return label

    try:
        indices = [int(x) for x in site_str.split(",")]

        for idx in indices:
            if 1 <= idx <= seq_len:   # 1-based → 0-based
                label[idx - 1] = 1
    except:
        pass

    return label



def build_dataset():
    print("🔹 Loading CSV...")
    df = pd.read_csv(CSV_PATH)

    tokenizer, model = load_esm()

    dataset = []

    print("🔹 Processing sequences...")

    for i, row in tqdm(df.iterrows(), total=len(df)):
        seq = row["Sequence"]
        site = row["Active site"]


        if not isinstance(seq, str) or len(seq) == 0:
            continue

        if len(seq) > MAX_LEN:
            continue


        try:
            emb = get_esm_embedding(seq, tokenizer, model)  # [L, D]
        except Exception as e:
            print(f"❌ Skip {i}, ESM error:", e)
            continue

        label = parse_active_site(site, len(seq))

        if emb.shape[0] != len(seq):
            print(f"❌ Length mismatch at {i}")
            continue

        sample = {
            "seq": seq,
            "esm_emb": emb.astype(np.float32),
            "label": label.astype(np.int64)
        }

        dataset.append(sample)

    print("🔹 Saving dataset...")
    with open(OUT_PATH, "wb") as f:
        pickle.dump(dataset, f)

    print(f"✅ Done! Total samples: {len(dataset)}")


if __name__ == "__main__":
    build_dataset()
