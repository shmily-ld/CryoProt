import os
import pickle
import pandas as pd
import torch
from tqdm import tqdm
from transformers import EsmTokenizer, EsmModel

CSV_PATH = "dataset.csv"
OUT_PATH = "dataset.pkl"

ESM_LOCAL_DIR = "../../ESM_PLM/esm2_t30_150M_UR50D"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_esm():
    print("🔹 Loading ESM...")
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


def get_esm_embedding(seq, tokenizer, model):
    inputs = tokenizer(
        seq,
        return_tensors="pt",
        add_special_tokens=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    emb = outputs.last_hidden_state[0, 1:-1]  

    return emb.cpu().numpy()


def build_dataset():
    df = pd.read_csv(CSV_PATH)

    tokenizer, model = load_esm()

    dataset = []

    for i, row in tqdm(df.iterrows(), total=len(df)):
        seq = row["HCDR3"]
        label = row["lgkd"]   

        if not isinstance(seq, str) or len(seq) == 0:
            continue

        try:
            emb = get_esm_embedding(seq, tokenizer, model)
        except Exception as e:
            print(f"Skip {i}: {e}")
            continue

        sample = {
            "seq": seq,
            "esm_emb": emb.astype("float32"),
            "label": float(label)
        }

        dataset.append(sample)

    with open(OUT_PATH, "wb") as f:
        pickle.dump(dataset, f)

    print(f"✅ Done! Total samples: {len(dataset)}")


if __name__ == "__main__":
    build_dataset()
