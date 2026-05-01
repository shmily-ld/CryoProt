# coding=utf-8
import os
import csv
import pickle
import torch
import numpy as np

from transformers import EsmModel, EsmTokenizer
from Bio.PDB import PDBParser

CSV_PATH = "RMSFNet_datasets/pdb_to_emdb.csv"   # emdb_id,resolution,fitted_pdbs
PDB_DIR = "RMSFNet_datasets/rmsf_pdb"                 # xxxx.pdb
OUT_DIR = "RMSFNet_datasets/dataset"                  #  .pkt

ESM_LOCAL_DIR = "../../../ESM_PLM/esm2_t30_150M_UR50D"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUT_DIR, exist_ok=True)

def load_csv(csv_path):
    pairs = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            emdb_id = row["emdb_id"].strip()
            pdb_id = row["pdb_id"].strip()
            if emdb_id and pdb_id:
                pairs.append((emdb_id, pdb_id))
    return pairs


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


def three_to_one(resname):
    table = {
        "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E",
        "PHE": "F", "GLY": "G", "HIS": "H", "ILE": "I",
        "LYS": "K", "LEU": "L", "MET": "M", "ASN": "N",
        "PRO": "P", "GLN": "Q", "ARG": "R", "SER": "S",
        "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y"
    }
    return table.get(resname, None)


def parse_pdb(pdb_path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_path)

    seq = []
    rmsf_list = []

    for model in structure:
        for chain in model:
            for res in chain:
                aa = three_to_one(res.get_resname())
                if aa is None:
                    continue

                b_factors = []
                for atom in res:
                    bf = atom.get_bfactor()
                    if bf is not None:
                        b_factors.append(bf)

                if len(b_factors) == 0:
                    continue

                # RMSF: log -> mean
                b_factors = np.array(b_factors, dtype=np.float32)

                rmsf = float(b_factors.mean())

                seq.append(aa)
                rmsf_list.append(rmsf)

        break 

    return "".join(seq), np.asarray(rmsf_list, dtype=np.float32)


def get_esm_embedding(sequence, tokenizer, model):
    inputs = tokenizer(
        sequence,
        return_tensors="pt",
        add_special_tokens=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    emb = outputs.last_hidden_state[0, 1:-1]
    return emb.cpu().numpy()   # [L, 640]

def has_nan(pkt):
    if np.isnan(pkt["esm_embedding"]).any():
        return True
    if np.isnan(pkt["rmsf"]).any():
        return True
    if len(pkt["esm_embedding"]) != len(pkt["rmsf"]):
        return True
    return False

def main():
    tokenizer, esm_model = load_esm()
    pairs = load_csv(CSV_PATH)

    print(f"🔹 Total samples: {len(pairs)}")

    for emdb_id, pdb_id in pairs:
        pdb_path = os.path.join(PDB_DIR, f"{pdb_id}.pdb")

        if not os.path.exists(pdb_path):
            print(f"❌ PDB not found: {pdb_path}")
            continue

        print(f"🔹 Processing {emdb_id} + {pdb_id}")

        seq, rmsf = parse_pdb(pdb_path)
        if len(seq) == 0:
            print("❌ Empty sequence")
            continue

        esm_emb = get_esm_embedding(seq, tokenizer, esm_model)

        pkt = {
            "emdb_id": emdb_id,
            "pdb_id": pdb_id,
            "sequence": seq,
            "esm_embedding": esm_emb,  # [L, 640]
            "rmsf": rmsf              # [L]
        }

        if has_nan(pkt):
            print("⚠ Found NaN or length mismatch, skip this sample")
            continue

        out_path = os.path.join(
            OUT_DIR, f"{emdb_id}_{pdb_id}.pkt"
        )
        with open(out_path, "wb") as f:
            pickle.dump(pkt, f)

        print(f"✅ Saved: {out_path}")

        try:
            os.remove(pdb_path)
            print(f"🗑 Deleted raw file: {os.path.basename(pdb_path)}")
        except Exception as e:
            print(f"⚠ Failed to delete PDB: {e}")


if __name__ == "__main__":
    main()
