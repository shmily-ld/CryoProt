import os
import re
import pickle
import pandas as pd
from Bio import PDB
from tqdm import tqdm
import math
import torch
from transformers import EsmTokenizer, EsmModel  


CSV_FILE = "skempi_v2_clean_ddG.csv"
PDB_DIR = "SKEMPI2_PDBs/PDBs"
OUTPUT_PKL = "binding_ddG_dataset.pkl"
ESM_LOCAL_DIR = "../../ESM_PLM/esm2_t30_150M_UR50D"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def parse_mutation(m):

    m = m.strip()
    match = re.match(r"([A-Z]+)(\d+)([A-Z]+)", m)
    if match:
        wt_res, pos, mut_res = match.groups()
        return wt_res, int(pos), mut_res
    else:
        return None


from Bio.PDB import Polypeptide

def extract_sequence_from_pdb(pdb_file):

    parser = PDB.PDBParser(QUIET=True)
    structure = parser.get_structure("protein", pdb_file)
    seq = ""
    for model in structure:
        for chain in model:
            for res in chain:
                if PDB.is_aa(res, standard=True):
                    seq += Polypeptide.protein_letters_3to1.get(res.get_resname(), "X")
    return seq




def apply_mutations(wt_seq, mutations):

    seq_list = list(wt_seq)
    for wt, pos, mut in mutations:
        idx = pos - 1  
        if idx < 0 or idx >= len(seq_list):
            print(f"⚠️ Mutation position {pos} out of range")
            continue
        seq_list[idx] = mut
    return "".join(seq_list)

print("🔹 Loading ESM (HuggingFace)...")
tokenizer = EsmTokenizer.from_pretrained(
    ESM_LOCAL_DIR,
    local_files_only=True
)
model = EsmModel.from_pretrained(
    ESM_LOCAL_DIR,
    local_files_only=True
)
model.eval().to(DEVICE)


def get_esm_embedding(seq):
    inputs = tokenizer(
        seq,
        return_tensors="pt",
        add_special_tokens=True
    ).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)

    emb = outputs.last_hidden_state[0, 1:-1]
    return emb.cpu().numpy()

df = pd.read_csv(CSV_FILE, sep=";")
print(f"Total rows: {len(df)}")

samples = []
for _, row in tqdm(df.iterrows(), total=len(df)):
    pdb_id_full = row['#Pdb']
    pdb_file = os.path.join(PDB_DIR, f"{pdb_id_full.split('_')[0]}.pdb")

    if not os.path.exists(pdb_file):
        print(f"⚠️ PDB file not found: {pdb_file}")
        continue

    wt_seq = extract_sequence_from_pdb(pdb_file)
    if not wt_seq:
        print(f"⚠️ Failed to extract sequence: {pdb_file}")
        continue

    mut_str = row['Mutation(s)_cleaned']
    mutations = []
    for m in mut_str.split(","):
        parsed = parse_mutation(m)
        if parsed is None:
            print(f"⚠️ Mutation parse error: {m}")
            continue
        mutations.append(parsed)

    if not mutations:
        continue

    mut_seq = apply_mutations(wt_seq, mutations)

    try:
        kd_mut = float(row['Affinity_mut_parsed'])
        kd_wt = float(row['Affinity_wt_parsed'])
        ddG = abs(math.log10(kd_mut / kd_wt))
    except:
        ddG = None

    if ddG is None or math.isnan(ddG):
        continue

    try:
        wt_emb = get_esm_embedding(wt_seq)
        mut_emb = get_esm_embedding(mut_seq)
    except Exception as e:
        print(f"⚠️ ESM embedding failed for {pdb_id_full}: {e}")
        continue

    samples.append({
        "pdb_id": pdb_id_full,
        "wt_seq": wt_seq,
        "mut_seq": mut_seq,
        "mutations": mutations,
        "ddG": ddG,
        "wt_emb": wt_emb,
        "mut_emb": mut_emb
    })

with open(OUTPUT_PKL, "wb") as f:
    pickle.dump(samples, f)

print(f"✅ Total samples: {len(samples)}")
print(f"Saved to {OUTPUT_PKL}")
