# coding=utf-8
import os
import csv
import gzip
import shutil
import pickle
import requests
import numpy as np
import torch
import mrcfile

from multiprocessing import Pool, cpu_count
from requests.adapters import HTTPAdapter
from requests.packages.urllib3.util.retry import Retry
from transformers import EsmModel, EsmTokenizer
from Bio.PDB import PDBParser

CSV_PATH = "./EMDB_filtered_2A_4A.csv"
OUT_DIR = "./tmp_dataset"

TMP_MAP_DIR = "./tmp_emdb_maps"
TMP_PDB_DIR = "./tmp_emdb_pdbs"

ESM_LOCAL_DIR = "../ESM_PLM/esm2_t30_150M_UR50D"

BOX_SIZE = 10
DEVICE = "cpu"         
MAX_NUM = None          
N_PROC = min(8, cpu_count())

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(TMP_MAP_DIR, exist_ok=True)
os.makedirs(TMP_PDB_DIR, exist_ok=True)


def make_session():
    s = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[502, 503, 504])
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s


def load_csv(csv_path, max_num=None):
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            rows.append(row)
            if max_num and i + 1 >= max_num:
                break
    return rows


def download_map(session, emdb_id):
    url = f"https://ftp.ebi.ac.uk/pub/databases/emdb/structures/EMD-{emdb_id}/map/emd_{emdb_id}.map.gz"
    gz = os.path.join(TMP_MAP_DIR, f"emd_{emdb_id}.map.gz")
    mp = os.path.join(TMP_MAP_DIR, f"emd_{emdb_id}.map")

    r = session.get(url, stream=True, timeout=60)
    if r.status_code != 200:
        raise RuntimeError("MAP not found")

    with open(gz, "wb") as f:
        for c in r.iter_content(8192):
            f.write(c)

    with gzip.open(gz, "rb") as fi, open(mp, "wb") as fo:
        shutil.copyfileobj(fi, fo)

    os.remove(gz)
    return mp

def download_pdb(session, pdb_id):
    pid = pdb_id.lower().replace(".pdb", "").replace(".ent", "")
    url = f"https://www.ebi.ac.uk/pdbe/entry-files/download/pdb{pid}.ent"
    path = os.path.join(TMP_PDB_DIR, f"pdb{pid}.ent")

    r = session.get(url, timeout=60)
    if r.status_code != 200:
        raise RuntimeError("PDB not found")

    with open(path, "wb") as f:
        f.write(r.content)

    return path


def three_to_one(resname):
    table = {
        "ALA":"A","CYS":"C","ASP":"D","GLU":"E","PHE":"F",
        "GLY":"G","HIS":"H","ILE":"I","LYS":"K","LEU":"L",
        "MET":"M","ASN":"N","PRO":"P","GLN":"Q","ARG":"R",
        "SER":"S","THR":"T","VAL":"V","TRP":"W","TYR":"Y"
    }
    return table.get(resname)

def parse_pdb(path):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("p", path)

    seq, coords = [], []
    for model in structure:
        for chain in model:
            for res in chain:
                if "CA" in res:
                    aa = three_to_one(res.get_resname())
                    if aa:
                        seq.append(aa)
                        coords.append(res["CA"].get_coord())
        break

    return "".join(seq), np.asarray(coords, dtype=np.float32)


def load_esm():
    tok = EsmTokenizer.from_pretrained(ESM_LOCAL_DIR, local_files_only=True)
    model = EsmModel.from_pretrained(ESM_LOCAL_DIR, local_files_only=True)
    model.eval().to(DEVICE)
    return tok, model

def get_esm_embedding(seq, tokenizer, model):
    x = tokenizer(seq, return_tensors="pt", add_special_tokens=True).to(DEVICE)
    with torch.no_grad():
        out = model(**x)
    return out.last_hidden_state[0, 1:-1].cpu().numpy()


def normalize_map_piecewise(data):
    data = data.astype(np.float32)
    m_med = np.median(data)
    m_top1 = np.percentile(data, 99.0)
    if not np.isfinite(m_med) or not np.isfinite(m_top1):
        raise ValueError
    if m_top1 - m_med < 1e-6:
        raise ValueError
    norm = np.zeros_like(data)
    mid = (data >= m_med) & (data < m_top1)
    norm[mid] = (data[mid] - m_med) / m_top1
    norm[data >= m_top1] = 1.0
    return np.clip(norm, 0.0, 1.0)

def extract_boxes(map_path, ca_coords, box_size):
    with mrcfile.open(map_path, permissive=True) as mrc:
        raw = mrc.data.copy()
        voxel = mrc.voxel_size
        origin = mrc.header.origin

    data = normalize_map_piecewise(raw)
    h = box_size // 2
    boxes = []

    for c in ca_coords:
        x = int((c[0] - origin.x) / voxel.x)
        y = int((c[1] - origin.y) / voxel.y)
        z = int((c[2] - origin.z) / voxel.z)
        box = data[z-h:z+h, y-h:y+h, x-h:x+h]
        if box.shape != (box_size,)*3:
            box = np.zeros((box_size,)*3, dtype=np.float32)
        boxes.append(box)

    return np.stack(boxes)


def init_worker():
    global tokenizer, esm_model, session
    tokenizer, esm_model = load_esm()
    session = make_session()

def worker(task):
    emdb_id, pdb_id = task
    map_path = None
    pdb_path = None

    try:
        map_path = download_map(session, emdb_id)
        pdb_path = download_pdb(session, pdb_id)

        seq, coords = parse_pdb(pdb_path)
        if len(seq) == 0:
            return

        esm = get_esm_embedding(seq, tokenizer, esm_model)
        boxes = extract_boxes(map_path, coords, BOX_SIZE)

        pkt = {
            "emdb_id": f"EMD-{emdb_id}",
            "pdb_id": pdb_id,
            "sequence": seq,
            "ca_coords": coords,
            "esm_embedding": esm,
            "map_boxes": boxes
        }

        out = os.path.join(OUT_DIR, f"EMD-{emdb_id}_{pdb_id}.pkt")
        with open(out, "wb") as f:
            pickle.dump(pkt, f)

        print(f"✅ {emdb_id} {pdb_id}")

    except Exception as e:
        print(f"❌ {emdb_id} {pdb_id}: {e}")

    finally:
        if pdb_path and os.path.exists(pdb_path):
            os.remove(pdb_path)
        if map_path and os.path.exists(map_path):
            os.remove(map_path)

# ================== Main ==================
def main():
    rows = load_csv(CSV_PATH, MAX_NUM)

    tasks = []
    for row in rows:
        emdb = row["emdb_id"].replace("EMD-", "").strip()
        pdbs = row["fitted_pdbs"].replace(";", ",").split(",")
        for p in pdbs:
            tasks.append((emdb, p.strip()))

    print(f"🚀 Total tasks: {len(tasks)}")
    print(f"🚀 Using {N_PROC} processes")

    with Pool(N_PROC, initializer=init_worker) as pool:
        pool.map(worker, tasks)

if __name__ == "__main__":
    main()
