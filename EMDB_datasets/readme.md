# CryoProt Pretraining Dataset Download

This dataset is used for pretraining the **CryoProt framework**, which learns protein representations from Cryo-EM density maps.

---

## 📦 Dataset Overview

We provide a curated list of high-quality Cryo-EM structures in:

EMDB_filtered_2A_4A.csv


This file contains:
- PDB IDs
- EMDB IDs
- Corresponding resolution information (2Å–4Å filtered structures)

---

## ⚙️ Data Construction

After downloading the required structures, you can generate pretraining-ready data by running:

```bash
python build_pkt_from_emdb.py
```

This script will:

- Download and parse Cryo-EM density maps
- Extract protein structures
- Convert them into `.pkt` format for pretraining

------

## ⚠️ Disk Space Requirement

Please ensure sufficient disk space before running preprocessing, as Cryo-EM density map processing may require large storage capacity.

------

## 📁 Example Processed File

We provide an example processed pretraining file:

```
EMD-13830_7q5a.pkt
```

This file represents a processed protein structure ready for CryoProt pretraining.

------

## 🧪 Inspect Processed Data

You can inspect the generated `.pkt` file by running:

```
python read_pkt.py
```