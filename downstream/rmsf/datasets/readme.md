# Protein Flexibility Prediction

This project focuses on protein residue flexibility prediction (RMSF prediction) using protein structure data from PDB files.

---

## 📦 Dataset Download

Please download the RMSF-annotated PDB dataset from the following link:

https://figshare.com/articles/dataset/RMSF_annotated_PDB_files_and_Web-fronted_RMSF-net_installation_file_/25893670

---

## 📁 Data Directory

After downloading, place all PDB files into the following directory:

```
RMSFNet_datasets/rmsf_pdb
```


---

## ⚙️ Data Preprocessing

After placing the dataset in the correct directory, run the preprocessing script in the current root directory:

```bash
python preprocess.py
```