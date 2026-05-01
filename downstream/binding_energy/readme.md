# Mutation-induced Binding Free Energy Change (ΔΔG) Prediction

This project focuses on predicting mutation-induced changes in binding free energy (ΔΔG) for protein–protein interactions. The goal is to estimate how point mutations affect binding affinity.

---

## 📦 Dataset Download

Please download the SKEMPI v2 dataset from the official source:

https://life.bsc.es/pid/skempi2/database/index

---

## 📁 Data Processing

After downloading the raw dataset, you need to preprocess it.

### Step 1: Format Conversion

The original SKEMPI v2 file uses semicolon-separated (`;`) format. Please split the raw file into structured columns.

### Step 2: Save Processed File

Save the cleaned and processed dataset as:

skempi_v2_clean_ddG.csv


---

## ⚙️ Data Preprocessing

After preparing `skempi_v2_clean_ddG.csv`, place it in the current project directory.

Then run the preprocessing script:

```bash
python preprocess.py
```