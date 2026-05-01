# Protein–Protein Binding Affinity Prediction

This project focuses on protein–protein binding affinity prediction. The goal is to predict binding strength (KD values) between protein pairs using sequence-based representations.

---

## 📦 Dataset Download

Please download the dataset from the following GitHub repository:

https://github.com/AbSciBio/unlocking-de-novo-antibody-design

---

## 📁 Data Format

After downloading, organize the dataset into a CSV file named:

dataset.csv


The file should contain the following columns:

- **HCDR3**: protein sequence (antibody heavy chain CDR3 region)
- **KD (nM)**: binding affinity in nanomolar
- **lgkd**: logarithmic transformed KD value

### Example format:

HCDR3,KD (nM),lgkd
TRYFFNGWYYFDV,0.94,9.03
ARYYYGFYYFDY,1.21,8.92


---

## ⚙️ Data Preprocessing

After preparing the `dataset.csv` file, place it in the current project root directory.

Then run the preprocessing script:

```bash
python preprocess.py