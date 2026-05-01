# Protein Active Site Identification

This project focuses on protein active site identification using sequence-based learning methods.

The task is formulated as a sequence-to-site prediction problem, where the model learns to predict active residue positions from protein sequences.

---

## 📦 Dataset Download

Please download the dataset from the following GitHub repository:

https://github.com/Gift-OYS/MMSite

---

## 📁 Data Format

After downloading, you need to preprocess the dataset into a CSV file with the following two columns:

- **Sequence**
- **Active site**

### Example format:

Sequence,Active site
MLNMVDQK,42,45,148
ACDEFGHIK,10,25


- `Sequence`: amino acid sequence of the protein
- `Active site`: comma-separated residue indices indicating active sites

---

## ⚙️ Data Preprocessing

After preparing the CSV file, place it in the project root directory.

Then run the preprocessing script:

```bash
python preprocess.py