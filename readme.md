# CryoProt: A Protein Pretraining Framework with Cross-Box Interactions on Cryo-EM Density Maps

---

## 🧬 Overview

**CryoProt** is a protein pretraining framework designed to learn rich structural representations from Cryo-EM density maps via cross-box interaction modeling.

The framework supports:
- Protein pretraining on Cryo-EM density maps  
- Downstream task fine-tuning (e.g., RMSF prediction)  
- Inference using pretrained checkpoints  

---

## 📊 Model Architecture

![CryoProt Framework](plt/framework.png)

## ⚙️ Environment Setup

Create and activate the Conda environment:

```bash
conda env create -f CryoProt.yml
conda activate rmsf-net
```

## 📥 Pretrained ESM Model Download

Please download the pretrained protein language model **esm2_t30_150M_UR50D** and place it in the following directory:

```
ESM_PLM/esm2_t30_150M_UR50D
```

### Download link:

https://huggingface.co/Synthyra/ESM2-150M/tree/main

## 📦 Dataset Preparation

Due to dataset size, both pretraining and downstream datasets are not included in this repository.

You must download them manually.

### Required datasets:

- Pretraining dataset: `EMDB_datasets/`
- Downstream dataset: `downstream/`

Please refer to the `README.md` files inside:

- `EMDB_datasets/`
- `downstream/`

for detailed download instructions.

After downloading, place them in the corresponding directories.

------

## 🚀 Pretraining

Run pretraining from the root directory:

```
python -m train.pretrain_loop
```

This will start CryoProt pretraining on Cryo-EM density maps.

------

## 🔬 Downstream Fine-tuning

To fine-tune the pretrained model on downstream tasks (e.g., RMSF prediction):

```
python -m downstream.rmsf.fine_tune
```

------

## 🧪 Inference / Prediction

Pretrained backbone models and fine-tuned downstream models are stored in:

```
checkpoints/
```

Run prediction using:

```
python -m Case.predict
```

------

## 📌 Notes

- Ensure datasets are correctly placed before training.
- Pretrained models in `checkpoints/` can be directly used for downstream tasks.
- Training settings can be modified in `config.py`.

------

## 📬 Citation

Our paper has been accepted at **ICLR 2027**. If you use CryoProt in your research, please cite our work.

```bibtex
@inproceedings{luo2027cryoprot,
  title     = {{CryoProt}: A Protein Pretraining Framework with Cross-Box Interactions on {Cryo-EM} Density Maps},
  author    = {Luo, Dan and Lin, Xuan and Zhou, Peng and Zhu, Junwen and
               Ma, Tengfei and Zeng, Xiangxiang and Liu, Yiping},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

------

## 📧 Contact

For questions or issues, please contact danluo.ac@foxmail.com

