# Case Study Reproduction

This directory provides the complete prediction code and supporting files for reproducing the three RMSF prediction case studies (3J9D, 3J9E, and 5I68) reported in our paper.

## Data Sources

- **PDB files:** The protein structure files are obtained from the RMSFNet dataset.
- **PKT files:** The corresponding preprocessed `.pkt` files can be generated following the instructions provided in the **Data Preprocessing** section of the repository.

## Reproduction

Run the following command from the root directory of the repository:

```bash
python -m Case.predict
```

The script evaluates the five fine-tuned checkpoints for each protein, selects the fold with the lowest RMSE, and generates PDB files containing the predicted and ground-truth RMSF values in the B-factor field.

## Reproduction Results

The `predict.png` file in this directory contains a screenshot of our local reproduction test results.

The reproduced RMSE values are consistent with those reported in the original paper, confirming that the reported case-study results can be reproduced using our official prediction pipeline.
