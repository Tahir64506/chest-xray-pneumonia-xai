# AI-Based Chest X-Ray Analysis & Pneumonia Detection (PyTorch + Grad-CAM + Gradio)

An end-to-end medical imaging prototype using **DenseNet-121** transfer learning, **patient-grouped splitting**, **Grad-CAM** explainability, and an interactive **Gradio** web interface on the **NIH Chest X-ray sample dataset** (`nih-chest-xrays/sample`).

> **Disclaimer:** This project is for **educational and research purposes only**. It is **not** intended for clinical diagnosis or medical decision-making.

## Repository Structure

```text
chest-xray-pneumonia-xai/
├── app.py                  # Interactive Gradio web app (inference + Grad-CAM)
├── config.yaml             # Dataset, training, and evaluation configuration
├── requirements.txt        # Python dependencies
├── .gitignore              # Excludes checkpoints (*.pt), caches, and temp files
├── notebooks/
│   └── NIH_Chest_XRay_Pneumonia_GradCAM.ipynb  # Complete organized Colab notebook
├── src/
│   ├── __init__.py
│   ├── dataset.py          # kagglehub download, PNG deduplication, Patient ID split, DataLoaders
│   ├── model.py            # DenseNet-121 builder & checkpoint loader
│   ├── train.py            # Training loop with weighted BCEWithLogitsLoss
│   ├── evaluate.py         # Test metrics & confusion matrix plotting
│   └── gradcam.py          # Grad-CAM heatmap overlay wrapper
└── outputs/
    └── metrics.json        # Recorded metrics from Google Colab T4 GPU run
```

## Dataset & Split

- **Source:** `nih-chest-xrays/sample` via `kagglehub`
- **Unique Images:** `5,606` (nested duplicate PNG paths are automatically deduplicated by `Image Index`)
- **Pneumonia Positive:** `62 / 5,606` (`1.11%`)
- **Leakage Prevention:** Split grouped by `Patient ID` (`GroupShuffleSplit`)
  - **Train:** `3,897` images (`43` Pneumonia positive)
  - **Validation:** `868` images (`8` Pneumonia positive)
  - **Test:** `841` images (`11` Pneumonia positive)

## Recorded Colab Results (T4 GPU, 5 Epochs)

- **Best Validation ROC-AUC:** `0.5456` (Epoch 4)
- **Test Metrics (Threshold = `0.5`):**
  - **ROC-AUC:** `0.6860`
  - **Accuracy:** `0.8728`
  - **Precision:** `0.0385`
  - **Recall (Sensitivity):** `0.3636`
  - **F1-Score:** `0.0696`

## Quickstart

```bash
pip install -r requirements.txt

# 1. Train DenseNet-121 (auto-downloads NIH sample via kagglehub)
python -m src.train --config config.yaml

# 2. Evaluate on held-out test split
python -m src.evaluate --config config.yaml --checkpoint best_densenet121_nih.pt

# 3. Launch Gradio web app
python app.py --config config.yaml --checkpoint best_densenet121_nih.pt --share
```

## Model Weights & Release (`v1.0.0`)

The trained **DenseNet-121** checkpoint (`best_densenet121_nih.pt`, ~27 MB) is published on the [GitHub Releases](https://github.com/Tahir64506/chest-xray-pneumonia-xai/releases/tag/v1.0.0) page rather than tracked in Git history.

1. Download `best_densenet121_nih.pt` from the `v1.0.0` release assets and place it in the project root (`chest-xray-pneumonia-xai/best_densenet121_nih.pt`).
2. Run evaluation or launch the Gradio interface:
   ```bash
   python -m src.evaluate --config config.yaml --checkpoint best_densenet121_nih.pt
   python app.py --config config.yaml --checkpoint best_densenet121_nih.pt --share

Large binary checkpoints (`best_densenet121_nih.pt`, ~27 MB) are excluded via `.gitignore`. Store trained weights in Google Drive or attach them as a GitHub Release.
