# Chest X-Ray Pneumonia Detection (PyTorch + Grad-CAM + Gradio)

[![First experiment](https://img.shields.io/badge/First_experiment-Open_in_Colab-6E7781?logo=googlecolab)](https://colab.research.google.com/github/Tahir64506/chest-xray-pneumonia-xai/blob/main/notebooks/NIH_Chest_XRay_Pneumonia_GradCAM.ipynb)
[![Code](https://img.shields.io/badge/Code-Open_in_Colab-F9AB00?logo=googlecolab)](https://colab.research.google.com/github/Tahir64506/chest-xray-pneumonia-xai/blob/main/notebooks/Combined_Training.ipynb)
[![Demo](https://img.shields.io/badge/Demo-Run_in_Colab-2EA44F?logo=googlecolab)](https://colab.research.google.com/github/Tahir64506/chest-xray-pneumonia-xai/blob/main/notebooks/Demo.ipynb)
[![Release](https://img.shields.io/badge/Release-v3.0.0-0969DA?logo=github)](https://github.com/Tahir64506/chest-xray-pneumonia-xai/releases/tag/v3.0.0)

DenseNet-121 transfer learning with a patient-grouped split, a validation-chosen threshold, Grad-CAM and a Gradio app.

> Educational and research use only. Not for clinical diagnosis.

## Dataset
Kaggle `paultimothymooney/chest-xray-pneumonia`. All folders are pooled and re-split 70/15/15, grouped by patient IDs read from file names (best effort).

**Limitations:** the images are from children at a single medical centre, so results should not be assumed to hold for adults or other hospitals.

## Run (Colab, T4 GPU)
```bash
pip install -r requirements.txt
python -m src.train
python -m src.evaluate
python app.py --share
```

To skip training, download `best_densenet121.pt` from the [v2.0.0 release](https://github.com/Tahir64506/chest-xray-pneumonia-xai/releases/tag/v2.0.0) into the project folder, then run `python app.py --share`.

To use the newer combined model, download `best_densenet121_combined.pt` from the [v3.0.0 release](https://github.com/Tahir64506/chest-xray-pneumonia-xai/releases/tag/v3.0.0) into the project folder, then run `python app.py --config config_combined.yaml --share`. The Demo button runs this v3.0.0 model.

## Results
Test split: 880 images (618 pneumonia, 262 normal), threshold 0.51 chosen on validation data.

| Metric | Value |
|---|---|
| ROC-AUC | 0.991 |
| PR-AUC | 0.996 |
| Accuracy | 97.6% |
| Sensitivity | 98.2% |
| Specificity | 96.2% |
| Precision | 98.4% |
| F1 | 0.983 |

These come from the same single-source dataset of children's X-rays. They are not evidence of performance on adults or other hospitals.

![Confusion matrix](outputs/confusion_matrix.png)
![Grad-CAM example](outputs/gradcam_example.png)

Full metrics: [`outputs/metrics.json`](outputs/metrics.json)

## External test of the v2.0.0 model (RSNA, no retraining)
2,000 randomly sampled images (434 positive) from the RSNA Pneumonia Detection Challenge, mostly adults, with the same threshold.

| Metric | Internal test | RSNA |
|---|---|---|
| ROC-AUC | 0.991 | 0.799 |
| PR-AUC | 0.996 | 0.484 |
| Sensitivity | 98.2% | 96.8% |
| Specificity | 96.2% | 27.1% |

The model does not generalise well: it flags about half of normal images and 90% of abnormal images without lung opacity. The Grad-CAM peak falls inside a marked box for 22.6% of positives (12.2% expected by chance).

Full metrics: [`outputs/rsna_metrics.json`](outputs/rsna_metrics.json). Run with `python -m src.evaluate_rsna` (needs `pydicom` and Kaggle access to the competition).

## Combined training (children + RSNA)
Retrained on the children's X-rays plus 6,000 RSNA images (training and validation), with the same 2,000 RSNA test images held out. Threshold 0.42, chosen on validation data.

| Metric | Children only | Combined |
|---|---|---|
| Children's test ROC-AUC | 0.991 | 0.993 |
| Children's test sensitivity / specificity | 98.2% / 96.2% | 97.9% / 96.2% |
| RSNA ROC-AUC | 0.799 | 0.871 |
| RSNA PR-AUC | 0.484 | 0.650 |
| RSNA sensitivity | 96.8% | 68.2% |
| RSNA specificity | 27.1% | 87.0% |
| Grad-CAM peak inside box (chance 12.2%) | 22.6% | 27.9% |

Ranking on RSNA improved and false alarms fell sharply, but the new threshold misses about 32% of positive RSNA cases. This is not suitable for clinical use.

Full metrics: [`outputs/combined/`](outputs/combined). Run `python -m src.train_combined --rsna_path <folder>`.

## App screenshots (v3.0.0)
Predicted pneumonia (score 0.9998):

![Predicted pneumonia](screenshots/test_pneumonia_prediction.png)

Predicted no pneumonia (score 0.0055):

![Predicted no pneumonia](screenshots/test_normal_prediction.png)

Grad-CAM is not reliable evidence of where disease is. In the second example the hotspot is at the image edge near the side marker, outside the lungs.

## Earlier experiment
The original notebook is kept in `notebooks/NIH_Chest_XRay_Pneumonia_GradCAM.ipynb`.

On the NIH sample (62 pneumonia images of 5,606) the model reached test ROC-AUC 0.686 and precision 0.038, too little data to be useful. Release `v1.0.0` holds those weights, which do not load with the current code.

## License
Code: [MIT](LICENSE). The dataset is not included and keeps its own license on Kaggle.
