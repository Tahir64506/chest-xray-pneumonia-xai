# Chest X-Ray Pneumonia Detection (PyTorch + Grad-CAM + Gradio)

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

## Results
![Confusion matrix](outputs/confusion_matrix.png)
![Grad-CAM example](outputs/gradcam_example.png)

Full metrics: [`outputs/metrics.json`](outputs/metrics.json)

## App screenshots (test images)
Predicted pneumonia (score 1.0000):

![Predicted pneumonia](screenshots/test_pneumonia_prediction.png)

Predicted no pneumonia (score 0.1801):

![Predicted no pneumonia](screenshots/test_normal_prediction.png)

Grad-CAM is not reliable evidence of where disease is. In the first example the strongest hotspot is near external wires at the shoulder, and in the second the hotspots are on the shoulders, outside the lungs.

## Earlier experiment
The original notebook is kept in `notebooks/NIH_Chest_XRay_Pneumonia_GradCAM.ipynb`.

On the NIH sample (62 pneumonia images of 5,606) the model reached test ROC-AUC 0.686 and precision 0.038, too little data to be useful. Release `v1.0.0` holds those weights, which do not load with the current code.
