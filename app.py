import argparse

import gradio as gr
import torch
import yaml

from src.dataset import get_transforms
from src.gradcam import XRayGradCAM
from src.model import load_checkpoint


def launch_app(config_path="config.yaml", checkpoint_path=None, share=False):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, default_threshold = load_checkpoint(
        checkpoint_path or cfg["training"]["checkpoint_path"], device, cfg["training"]["dropout"])
    size = cfg["dataset"]["image_size"]
    _, eval_tf = get_transforms(size)
    explainer = XRayGradCAM(model, eval_tf, device, size)

    def analyze(image, threshold):
        if image is None:
            return "Please upload a chest X-ray image.", None
        prob, overlay = explainer.predict_and_explain(image)
        label = "PNEUMONIA" if prob >= threshold else "NO PNEUMONIA"
        return (f"Prediction: {label}\nModel score: {prob:.4f} (threshold {threshold:.2f})\n"
                "Educational prototype only, not for clinical diagnosis."), overlay

    gr.Interface(
        fn=analyze,
        inputs=[gr.Image(type="pil", label="Chest X-ray (PNG/JPG)"),
                gr.Slider(0.0, 1.0, value=default_threshold, step=0.01, label="Threshold")],
        outputs=[gr.Textbox(label="Result"), gr.Image(label="Grad-CAM: regions that drove the score")],
        title="Chest X-Ray Pneumonia Analysis (DenseNet-121 + Grad-CAM)",
    ).launch(share=share)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--checkpoint")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    launch_app(args.config, args.checkpoint, args.share)
