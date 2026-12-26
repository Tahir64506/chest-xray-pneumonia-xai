import argparse
import yaml
import gradio as gr
import torch

from src.dataset import get_transforms
from src.gradcam import XRayGradCAM
from src.model import load_checkpoint


def launch_app(config_path: str = "config.yaml", checkpoint_path: str = None, share: bool = False):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    if checkpoint_path is None:
        checkpoint_path = cfg["training"]["checkpoint_path"]

    image_size = cfg["dataset"]["image_size"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_checkpoint(checkpoint_path, device=device, dropout=cfg["training"]["dropout"])
    _, eval_tf = get_transforms(image_size)
    explainer = XRayGradCAM(model=model, eval_transform=eval_tf, device=device, image_size=image_size)

    def analyze_xray(image, threshold=0.5):
        if image is None:
            return "Please upload a chest X-ray image.", None
        pred_label, prob_pneumonia, heatmap_overlay = explainer.predict_and_explain(image, threshold=threshold)
        summary = (
            f"Prediction: {pred_label}\n"
            f"Pneumonia Probability: {prob_pneumonia:.4f} (Threshold: {threshold:.2f})\n"
            f"Note: Educational/research prototype only — not for clinical diagnosis."
        )
        return summary, heatmap_overlay

    demo = gr.Interface(
        fn=analyze_xray,
        inputs=[
            gr.Image(label="Upload Chest X-Ray (PNG/JPG)"),
            gr.Slider(minimum=0.1, maximum=0.9, value=0.5, step=0.05, label="Classification Threshold"),
        ],
        outputs=[
            gr.Textbox(label="Model Prediction & Risk Score"),
            gr.Image(label="Grad-CAM Lung Region Heatmap"),
        ],
        title="Chest X-Ray Pneumonia Analysis (DenseNet-121 + Grad-CAM)",
        description="Upload a chest X-ray image to inspect Pneumonia probability and Grad-CAM activation regions.",
    )
    demo.launch(share=share, debug=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch Gradio web app for Chest X-Ray Pneumonia Detection")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    launch_app(config_path=args.config, checkpoint_path=args.checkpoint, share=args.share)
