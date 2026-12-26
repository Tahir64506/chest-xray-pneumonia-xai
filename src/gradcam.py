import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class XRayGradCAM:
    """Wrapper around Grad-CAM for DenseNet-121 chest X-ray explainability."""

    def __init__(self, model: torch.nn.Module, eval_transform, device: torch.device, image_size: int = 224):
        self.model = model
        self.eval_transform = eval_transform
        self.device = device
        self.image_size = image_size
        self.cam = GradCAM(model=self.model, target_layers=[self.model.features[-1]])

    def predict_and_explain(self, image: np.ndarray, threshold: float = 0.5):
        img_pil = Image.fromarray(image).convert("RGB").resize((self.image_size, self.image_size))
        rgb_norm = np.array(img_pil, dtype=np.float32) / 255.0
        input_tensor = self.eval_transform(img_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            prob_pneumonia = float(torch.sigmoid(self.model(input_tensor)).item())

        grayscale_cam = self.cam(input_tensor=input_tensor)[0, :]
        heatmap_overlay = show_cam_on_image(rgb_norm, grayscale_cam, use_rgb=True)

        pred_label = "PNEUMONIA" if prob_pneumonia >= threshold else "NO PNEUMONIA"
        return pred_label, prob_pneumonia, heatmap_overlay
