import numpy as np
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image


class XRayGradCAM:
    def __init__(self, model, eval_transform, device, image_size=224):
        self.eval_transform = eval_transform
        self.device = device
        self.image_size = image_size
        self.cam = GradCAM(model=model, target_layers=[model.features[-1]])
        self.model = model

    def predict_and_explain(self, image: Image.Image):
        img = image.convert("RGB").resize((self.image_size, self.image_size))
        x = self.eval_transform(img).unsqueeze(0).to(self.device)
        prob = float(self.model(x).sigmoid().item())
        heat = self.cam(input_tensor=x, targets=None)[0]
        overlay = show_cam_on_image(np.float32(img) / 255.0, heat, use_rgb=True)
        return prob, overlay
