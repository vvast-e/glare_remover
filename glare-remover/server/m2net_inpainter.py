"""
Адаптер для M2-Net (Multi-stages Specular Highlight Detection and Removal in Multi-scenes).

Авторы публикуют две предобученные модели:
- Text_Face.mdl — обучена на лицах и тексте (наш случай)
- Nature.mdl    — обучена на природных сценах

Архитектура: GateGenerator с двухстадийным выходом + предсказание highlight-map (HFE).
Формула композита из infer.py:
    final = img * (1 - HFE) + second_out * HFE

То есть модель сама предсказывает «маску засвета» и накладывает свой результат
только на эту область — это даёт намного более естественный результат, чем «всё
изображение через сеть».

Источник: https://github.com/kjzju/specular-removal
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F_nn
from PIL import Image
from torchvision import transforms

# Добавить путь к коду M2-Net
_M2NET_PATH = os.path.join(os.path.dirname(__file__), "m2net")
if _M2NET_PATH not in sys.path:
    sys.path.insert(0, _M2NET_PATH)

import network  # noqa: E402


def _make_opt() -> SimpleNamespace:
    """Минимальный opt-объект с полями, которые читает GateGenerator/HighlightFeatureExtractor."""
    return SimpleNamespace(
        in_channels=6,
        out_channels=3,
        latent_channels=48,
        pad_type="zero",
        activation="lrelu",
        norm="in",
        n_class=3,
    )


class M2NetInpainter:
    """
    M2-Net для удаления specular highlights.

    Модель обучена на 224×224 и 448×448. Используем 448×448 — больше деталей.
    """

    INFER_SIZE = 448

    def __init__(self, weights_path: str, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        opt = _make_opt()
        self.model = network.GateGenerator(opt)

        ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
        # infer.py делает: net.load_state_dict(state_dict['model'])
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        # Снять префикс "module." если есть (после DataParallel)
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval().to(self.device)

        self._to_tensor = transforms.ToTensor()

    @torch.no_grad()
    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """
        image_rgb: HxWx3 uint8 RGB
        mask:      опционально, не используется (M2-Net предсказывает маску сам).
                   Но если передан, мы делаем дополнительный composite по этой маске
                   поверх предсказанной — чтобы не задевать пиксели вне зоны блика
                   (даже если M2-Net захочет).
        Returns:   HxWx3 uint8 RGB.
        """
        orig_h, orig_w = image_rgb.shape[:2]
        s = self.INFER_SIZE

        # PIL → tensor [3, H, W] в [0, 1]
        pil = Image.fromarray(image_rgb)
        img = self._to_tensor(pil).unsqueeze(0).to(self.device)  # [1, 3, H, W]

        # Bicubic resize до 448×448, как в infer.py
        img_in = F_nn.interpolate(
            img, size=[s, s], mode="bicubic", align_corners=True
        ).clamp(0.0, 1.0)

        # Inference: возвращает (coarse_out, second_out, HFE)
        first_out, second_out, HF = self.model(img_in)

        # Composite по предсказанной highlight-map (как в infer.py)
        final = img_in * (1 - HF) + second_out * HF

        # Resize обратно до исходного размера
        final = F_nn.interpolate(
            final, size=[orig_h, orig_w], mode="bicubic", align_corners=True
        ).clamp(0.0, 1.0)

        # tensor → numpy uint8 RGB
        out_np = (final[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        # Опциональный composite по внешней маске от Android (мягкая граница)
        if mask is not None:
            import cv2
            mask_f = (mask > 127).astype(np.float32) * 255.0
            mask_soft = cv2.GaussianBlur(mask_f, (21, 21), 0) / 255.0
            mask_soft = np.clip(mask_soft, 0.0, 1.0)[..., np.newaxis]
            out_np = (
                mask_soft * out_np.astype(np.float32)
                + (1.0 - mask_soft) * image_rgb.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)

        return out_np
