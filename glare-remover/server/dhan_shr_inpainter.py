"""
Адаптер для модели DHAN-SHR (Dual-Hybrid Attention Network for Specular Highlight Removal).

В отличие от LaMa, DHAN-SHR обучена СПЕЦИАЛЬНО на удалении засветов:
- Вход:  RGB изображение [B, 3, H, W] в диапазоне [0, 1]
- Выход: RGB без бликов  [B, 3, H, W] в диапазоне [0, 1]
- Маска НЕ требуется — сеть сама находит области бликов.

Маска от Android-клиента используется только для финального composite-а
(чтобы не менять пиксели вне зоны блика).

Источник: https://github.com/CXH-Research/DHAN-SHR (ACM MM 2024)
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F_torch
import torchvision.transforms.functional as F
from PIL import Image

# Добавить путь к коду DHAN-SHR
_DHAN_PATH = os.path.join(os.path.dirname(__file__), "dhan_shr")
if _DHAN_PATH not in sys.path:
    sys.path.insert(0, _DHAN_PATH)

from models import Model  # noqa: E402  (импорт из dhan_shr/models)


class DhanShrInpainter:
    """
    Использует DHAN-SHR для удаления specular highlights.
    """

    # Разрешение для инференса. Модель обучена на 256×256, но 320 даёт чуть больше деталей.
    # На CPU 256 → ~1-2 сек, 320 → ~2-3 сек, 480 → ~15-30 сек.
    INFER_SIZE = 320

    def __init__(self, weights_path: str, device: str = "auto"):
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        self.model = Model()
        ckpt = torch.load(weights_path, map_location=self.device, weights_only=False)
        # Веса в репо лежат как state_dict — но иногда обёрнуты в {'state_dict': ...}
        state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        # Снять префикс "module." если есть (после accelerate)
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval().to(self.device)

    @torch.no_grad()
    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """
        image_rgb: HxWx3 uint8 RGB
        mask:      HxW   uint8 (255 = блик). Опционально: используется для composite.
        Returns:   HxWx3 uint8 RGB с убранными бликами (в исходном разрешении).
        """
        import cv2

        orig_h, orig_w = image_rgb.shape[:2]
        s = self.INFER_SIZE

        # Resize до INFER_SIZE для скорости инференса
        img_small = cv2.resize(image_rgb, (s, s), interpolation=cv2.INTER_AREA)

        # PIL → tensor [3, H, W] в [0, 1]
        pil = Image.fromarray(img_small)
        inp = F.to_tensor(pil).unsqueeze(0).to(self.device)  # [1, 3, s, s]

        # Размеры уже кратны 16 (256 / 16 = 16) — паддинг не нужен
        out = self.model(inp).clamp(0, 1)

        # tensor → numpy uint8 RGB
        out_small = (out[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        # Resize обратно до исходного размера
        out_np = cv2.resize(out_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Мягкий composite: размыть маску по Гауссу → плавный переход на границе блика
        if mask is not None:
            # Бинарную маску → float [0..1], размытие, ограничить
            mask_f = (mask > 127).astype(np.float32) * 255.0
            mask_soft = cv2.GaussianBlur(mask_f, (21, 21), 0) / 255.0
            mask_soft = np.clip(mask_soft, 0.0, 1.0)[..., np.newaxis]  # HxWx1

            out_np = (
                mask_soft * out_np.astype(np.float32)
                + (1.0 - mask_soft) * image_rgb.astype(np.float32)
            ).clip(0, 255).astype(np.uint8)

        return out_np
