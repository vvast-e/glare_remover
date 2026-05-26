import numpy as np
import cv2
import onnxruntime as ort


class LamaInpainter:
    INPUT_SIZE = 512

    def __init__(self, model_path: str):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._image_input = self.session.get_inputs()[0].name
        self._mask_input = self.session.get_inputs()[1].name

    def inpaint(self, image_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        image_rgb: HxWx3 uint8 RGB
        mask:      HxW   uint8, 255 = область засвета
        Returns:   HxWx3 uint8 RGB с удалённым засветом (вне маски — оригинал)
        """
        orig_h, orig_w = image_rgb.shape[:2]
        s = self.INPUT_SIZE

        img = cv2.resize(image_rgb, (s, s), interpolation=cv2.INTER_LINEAR)
        msk = cv2.resize(mask, (s, s), interpolation=cv2.INTER_NEAREST)

        # Нормализация: uint8 [0..255] → float32 [0..1], HWC → NCHW
        img_f = img.astype(np.float32) / 255.0
        img_t = np.transpose(img_f, (2, 0, 1))[np.newaxis]  # 1x3xHxW

        msk_f = (msk > 127).astype(np.float32)
        msk_t = msk_f[np.newaxis, np.newaxis]                # 1x1xHxW

        outputs = self.session.run(
            None,
            {self._image_input: img_t, self._mask_input: msk_t},
        )

        # Денормализация: float32 [0..1] → uint8, NCHW → HWC
        out = outputs[0][0]                                   # 3xHxW
        out = np.transpose(out, (1, 2, 0))                    # HxWx3
        out = np.clip(out * 255.0, 0, 255).astype(np.uint8)

        # Вернуть к исходному размеру
        if orig_h != s or orig_w != s:
            out = cv2.resize(out, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # Composite: в зоне маски — выход LaMa, вне маски — оригинальный кадр.
        # Это гарантирует, что нетронутые пиксели не "плавают" от прохода через сеть.
        mask3 = np.repeat((mask > 127)[..., np.newaxis], 3, axis=2)
        result = np.where(mask3, out, image_rgb)

        return result
