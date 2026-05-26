import os
import time
import logging

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import Response

from postprocess import (
    opencv_inpaint_fallback,
    build_clipped_core,
    physical_diffuse_recovery,
    poisson_seamless_blend,
    unsharp_mask,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEBUG_DIR = os.path.join(os.path.dirname(__file__), "debug")
os.makedirs(DEBUG_DIR, exist_ok=True)

DEBUG_KEEP_LAST_N = 60

app = FastAPI(title="Glare Remover Server (DRM + Poisson seamless)")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": "Clipped-core Telea + DRM diffuse recovery + Poisson seamless cloning",
    }


def _cleanup_debug_dir():
    try:
        files = sorted(os.listdir(DEBUG_DIR))
        if len(files) > DEBUG_KEEP_LAST_N * 3:
            for f in files[: -DEBUG_KEEP_LAST_N * 3]:
                os.remove(os.path.join(DEBUG_DIR, f))
    except Exception:
        pass


@app.post("/process")
async def process(
    frame: UploadFile = File(..., description="JPEG кадр (ROI лица)"),
    mask: UploadFile = File(..., description="PNG маска засвета (255=засвет). Используется для composite."),
):
    frame_bytes = await frame.read()
    mask_bytes = await mask.read()

    frame_arr = np.frombuffer(frame_bytes, np.uint8)
    img_bgr = cv2.imdecode(frame_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Cannot decode frame image")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mask_arr = np.frombuffer(mask_bytes, np.uint8)
    msk = cv2.imdecode(mask_arr, cv2.IMREAD_GRAYSCALE)
    if msk is None:
        raise HTTPException(status_code=400, detail="Cannot decode mask image")
    if msk.shape[:2] != img_rgb.shape[:2]:
        msk = cv2.resize(msk, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)

    ts = int(time.time() * 1000)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{ts}_1_input.jpg"), img_bgr)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{ts}_2_mask.png"), msk)

    # Расширяем маску, чтобы захватить «гало» вокруг блика (мягкий полу-засвет,
    # который детектор недотянул) — иначе кольцо для chroma-target загрязнено.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    msk_dilated = cv2.dilate(msk, kernel, iterations=2)

    t0 = time.time()
    # === НОВЫЙ PIPELINE ===
    # Шаг 1: выделить КЛИППИРОВАННОЕ ЯДРО (R,G,B >= 245) — там сигнал потерян,
    # нужен Telea-fill. Обычно это <20% площади блика, остальное — полу-засветка.
    clipped_core = build_clipped_core(img_rgb, msk_dilated, sat_thr=245)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{ts}_2b_clipped_core.png"), clipped_core)

    # Шаг 2: Telea ТОЛЬКО на клиппированном ядре (мелкие дыры — Telea на них
    # работает отлично). Полу-засветка остаётся с оригинальным L (он несёт текстуру).
    if int(clipped_core.sum()) > 0:
        filled_rgb = opencv_inpaint_fallback(img_rgb, clipped_core, radius=5)
    else:
        filled_rgb = img_rgb

    # Шаг 3: физическое DRM-восстановление diffuse-компоненты.
    # L абсолютно якорится к skin-target (median chroma+L из кольца чистой кожи),
    # текстура сохраняется через малую долю локальной L-вариации.
    # Это устраняет «родинки» в корне: контраст пятна с окружением → ~0.
    drm_rgb = physical_diffuse_recovery(filled_rgb, img_rgb, msk_dilated, clipped_core)

    # Шаг 4: Poisson seamless cloning (SIGGRAPH 2003).
    # DRM-результат несёт правильную ТЕКСТУРУ и ХРОМАТИКУ, но абсолютный уровень
    # яркости (L-target из ring-median) может расходиться с локальной кожей у
    # самой границы → пятно выглядит темнее окружения + виден шов.
    # Пуассон переносит ГРАДИЕНТЫ DRM внутрь маски, но уровень на границе
    # принудительно совпадает с оригиналом → исчезает и «темнота», и шов.
    result_rgb = poisson_seamless_blend(drm_rgb, img_rgb, msk_dilated)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{ts}_2c_drm.jpg"),
                cv2.cvtColor(drm_rgb, cv2.COLOR_RGB2BGR))
    inference_ms = (time.time() - t0) * 1000

    # Лёгкая резкость
    t1 = time.time()
    result_rgb = unsharp_mask(result_rgb, sigma=1.0, amount=0.3)
    postproc_ms = (time.time() - t1) * 1000

    result_bgr = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(os.path.join(DEBUG_DIR, f"{ts}_3_output.jpg"), result_bgr)

    # === Сборка лаконичного "патча" вместо JPEG всего ROI ===
    # Возвращаем PNG с alpha-каналом, обрезанный по bounding box маски с feathered краями.
    # Это: (a) бесшовно ложится на видео на клиенте (нет прямоугольника),
    #      (b) в 5-20x меньше трафика — передаём только реально изменённые пиксели.
    ys, xs = np.where(msk_dilated > 127)
    if len(ys) == 0:
        # Маска пустая — возвращаем 1x1 прозрачный PNG, клиент проигнорирует
        empty = np.zeros((1, 1, 4), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", empty)
        return Response(
            content=encoded.tobytes(),
            media_type="image/png",
            headers={"X-Patch-X": "0", "X-Patch-Y": "0", "X-Patch-Empty": "1"},
        )

    pad = 8  # запас под feathered края
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(img_rgb.shape[1], int(xs.max()) + 1 + pad)
    y1 = min(img_rgb.shape[0], int(ys.max()) + 1 + pad)

    patch_rgb = result_rgb[y0:y1, x0:x1].copy()
    patch_mask = msk_dilated[y0:y1, x0:x1]

    # Feathered alpha: Гауссовское размытие маски → плавные края, без видимого шва
    alpha = cv2.GaussianBlur(patch_mask.astype(np.float32), (15, 15), 0)
    alpha = np.clip(alpha, 0, 255).astype(np.uint8)

    # RGBA → BGRA для PNG
    patch_bgr = cv2.cvtColor(patch_rgb, cv2.COLOR_RGB2BGR)
    patch_bgra = cv2.merge([patch_bgr[:, :, 0], patch_bgr[:, :, 1], patch_bgr[:, :, 2], alpha])

    ok, encoded = cv2.imencode(".png", patch_bgra, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not ok:
        raise HTTPException(status_code=500, detail="Failed to encode patch")

    mask_ratio = float((msk > 127).mean())
    patch_bytes = len(encoded.tobytes())
    logger.info(
        "Frame %d: ROI=%dx%d, mask=%.2f%%, patch=%dx%d at (%d,%d), %d bytes, "
        "inference=%.0fms, postproc=%.0fms",
        ts, img_rgb.shape[1], img_rgb.shape[0],
        100.0 * mask_ratio, x1 - x0, y1 - y0, x0, y0, patch_bytes,
        inference_ms, postproc_ms,
    )

    _cleanup_debug_dir()

    return Response(
        content=encoded.tobytes(),
        media_type="image/png",
        headers={
            "X-Patch-X": str(x0),
            "X-Patch-Y": str(y0),
            "X-Patch-W": str(x1 - x0),
            "X-Patch-H": str(y1 - y0),
        },
    )
