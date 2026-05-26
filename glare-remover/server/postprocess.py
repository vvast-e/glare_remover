"""
Быстрая пост-обработка после inpaint-модели.

Главные приёмы:

1. **OpenCV Telea inpaint** — заполняет каждое мелкое пятно маски, копируя
   текстуру кожи из непосредственно прилегающих пикселей. В отличие от
   нейросетевого inpaint, не "придумывает" цвет — гарантированно даёт
   тон близких пикселей. Работает за ~5-15 мс.

2. **Per-component color matching** — для КАЖДОЙ связной компоненты маски
   считается СВОЙ локальный сдвиг цвета в LAB. Это лечит ситуацию, когда
   разные пятна окружены разным цветом (одно — оранжевой кожей, другое —
   тенью). Раньше делали один общий сдвиг → среднее давало серый.

3. **Unsharp mask** — лёгкое восстановление резкости.
"""

from __future__ import annotations

import cv2
import numpy as np


def opencv_inpaint_fallback(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    radius: int = 5,
) -> np.ndarray:
    """
    Заполняет зону маски через OpenCV INPAINT_TELEA — быстрый non-deep
    алгоритм, который геометрически продолжает текстуру окружающих пикселей.

    Очень хорошо работает на МАЛЕНЬКИХ пятнах (классические specular блики).
    Для больших дыр менее впечатляюще, но никогда не даёт "серого пятна".

    Скорость: ~5-15 мс на ROI 480x500.
    """
    if mask.sum() == 0:
        return image_rgb
    img_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    out_bgr = cv2.inpaint(img_bgr, mask, radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


# Диапазон skin-like LAB: вырезает губы, волосы, тени, брови, ресницы.
# Сужено: L > 100 убирает брови/тени, b > 135 требует "тёплых" пикселей (кожа).
_SKIN_L_MIN, _SKIN_L_MAX = 100, 240
_SKIN_A_MIN, _SKIN_A_MAX = 128, 160
_SKIN_B_MIN, _SKIN_B_MAX = 135, 180


def _skin_mask_from_lab(lab: np.ndarray) -> np.ndarray:
    """Bool-mask пикселей в диапазоне «кожи» в LAB-пространстве."""
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    return (
        (L >= _SKIN_L_MIN) & (L <= _SKIN_L_MAX) &
        (a >= _SKIN_A_MIN) & (a <= _SKIN_A_MAX) &
        (b >= _SKIN_B_MIN) & (b <= _SKIN_B_MAX)
    )


def _find_skin_target(
    orig_lab: np.ndarray,
    comp_mask: np.ndarray,
    mask_full: np.ndarray,
    skin_lab_mask: np.ndarray,
    ring_px: int = 30,
) -> np.ndarray | None:
    """
    Находит медиану LAB skin-пикселей в кольце вокруг компоненты.
    Сначала пробует кольцо 30 px, при недостатке — 50 px, потом глобально.
    """
    non_mask = (mask_full <= 127).astype(np.uint8)

    for radius in (ring_px, ring_px + 20):
        kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
        dilated = cv2.dilate(comp_mask, kern)
        ring = (dilated - comp_mask) & non_mask
        valid = (ring > 0) & skin_lab_mask
        if valid.sum() >= 30:
            return np.median(orig_lab[valid], axis=0)

    # Глобальный fallback — берём skin-пиксели по всему изображению, исключая маску
    valid_global = (non_mask > 0) & skin_lab_mask
    if valid_global.sum() >= 30:
        return np.median(orig_lab[valid_global], axis=0)
    return None


def per_component_color_match(
    result_rgb: np.ndarray,
    original_rgb: np.ndarray,
    mask: np.ndarray,
    ring_px: int = 30,
) -> np.ndarray:
    """
    Для каждой связной компоненты маски — аддитивный LAB-сдвиг от текущего Telea-цвета
    к медиане skin-пикселей в кольце 30 px (с фильтром skin-like LAB + фолбэки на
    50 px и глобально). Сдвиг применяется на ВСЮ компоненту равномерно — текстура
    Telea сохраняется, меняется только средний тон.

    Скорость: ~20-50 мс на ROI 480x500.
    """
    if mask.sum() == 0:
        return result_rgb

    num_labels, labels = cv2.connectedComponents((mask > 127).astype(np.uint8))
    if num_labels <= 1:
        return result_rgb

    res_lab = cv2.cvtColor(result_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    orig_lab = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab_mask = _skin_mask_from_lab(orig_lab)

    out_lab = res_lab.copy()

    for label in range(1, num_labels):
        comp_mask = (labels == label).astype(np.uint8)
        area = int(comp_mask.sum())
        if area < 5:
            continue

        target_lab = _find_skin_target(orig_lab, comp_mask, mask, skin_lab_mask, ring_px)
        if target_lab is None:
            continue

        comp_bool = comp_mask > 0
        res_median = np.median(res_lab[comp_bool], axis=0)
        shift = target_lab - res_median

        # Применить сдвиг полностью на всю компоненту (без диффузии Gaussian-ом,
        # которая раньше «разбавляла» коррекцию).
        out_lab[comp_bool] += shift[np.newaxis, :]

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def build_clipped_core(image_rgb: np.ndarray, mask: np.ndarray, sat_thr: int = 245) -> np.ndarray:
    """
    Возвращает бинарную маску «клиппированного ядра» — пикселей внутри блика,
    где ВСЕ три канала ≥ sat_thr (сигнал реально потерян, физически восстановить
    нечего → нужен inpaint).

    Эти зоны → отправляем в Telea (заполнение цветом соседей).
    Остальная часть блика (полу-засвеченные пиксели) → физическое DRM-восстановление,
    которое СОХРАНЯЕТ текстуру через дельту L.
    """
    if mask.sum() == 0:
        return np.zeros_like(mask)
    clipped = (image_rgb.min(axis=2) >= sat_thr).astype(np.uint8) * 255
    clipped = cv2.bitwise_and(clipped, mask)
    # Закрыть мелкие дырки в ядре → одна сплошная область для Telea
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clipped = cv2.morphologyEx(clipped, cv2.MORPH_CLOSE, kern)
    return clipped


def physical_diffuse_recovery(
    filled_rgb: np.ndarray,
    original_rgb: np.ndarray,
    mask: np.ndarray,
    clipped_mask: np.ndarray,
    ring_px: int = 25,
    texture_keep_partial: float = 0.35,
    texture_keep_clipped: float = 0.5,
) -> np.ndarray:
    """
    Физическое восстановление diffuse-компоненты на основе Dichromatic Reflection Model.

    Идея: внутри блика пиксель = diffuse + specular. Зная chromaticity diffuse-компоненты
    из соседних чистых skin-пикселей, можно ПЕРЕПРОЕЦИРОВАТЬ пиксель блика обратно
    на «истинный» diffuse-цвет, а не «дорисовывать» как inpaint.

    Это ключевое отличие от Telea/LaMa: мы не выдумываем цвет — мы пересчитываем
    тот же пиксель в правильное место цветового пространства.

    Алгоритм для каждой компоненты маски:
      1. Кольцо чистых skin-пикселей вокруг → target_L, target_a, target_b (медиана).
      2. Для НЕ-клиппированных пикселей (orig сохранён):
           new_L = target_L + (orig_L - median(orig_L)) * texture_keep_partial
           new_a = target_a
           new_b = target_b
         L якорится к skin-уровню, малая доля локальной вариации L даёт текстуру кожи.
      3. Для клиппированных пикселей (orig потерян, есть Telea-fill):
           new_L = target_L + (filled_L - median(filled_L)) * texture_keep_clipped
           new_a = target_a, new_b = target_b
         Использует L-вариацию из Telea (которая взяла её из соседей).

    Почему это устраняет «родинки»:
      - Старый подход: Telea заполняет + потом LAB-сдвиг. Внутри пятна остаётся
        Telea-текстура → часто темнее/серее соседей → виден контраст.
      - Новый: L абсолютно фиксируется на target, chroma — целиком target.
        Контраст с окружением минимален, текстура из малой доли L-вариации.
    """
    if mask.sum() == 0:
        return filled_rgb

    num_labels, labels = cv2.connectedComponents((mask > 127).astype(np.uint8))
    if num_labels <= 1:
        return filled_rgb

    orig_lab = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    filled_lab = cv2.cvtColor(filled_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_lab_mask = _skin_mask_from_lab(orig_lab)
    clipped_bool_full = clipped_mask > 127

    out_lab = filled_lab.copy()

    for label in range(1, num_labels):
        comp_mask_u8 = (labels == label).astype(np.uint8)
        if int(comp_mask_u8.sum()) < 5:
            continue

        target = _find_skin_target(orig_lab, comp_mask_u8, mask, skin_lab_mask, ring_px)
        if target is None:
            continue
        tL, ta, tb = float(target[0]), float(target[1]), float(target[2])

        comp_bool = comp_mask_u8 > 0
        clipped_in = comp_bool & clipped_bool_full
        partial_in = comp_bool & ~clipped_in

        # === Полу-засветка: orig L ещё несёт текстуру кожи (просто пересвечена) ===
        if partial_in.any():
            L_vals = orig_lab[partial_in, 0]
            L_med = float(np.median(L_vals))
            new_L = tL + (L_vals - L_med) * texture_keep_partial
            out_lab[partial_in, 0] = new_L
            out_lab[partial_in, 1] = ta
            out_lab[partial_in, 2] = tb

        # === Клиппированное ядро: оригинал = 255, текстуру берём из Telea-заполнения ===
        if clipped_in.any():
            L_vals = filled_lab[clipped_in, 0]
            L_med = float(np.median(L_vals))
            new_L = tL + (L_vals - L_med) * texture_keep_clipped
            out_lab[clipped_in, 0] = new_L
            out_lab[clipped_in, 1] = ta
            out_lab[clipped_in, 2] = tb

    out_lab = np.clip(out_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out_lab, cv2.COLOR_LAB2RGB)


def poisson_seamless_blend(
    corrected_rgb: np.ndarray,
    original_rgb: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Poisson seamless cloning (Pérez et al., SIGGRAPH 2003): переносит ГРАДИЕНТЫ
    из corrected_rgb внутрь маски, но АБСОЛЮТНЫЙ уровень яркости/цвета
    подгоняется так, чтобы на границе маски совпадал с original_rgb.

    Что это лечит:
      - «Пятно темнее окружающей кожи»: даже если ring-median дал заниженный
        target L, Пуассон автоматически перераспределит уровень так, чтобы
        граница совпала со светлой кожей рядом.
      - «Видна граница патча»: по построению gradient discontinuity на границе = 0.

    Что сохраняется:
      - Текстура и хроматика DRM-результата (через градиенты).
      - Естественная градация яркости вокруг блика.

    Работает покомпонентно: каждая связная область вызывается отдельно (у
    cv2.seamlessClone один center на вызов).
    """
    if mask.sum() == 0:
        return corrected_rgb

    bin_mask = (mask > 127).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(bin_mask)
    if num_labels <= 1:
        return corrected_rgb

    src_bgr = cv2.cvtColor(corrected_rgb, cv2.COLOR_RGB2BGR)
    dst_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    h, w = dst_bgr.shape[:2]

    out_bgr = dst_bgr.copy()

    for label in range(1, num_labels):
        comp = (labels == label).astype(np.uint8)
        if int(comp.sum()) < 20:
            continue

        ys, xs = np.where(comp > 0)
        x0, y0 = int(xs.min()), int(ys.min())
        x1, y1 = int(xs.max()), int(ys.max())

        # seamlessClone требует, чтобы маска НЕ касалась края изображения.
        # Если касается — отступаем от края (или копируем как есть).
        if x0 <= 1 or y0 <= 1 or x1 >= w - 2 or y1 >= h - 2:
            # fallback: просто наложить через alpha-feather
            soft = cv2.GaussianBlur(comp.astype(np.float32) * 255.0, (15, 15), 0)
            soft = np.clip(soft / 255.0, 0, 1)[..., None]
            out_bgr = (soft * src_bgr.astype(np.float32) +
                       (1 - soft) * out_bgr.astype(np.float32)).clip(0, 255).astype(np.uint8)
            continue

        cx = (x0 + x1) // 2
        cy = (y0 + y1) // 2

        comp_mask_255 = comp * 255
        try:
            out_bgr = cv2.seamlessClone(
                src_bgr, out_bgr, comp_mask_255, (cx, cy), cv2.NORMAL_CLONE
            )
        except cv2.error:
            # На вырожденных случаях (маска слишком тонкая/мелкая) — fallback
            soft = cv2.GaussianBlur(comp.astype(np.float32) * 255.0, (15, 15), 0)
            soft = np.clip(soft / 255.0, 0, 1)[..., None]
            out_bgr = (soft * src_bgr.astype(np.float32) +
                       (1 - soft) * out_bgr.astype(np.float32)).clip(0, 255).astype(np.uint8)

    return cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)


def unsharp_mask(
    image_rgb: np.ndarray,
    sigma: float = 1.0,
    amount: float = 0.4,
) -> np.ndarray:
    """Лёгкая резкость для восстановления деталей после resize."""
    blurred = cv2.GaussianBlur(image_rgb, (0, 0), sigma)
    sharpened = cv2.addWeighted(image_rgb, 1 + amount, blurred, -amount, 0)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def blend_with_telea(
    model_result_rgb: np.ndarray,
    original_rgb: np.ndarray,
    mask: np.ndarray,
    telea_weight: float = 0.7,
) -> np.ndarray:
    """
    Смешать выход нейросетевой модели с результатом OpenCV Telea inpaint.

    Telea даёт надёжно реалистичный тон кожи, модель даёт детали и структуру.
    Смесь обоих обычно лучше, чем каждый в отдельности.

    telea_weight: доля Telea (0.7 = 70% Telea + 30% model).
    """
    if mask.sum() == 0:
        return model_result_rgb
    telea = opencv_inpaint_fallback(original_rgb, mask)

    soft_mask = cv2.GaussianBlur(mask.astype(np.float32), (15, 15), 0) / 255.0
    soft_mask = np.clip(soft_mask, 0.0, 1.0)[..., np.newaxis]

    # Внутри маски: смесь telea и модели
    blended = (
        telea_weight * telea.astype(np.float32)
        + (1.0 - telea_weight) * model_result_rgb.astype(np.float32)
    )
    # Снаружи маски: оригинал
    out = soft_mask * blended + (1.0 - soft_mask) * original_rgb.astype(np.float32)
    return out.clip(0, 255).astype(np.uint8)


def postprocess(
    result_rgb: np.ndarray,
    original_rgb: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """
    Пайплайн пост-обработки:
      1. Смешать M2-Net с OpenCV Telea (70/30 Telea/M2-Net) → реалистичный тон
      2. Per-component color match → каждое пятно подгоняется к локальной коже
      3. Лёгкий unsharp mask
    """
    out = blend_with_telea(result_rgb, original_rgb, mask, telea_weight=0.7)
    out = per_component_color_match(out, original_rgb, mask)
    out = unsharp_mask(out, sigma=1.0, amount=0.4)
    return out
