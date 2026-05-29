package com.example.glareremover.processing

import android.graphics.Bitmap
import android.util.Log
import com.example.glareremover.processing.nativebridge.GlareNative
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.photo.Photo

/**
 * Полная локальная (on-device) пост-обработка засветов.
 *
 * Зеркалит pipeline сервера (D:\tm_dz\glare-remover\server\main.py:46-103):
 *   1. Расширить маску (dilate 9×9 ×2)
 *   2. Клиппированное ядро (R,G,B ≥ 245)             — native [[GlareNative.buildClippedCore]]
 *   3. Telea-inpaint только на клиппированном ядре  — [[Photo.inpaint]]
 *   4. Физическое DRM-восстановление diffuse-цвета  — native [[GlareNative.physicalDiffuseRecovery]]
 *   5. Per-component LAB-shift к окружающей коже    — [[perComponentLabShift]]
 *      (заменяет Photo.seamlessClone из-за известных проблем биндингов в Android AAR)
 *   6. Unsharp mask (sigma=1, amount=0.3)             — [[Imgproc.GaussianBlur]] + [[Core.addWeighted]]
 *   7. Сборка [[GlarePatch]] (bbox + feathered alpha)
 */
class LocalProcessor {

    /**
     * Полный pipeline. Возвращает [[GlarePatch]] (с offset внутри ROI) или null,
     * если маска оказалась пустой.
     *
     * Тяжёлая работа — на [[Dispatchers.Default]], как раньше сетевой клиент.
     */
    suspend fun process(roiBitmap: Bitmap, maskBitmap: Bitmap): GlarePatch? =
        withContext(Dispatchers.Default) {
            val t0 = System.currentTimeMillis()

            // --- Bitmap → Mat ---
            val roiRgba = Mat()
            Utils.bitmapToMat(roiBitmap, roiRgba)
            val rgb = Mat()
            Imgproc.cvtColor(roiRgba, rgb, Imgproc.COLOR_RGBA2RGB)
            roiRgba.release()

            val maskRgba = Mat()
            Utils.bitmapToMat(maskBitmap, maskRgba)
            val maskGray = Mat()
            Imgproc.cvtColor(maskRgba, maskGray, Imgproc.COLOR_RGBA2GRAY)
            maskRgba.release()

            // Маска ROI и маска засвета могут иметь разный размер — выровнять под RGB.
            val mask = if (maskGray.size() != rgb.size()) {
                val resized = Mat()
                Imgproc.resize(maskGray, resized, rgb.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
                maskGray.release()
                resized
            } else maskGray

            try {
                // --- Расширить маску — захватываем "гало" вокруг блика ---
                val kern9 = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(9.0, 9.0))
                val dilated = Mat()
                Imgproc.dilate(mask, dilated, kern9, Point(-1.0, -1.0), 2)
                kern9.release()

                if (Core.countNonZero(dilated) == 0) {
                    dilated.release()
                    return@withContext null
                }

                // --- Клиппированное ядро (native) ---
                val clippedCore = Mat()
                GlareNative.buildClippedCore(rgb, dilated, 245, clippedCore)

                // --- Telea ТОЛЬКО на клиппированном ядре ---
                val filled = if (Core.countNonZero(clippedCore) > 0) {
                    val tmp = Mat()
                    Photo.inpaint(rgb, clippedCore, tmp, 5.0, Photo.INPAINT_TELEA)
                    tmp
                } else {
                    rgb.clone()
                }

                // --- DRM-восстановление diffuse (native) ---
                val drm = Mat()
                GlareNative.physicalDiffuseRecovery(
                    filledRgb = filled,
                    originalRgb = rgb,
                    mask = dilated,
                    clippedMask = clippedCore,
                    out = drm,
                )
                filled.release()
                clippedCore.release()

                // --- Per-component brightness/chroma normalization ---
                // Заменяет Photo.seamlessClone, который в OpenCV Android AAR
                // ведёт себя нестабильно (часто молча падает или даёт white-out).
                // По эффекту покрывает 90% задачи Пуассона: выравнивает абсолютный
                // уровень яркости и хроматики каждой компоненты к окружающей
                // skin-кайме, убирая «темнее/светлее окружения» и «маркеры».
                val normalized = perComponentLabShift(drm, rgb, dilated)
                drm.release()

                // --- Unsharp mask ---
                val final = unsharpMask(normalized, sigma = 1.0, amount = 0.3)
                normalized.release()

                // --- Собрать патч: bbox + feathered alpha ---
                val patch = buildPatch(final, dilated)
                final.release()
                dilated.release()

                val dt = System.currentTimeMillis() - t0
                Log.i(TAG, "process took ${dt}ms (roi=${rgb.cols()}x${rgb.rows()})")

                patch
            } finally {
                rgb.release()
                mask.release()
            }
        }

    /**
     * Покомпонентный LAB-сдвиг: для каждой связной компоненты маски считает
     * средний LAB в кольце окружающей чистой кожи (по original_rgb) и в самой
     * компоненте (по corrected_rgb), затем сдвигает ВСЮ компоненту на разницу.
     *
     * Это лечит ровно те же два симптома, ради которых на сервере поставили Пуассон:
     *   1. «Пятно темнее/светлее окружения» — L абсолютно подгоняется к ring-skin.
     *   2. «Видна резкая граница» — feathered alpha на выходе buildPatch размывает шов.
     *
     * Преимущество перед Photo.seamlessClone — пуристский OpenCV-Java код без
     * сюрпризов от photo-модуля в AAR. Недостаток — не сохраняет градиенты, но для
     * маленьких бликов это незаметно.
     */
    private fun perComponentLabShift(corrected: Mat, original: Mat, mask: Mat): Mat {
        val binMask = Mat()
        Imgproc.threshold(mask, binMask, 127.0, 255.0, Imgproc.THRESH_BINARY)

        val labels = Mat()
        val numLabels = Imgproc.connectedComponents(binMask, labels, 8, CvType.CV_32S)

        if (numLabels <= 1) {
            binMask.release(); labels.release()
            return corrected.clone()
        }

        val correctedLab = Mat()
        Imgproc.cvtColor(corrected, correctedLab, Imgproc.COLOR_RGB2Lab)
        val correctedLabF = Mat()
        correctedLab.convertTo(correctedLabF, CvType.CV_32FC3)
        correctedLab.release()

        val originalLab = Mat()
        Imgproc.cvtColor(original, originalLab, Imgproc.COLOR_RGB2Lab)

        // non-mask: пиксели вне ЛЮБОГО блика — там можно мерить чистую кожу
        val nonMask = Mat()
        Imgproc.threshold(mask, nonMask, 127.0, 255.0, Imgproc.THRESH_BINARY_INV)

        val out = correctedLabF.clone()
        var success = 0
        var skipped = 0

        for (label in 1 until numLabels) {
            val comp = Mat()
            Core.compare(labels, Scalar(label.toDouble()), comp, Core.CMP_EQ)
            val area = Core.countNonZero(comp)
            if (area < 20) { comp.release(); skipped++; continue }

            // Кольцо вокруг компоненты (для замера skin-target)
            val ring = buildRing(comp, nonMask, radiusPx = 25)
            if (Core.countNonZero(ring) < 30) {
                // Расширяем кольцо
                ring.release()
                val ring2 = buildRing(comp, nonMask, radiusPx = 45)
                if (Core.countNonZero(ring2) < 30) {
                    comp.release(); ring2.release(); skipped++; continue
                }
                applyShift(out, correctedLabF, comp, ring2, originalLab)
                ring2.release()
            } else {
                applyShift(out, correctedLabF, comp, ring, originalLab)
                ring.release()
            }
            comp.release()
            success++
        }

        Log.i(TAG, "perComponentLabShift: ${numLabels - 1} components, $success shifted, $skipped skipped")

        // LAB float → uint8 → RGB
        val out8u = Mat()
        out.convertTo(out8u, CvType.CV_8UC3)
        val outRgb = Mat()
        Imgproc.cvtColor(out8u, outRgb, Imgproc.COLOR_Lab2RGB)

        binMask.release(); labels.release(); originalLab.release()
        nonMask.release(); correctedLabF.release(); out.release(); out8u.release()
        return outRgb
    }

    /** Кольцо вокруг компоненты, ограниченное non-mask пикселями. */
    private fun buildRing(comp: Mat, nonMask: Mat, radiusPx: Int): Mat {
        val kern = Imgproc.getStructuringElement(
            Imgproc.MORPH_ELLIPSE,
            Size((radiusPx * 2 + 1).toDouble(), (radiusPx * 2 + 1).toDouble()),
        )
        val dilated = Mat()
        Imgproc.dilate(comp, dilated, kern)
        val ring = Mat()
        Core.subtract(dilated, comp, ring)
        Core.bitwise_and(ring, nonMask, ring)
        kern.release(); dilated.release()
        return ring
    }

    /**
     * Считает средний LAB в `ringMask` (по `originalLab`) и в `compMask` (по `correctedF`),
     * затем добавляет (ring_mean - comp_mean) ко всем пикселям компоненты в `out`.
     */
    private fun applyShift(out: Mat, correctedF: Mat, compMask: Mat, ringMask: Mat, originalLab: Mat) {
        val ringMean = Core.mean(originalLab, ringMask)   // средний LAB чистой кожи
        val compMean = Core.mean(correctedF, compMask)    // средний LAB внутри блика (после DRM)

        val shift = Scalar(
            ringMean.`val`[0] - compMean.`val`[0],
            ringMean.`val`[1] - compMean.`val`[1],
            ringMean.`val`[2] - compMean.`val`[2],
            0.0,
        )

        // Создаём Mat-добавку и аккуратно копируем со маской
        val shiftMat = Mat(correctedF.size(), correctedF.type(), shift)
        val shifted = Mat()
        Core.add(correctedF, shiftMat, shifted)
        // out[compMask] = shifted[compMask]
        shifted.copyTo(out, compMask)
        shiftMat.release(); shifted.release()
    }

    private fun unsharpMask(src: Mat, sigma: Double, amount: Double): Mat {
        val blur = Mat()
        Imgproc.GaussianBlur(src, blur, Size(0.0, 0.0), sigma)
        val out = Mat()
        Core.addWeighted(src, 1.0 + amount, blur, -amount, 0.0, out)
        blur.release()
        return out
    }

    /**
     * Bbox по dilated маске + feathered alpha (Gaussian blur 15×15) →
     * RGBA-PNG патч с прозрачными краями. Зеркалит main.py:105-162.
     */
    private fun buildPatch(resultRgb: Mat, dilated: Mat): GlarePatch? {
        val nz = MatOfPoint()
        Core.findNonZero(dilated, nz)
        if (nz.empty()) {
            nz.release()
            return null
        }
        val bbox = Imgproc.boundingRect(nz)
        nz.release()

        val pad = 8
        val x0 = (bbox.x - pad).coerceAtLeast(0)
        val y0 = (bbox.y - pad).coerceAtLeast(0)
        val x1 = (bbox.x + bbox.width + pad).coerceAtMost(resultRgb.cols())
        val y1 = (bbox.y + bbox.height + pad).coerceAtMost(resultRgb.rows())
        val roi = Rect(x0, y0, x1 - x0, y1 - y0)

        val patchRgb = Mat(resultRgb, roi)
        val patchMask = Mat(dilated, roi)

        // Feather: Гауссово размытие маски
        val alpha = Mat()
        Imgproc.GaussianBlur(patchMask, alpha, Size(15.0, 15.0), 0.0)

        // RGB + alpha → 4-канальный Mat
        val rgbChannels = mutableListOf<Mat>()
        Core.split(patchRgb, rgbChannels)
        val rgba = Mat()
        Core.merge(listOf(rgbChannels[0], rgbChannels[1], rgbChannels[2], alpha), rgba)
        rgbChannels.forEach { it.release() }
        alpha.release()

        // Mat → Bitmap (ARGB_8888)
        val outBitmap = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        // Utils.matToBitmap ожидает RGBA, у нас канал-порядок [R,G,B,A] (после split RGB Mat → R,G,B)
        Utils.matToBitmap(rgba, outBitmap)
        rgba.release()

        return GlarePatch(outBitmap, x0, y0)
    }

    companion object {
        private const val TAG = "LocalProcessor"
    }
}
