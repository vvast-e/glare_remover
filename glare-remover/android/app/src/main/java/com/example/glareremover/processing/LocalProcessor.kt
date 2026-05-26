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
 *   3. Telea-inpaint только на клиппированном ядре  — [[Imgproc.inpaint]]
 *   4. Физическое DRM-восстановление diffuse-цвета  — native [[GlareNative.physicalDiffuseRecovery]]
 *   5. Poisson seamless blending по компонентам      — [[Photo.seamlessClone]]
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
                    Imgproc.inpaint(rgb, clippedCore, tmp, 5.0, Imgproc.INPAINT_TELEA)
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

                // --- Poisson seamless blending ---
                val seamless = poissonSeamlessBlend(drm, rgb, dilated)
                drm.release()

                // --- Unsharp mask ---
                val final = unsharpMask(seamless, sigma = 1.0, amount = 0.3)
                seamless.release()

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
     * Poisson seamless cloning (Pérez et al., SIGGRAPH 2003).
     * Зеркалит postprocess.py:247-318.
     */
    private fun poissonSeamlessBlend(corrected: Mat, original: Mat, mask: Mat): Mat {
        val binMask = Mat()
        Imgproc.threshold(mask, binMask, 127.0, 1.0, Imgproc.THRESH_BINARY)
        val binMask8u = Mat()
        binMask.convertTo(binMask8u, CvType.CV_8U)
        binMask.release()

        val labels = Mat()
        val numLabels = Imgproc.connectedComponents(binMask8u, labels, 8, CvType.CV_32S)
        binMask8u.release()

        if (numLabels <= 1) {
            labels.release()
            return corrected.clone()
        }

        // seamlessClone требует BGR
        val srcBgr = Mat()
        Imgproc.cvtColor(corrected, srcBgr, Imgproc.COLOR_RGB2BGR)
        val dstBgr = Mat()
        Imgproc.cvtColor(original, dstBgr, Imgproc.COLOR_RGB2BGR)

        val h = dstBgr.rows()
        val w = dstBgr.cols()
        var outBgr = dstBgr // переиспользуем; на каждой итерации создаём новый Mat

        for (label in 1 until numLabels) {
            val comp = Mat()
            Core.compare(labels, Scalar(label.toDouble()), comp, Core.CMP_EQ)
            val area = Core.countNonZero(comp)
            if (area < 20) { comp.release(); continue }

            val nonZero = MatOfPoint()
            Core.findNonZero(comp, nonZero)
            val bbox: Rect = Imgproc.boundingRect(nonZero)
            nonZero.release()

            val touchesEdge = bbox.x <= 1 || bbox.y <= 1 ||
                              bbox.x + bbox.width >= w - 1 ||
                              bbox.y + bbox.height >= h - 1

            if (touchesEdge) {
                // Fallback: feather через addWeighted с blurred-маской
                val newOut = featherBlendComponent(srcBgr, outBgr, comp)
                if (outBgr !== dstBgr) outBgr.release()
                outBgr = newOut
                comp.release()
                continue
            }

            val cx = bbox.x + bbox.width / 2
            val cy = bbox.y + bbox.height / 2

            val blended = Mat()
            try {
                Photo.seamlessClone(
                    srcBgr, outBgr, comp, Point(cx.toDouble(), cy.toDouble()),
                    blended, Photo.NORMAL_CLONE,
                )
                if (outBgr !== dstBgr) outBgr.release()
                outBgr = blended
            } catch (e: Exception) {
                blended.release()
                val newOut = featherBlendComponent(srcBgr, outBgr, comp)
                if (outBgr !== dstBgr) outBgr.release()
                outBgr = newOut
            }

            comp.release()
        }

        labels.release()
        srcBgr.release()

        val outRgb = Mat()
        Imgproc.cvtColor(outBgr, outRgb, Imgproc.COLOR_BGR2RGB)
        if (outBgr !== dstBgr) outBgr.release()
        dstBgr.release()
        return outRgb
    }

    private fun featherBlendComponent(src: Mat, dst: Mat, compMask: Mat): Mat {
        // Гауссова размытая маска → soft alpha
        val soft = Mat()
        compMask.convertTo(soft, CvType.CV_32F, 1.0 / 255.0)
        Imgproc.GaussianBlur(soft, soft, Size(15.0, 15.0), 0.0)

        val srcF = Mat()
        src.convertTo(srcF, CvType.CV_32FC3)
        val dstF = Mat()
        dst.convertTo(dstF, CvType.CV_32FC3)

        // out = soft * src + (1-soft) * dst, soft — single-channel float
        // OpenCV без broadcast: создадим 3-канальную soft вручную.
        val soft3 = Mat()
        val softChannels = listOf(soft, soft, soft)
        Core.merge(softChannels, soft3)

        val srcMul = Mat()
        Core.multiply(srcF, soft3, srcMul)

        val invSoft3 = Mat()
        Core.subtract(Scalar(1.0, 1.0, 1.0), soft3, invSoft3)
        val dstMul = Mat()
        Core.multiply(dstF, invSoft3, dstMul)

        val sum = Mat()
        Core.add(srcMul, dstMul, sum)

        val out = Mat()
        sum.convertTo(out, CvType.CV_8UC3)

        soft.release(); soft3.release(); invSoft3.release()
        srcF.release(); dstF.release(); srcMul.release(); dstMul.release(); sum.release()
        return out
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
