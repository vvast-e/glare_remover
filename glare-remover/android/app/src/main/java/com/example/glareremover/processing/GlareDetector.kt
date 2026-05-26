package com.example.glareremover.processing

import android.graphics.Bitmap
import android.graphics.RectF
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfInt
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

/**
 * Обнаружение засветов внутри области лица.
 *
 * Подход: локальный контраст по V-каналу HSV.
 * Блик = пиксель, который значительно ярче СВОЕГО ОКРУЖЕНИЯ (а не просто абсолютно яркий).
 * Это ловит блики любого тона — белые, розовые, оранжевые — потому что они всегда
 * ярче окружающей кожи. Безразличен к WB и AE камеры.
 */
object GlareDetector {

    // Гистерезис: высокий порог = «семена блика» (центры), низкий = края, которые
    // включаются только если соединены с семенем. Это ловит весь блик целиком,
    // не цепляя обычную кожу.
    private const val SEED_CONTRAST_THRESHOLD = 25.0
    private const val EDGE_CONTRAST_THRESHOLD = 10.0

    // Дополнительно — блик должен быть достаточно ярким абсолютно (не просто светлее тени)
    private const val MIN_BRIGHTNESS = 165.0

    // Размер ядра для оценки «локального фона» (нечётное). 35 даёт более локальную
    // оценку — реальные блики на коже сильнее выделяются над окружением.
    private const val LOCAL_BG_KERNEL = 35

    // Доля от min(roi.w, roi.h) — на сколько сжимаем skin-маску внутрь, чтобы убрать
    // полосу на границе кожи/волос (где локальный контраст велик из-за яркой подсветки).
    private const val SKIN_ERODE_RATIO = 0.02

    // Топ-перцентиль яркости среди skin-пикселей — пиксели ярче этого считаются
    // бликом независимо от локального контраста. Ловит большие блики на подсвеченной
    // стороне лица, где локальный фон тоже высокий.
    private const val GLOBAL_BRIGHT_PERCENTILE = 0.92

    // Sanity check: если маска покрывает > 25% ROI — это не блики, а пересвеченное лицо
    private const val MAX_MASK_RATIO = 0.25

    /**
     * @param bitmap   исходный кадр (полный)
     * @param faceBox  bounding box лица в координатах bitmap
     * @param skinMask  опциональная маска кожи в координатах ROI (тот же размер, что и ROI):
     *                  255=кожа, 0=не-кожа (глаза, губы, брови, фон). Если задана, блики
     *                  ищутся ТОЛЬКО внутри неё → не цепляет белки глаз, зубы, очки.
     * @return Pair<Bitmap ROI, Bitmap маска 255=засвет> или null если засвета нет / маска плохая
     */
    fun detect(bitmap: Bitmap, faceBox: RectF, skinMask: Bitmap? = null): Pair<Bitmap, Bitmap>? {
        val src = Mat()
        Utils.bitmapToMat(bitmap, src)  // RGBA

        // Обрезать ROI по bounding box лица (с небольшим margin)
        val margin = 0.05f
        val x = ((faceBox.left - bitmap.width * margin).toInt()).coerceAtLeast(0)
        val y = ((faceBox.top - bitmap.height * margin).toInt()).coerceAtLeast(0)
        val x2 = ((faceBox.right + bitmap.width * margin).toInt()).coerceAtMost(bitmap.width)
        val y2 = ((faceBox.bottom + bitmap.height * margin).toInt()).coerceAtMost(bitmap.height)
        val roiRect = org.opencv.core.Rect(x, y, x2 - x, y2 - y)

        val roi = Mat(src, roiRect)

        // RGBA → BGR → HSV
        val bgr = Mat()
        Imgproc.cvtColor(roi, bgr, Imgproc.COLOR_RGBA2BGR)
        val hsv = Mat()
        Imgproc.cvtColor(bgr, hsv, Imgproc.COLOR_BGR2HSV)

        // Извлечь V-канал
        val vChannel = Mat()
        Core.extractChannel(hsv, vChannel, 2)

        // Загрузить skin-маску ЗАРАНЕЕ (если передана) — нужна для skin-weighted локального фона
        // и для erode-отступа от границ волос.
        val skinMat8u = Mat()
        val skinReady = skinMask != null
        if (skinReady) {
            val skinRgba = Mat()
            Utils.bitmapToMat(skinMask!!, skinRgba)
            val skinGray = Mat()
            Imgproc.cvtColor(skinRgba, skinGray, Imgproc.COLOR_RGBA2GRAY)
            if (skinGray.size() != vChannel.size()) {
                Imgproc.resize(skinGray, skinGray, vChannel.size(), 0.0, 0.0, Imgproc.INTER_NEAREST)
            }
            // Отступ внутрь — убрать тонкую полосу по границе кожи/волос
            val erodePx = (minOf(vChannel.cols(), vChannel.rows()) * SKIN_ERODE_RATIO).toInt()
                .coerceAtLeast(1).let { if (it % 2 == 0) it + 1 else it }
            val erodeKernel = Imgproc.getStructuringElement(
                Imgproc.MORPH_ELLIPSE, Size(erodePx.toDouble(), erodePx.toDouble())
            )
            Imgproc.erode(skinGray, skinMat8u, erodeKernel)
            skinRgba.release(); skinGray.release()
        }

        // Локальный фон. Если есть skin-маска — считаем СРЕДНЕЕ ТОЛЬКО ПО КОЖЕ:
        //   bg = blur(V * skinMask) / (blur(skinMask) + eps)
        // Это игнорирует яркие волосы рядом, чтобы мягкие блики на коже выделялись.
        val vBackground = Mat()
        if (skinReady) {
            val vF32 = Mat(); val skinF32 = Mat()
            vChannel.convertTo(vF32, CvType.CV_32F)
            skinMat8u.convertTo(skinF32, CvType.CV_32F, 1.0 / 255.0)
            val vWeighted = Mat()
            Core.multiply(vF32, skinF32, vWeighted)
            val k = Size(LOCAL_BG_KERNEL.toDouble(), LOCAL_BG_KERNEL.toDouble())
            val vWBlur = Mat(); val sBlur = Mat()
            Imgproc.boxFilter(vWeighted, vWBlur, CvType.CV_32F, k)
            Imgproc.boxFilter(skinF32, sBlur, CvType.CV_32F, k)
            Core.add(sBlur, Scalar(1e-3), sBlur)
            Core.divide(vWBlur, sBlur, vBackground)
            vF32.release(); skinF32.release(); vWeighted.release(); vWBlur.release(); sBlur.release()
        } else {
            val vBackgroundU8 = Mat()
            Imgproc.GaussianBlur(
                vChannel, vBackgroundU8,
                Size(LOCAL_BG_KERNEL.toDouble(), LOCAL_BG_KERNEL.toDouble()),
                0.0,
            )
            vBackgroundU8.convertTo(vBackground, CvType.CV_32F)
            vBackgroundU8.release()
        }

        // Разность (в signed float)
        val vF = Mat()
        vChannel.convertTo(vF, CvType.CV_32F)
        val diff = Mat()
        Core.subtract(vF, vBackground, diff)

        // Минимальная абсолютная яркость
        val maskBright = Mat()
        Imgproc.threshold(vChannel, maskBright, MIN_BRIGHTNESS, 255.0, Imgproc.THRESH_BINARY)

        // Высокий порог — «семена» (центры блика) по локальному контрасту
        val seedMask = Mat()
        Imgproc.threshold(diff, seedMask, SEED_CONTRAST_THRESHOLD, 255.0, Imgproc.THRESH_BINARY)
        seedMask.convertTo(seedMask, CvType.CV_8U)
        Core.bitwise_and(seedMask, maskBright, seedMask)

        // Низкий порог — «кандидаты» (края блика)
        val edgeMask = Mat()
        Imgproc.threshold(diff, edgeMask, EDGE_CONTRAST_THRESHOLD, 255.0, Imgproc.THRESH_BINARY)
        edgeMask.convertTo(edgeMask, CvType.CV_8U)
        Core.bitwise_and(edgeMask, maskBright, edgeMask)

        // Дополнительный seed-критерий: top-перцентиль яркости skin-пикселей.
        // Ловит большие блики на равномерно подсвеченной стороне лица — там локальный
        // контраст не срабатывает, потому что вся сторона яркая.
        if (skinReady) {
            val pctThresh = computeSkinPercentile(vChannel, skinMat8u, GLOBAL_BRIGHT_PERCENTILE)
            if (pctThresh > MIN_BRIGHTNESS) {
                val globalBright = Mat()
                Imgproc.threshold(vChannel, globalBright, pctThresh, 255.0, Imgproc.THRESH_BINARY)
                Core.bitwise_or(seedMask, globalBright, seedMask)
                Core.bitwise_or(edgeMask, globalBright, edgeMask)
                globalBright.release()
            }
        }

        // Гистерезис: оставить от edgeMask только компоненты, содержащие хоть один пиксель seedMask.
        // Реализация через connectedComponents + проверка пересечения с seedMask.
        val labels = Mat()
        val numLabels = Imgproc.connectedComponents(edgeMask, labels, 8, CvType.CV_32S)

        val mask = Mat.zeros(edgeMask.size(), CvType.CV_8U)
        if (numLabels > 1) {
            // Для каждой компоненты проверить, есть ли в ней хотя бы один seed-пиксель
            val labelsData = IntArray(labels.rows() * labels.cols())
            labels.get(0, 0, labelsData)
            val seedData = ByteArray(seedMask.rows() * seedMask.cols())
            seedMask.get(0, 0, seedData)

            val hasSeed = BooleanArray(numLabels)
            for (i in labelsData.indices) {
                val l = labelsData[i]
                if (l > 0 && seedData[i].toInt() != 0) hasSeed[l] = true
            }

            val maskData = ByteArray(labelsData.size)
            for (i in labelsData.indices) {
                val l = labelsData[i]
                if (l > 0 && hasSeed[l]) maskData[i] = 255.toByte()
            }
            mask.put(0, 0, maskData)
        }

        // Лёгкая морфология: убрать одиночные пиксели + чуть расширить
        val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(3.0, 3.0))
        Imgproc.morphologyEx(mask, mask, Imgproc.MORPH_OPEN, kernel)
        Imgproc.dilate(mask, mask, kernel)

        // Ограничить детекцию областью кожи (уже эродированной)
        if (skinReady) {
            Core.bitwise_and(mask, skinMat8u, mask)
        }

        vChannel.release(); vBackground.release()
        vF.release(); diff.release()
        maskBright.release(); seedMask.release(); edgeMask.release(); labels.release()
        skinMat8u.release()

        // Проверка качества маски
        val nonZero = Core.countNonZero(mask)
        val roiArea = roi.cols() * roi.rows()
        val maskRatio = if (roiArea > 0) nonZero.toDouble() / roiArea else 0.0

        if (nonZero < 50 || maskRatio > MAX_MASK_RATIO) {
            // nonZero < 50 → шум, нет реального блика
            // maskRatio > 25% → не блики, а пересвет/экран → LaMa не справится, лучше пропустить
            roi.release(); bgr.release(); hsv.release(); mask.release(); src.release()
            return null
        }

        // Конвертировать ROI и маску в Bitmap
        val roiBitmap = Bitmap.createBitmap(roi.cols(), roi.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(roi, roiBitmap)

        val maskBitmap = Bitmap.createBitmap(mask.cols(), mask.rows(), Bitmap.Config.ARGB_8888)
        val maskRgba = Mat()
        Imgproc.cvtColor(mask, maskRgba, Imgproc.COLOR_GRAY2RGBA)
        Utils.matToBitmap(maskRgba, maskBitmap)

        roi.release(); bgr.release(); hsv.release(); mask.release()
        maskRgba.release(); src.release()

        return Pair(roiBitmap, maskBitmap)
    }

    /**
     * Возвращает порог V, выше которого находится `1 - p` доля skin-пикселей.
     * Через гистограмму V на skin-маске.
     */
    private fun computeSkinPercentile(vChannel: Mat, skinMask: Mat, p: Double): Double {
        val hist = MatOfFloat()
        Imgproc.calcHist(
            listOf(vChannel),
            MatOfInt(0),
            skinMask,
            hist,
            MatOfInt(256),
            MatOfFloat(0f, 256f),
        )
        val data = FloatArray(256)
        hist.get(0, 0, data)
        val total = data.sum()
        if (total < 1f) return 256.0  // skin-маска пустая — пропускаем
        val target = total * p
        var cum = 0f
        for (i in 0..255) {
            cum += data[i]
            if (cum >= target) {
                hist.release()
                return i.toDouble()
            }
        }
        hist.release()
        return 256.0
    }

    /**
     * Возвращает RectF ROI с учётом margin, используемый при обрезке.
     */
    fun getRoiRect(bitmap: Bitmap, faceBox: RectF): RectF {
        val margin = 0.05f
        val x = ((faceBox.left - bitmap.width * margin)).coerceAtLeast(0f)
        val y = ((faceBox.top - bitmap.height * margin)).coerceAtLeast(0f)
        val x2 = ((faceBox.right + bitmap.width * margin)).coerceAtMost(bitmap.width.toFloat())
        val y2 = ((faceBox.bottom + bitmap.height * margin)).coerceAtMost(bitmap.height.toFloat())
        return RectF(x, y, x2, y2)
    }
}
