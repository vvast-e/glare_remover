package com.example.glareremover.processing

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import androidx.camera.core.ImageProxy
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

data class ProcessingResult(
    val compositedBitmap: Bitmap?,
    val faceBoxes: List<RectF>,
    val glareRoiRect: RectF?,
    val fps: Float,
    val frameWidth: Int,
    val frameHeight: Int,
)

class FrameProcessor(
    private val faceDetector: FaceDetectorHelper,
    private var strategy: ProcessingStrategy,
    private val scope: CoroutineScope,
    private val onResult: (ProcessingResult) -> Unit,
) {
    /** Сменить стратегию налету (тогл Локально/Сервер из MainActivity). */
    fun setStrategy(newStrategy: ProcessingStrategy) {
        strategy = newStrategy
        invalidateCache()
    }

    private val requestInFlight = AtomicBoolean(false)

    // Кэш последнего успешного ответа сервера (PNG-патч с alpha + позиция внутри ROI)
    private var lastPatch: GlarePatch? = null
    private var lastCleanRoiRect: RectF? = null
    private var lastCleanTimestamp: Long = 0L
    private var lastFaceCount: Int = 0

    // Параметры валидности кэша
    private val CACHE_TTL_MS = 2000L           // протухает через 2 секунды
    private val CACHE_MAX_CENTER_SHIFT = 0.20f // допустимое смещение центра (доля размера ROI)
    private val CACHE_MAX_SIZE_DELTA = 0.30f   // допустимое изменение размера ROI

    private var frameCount = 0
    private var lastFpsTime = System.currentTimeMillis()
    private var fps = 0f

    fun processFrame(proxy: ImageProxy) {
        val rawBitmap = proxy.toBitmap()
        val rotation = proxy.imageInfo.rotationDegrees
        proxy.close()

        val bitmap = if (rotation != 0) rotateBitmap(rawBitmap, rotation.toFloat()) else rawBitmap
        val frameW = bitmap.width
        val frameH = bitmap.height

        frameCount++
        val now = System.currentTimeMillis()
        val elapsed = now - lastFpsTime
        if (elapsed >= 1000) {
            fps = frameCount * 1000f / elapsed
            frameCount = 0
            lastFpsTime = now
        }

        val faces = faceDetector.detect(bitmap)
        val faceBoxes = faces.map { it.boundingBox }

        // При смене количества лиц — кэш невалиден
        if (faces.size != lastFaceCount) {
            invalidateCache()
            lastFaceCount = faces.size
        }

        var roiRect: RectF? = null
        var compositedBitmap: Bitmap? = null

        if (faces.isNotEmpty()) {
            val face = faces.first()
            val faceBox = face.boundingBox
            val roiRectFull = GlareDetector.getRoiRect(bitmap, faceBox)
            val skinMask = rasterizeSkinMask(face.skinPath, roiRectFull)
            val glareResult = GlareDetector.detect(bitmap, faceBox, skinMask)

            if (glareResult != null) {
                val (roi, mask) = glareResult
                roiRect = roiRectFull

                // Проверка валидности кэша по времени и геометрии ROI
                val patch = lastPatch
                val cleanRect = lastCleanRoiRect
                val cleanTs = lastCleanTimestamp
                val cacheValid = patch != null && cleanRect != null &&
                    (now - cleanTs) < CACHE_TTL_MS &&
                    roisAreClose(cleanRect, roiRect)

                if (cacheValid && patch != null && cleanRect != null) {
                    compositedBitmap = composeWithPatch(bitmap, patch, cleanRect, roiRect)
                } else if (!cacheValid) {
                    invalidateCache()
                }

                // Асинхронно обработать через выбранную стратегию (локально / на сервере)
                if (requestInFlight.compareAndSet(false, true)) {
                    val capturedRoiRect = roiRect
                    scope.launch(Dispatchers.IO) {
                        val result = strategy.process(roi, mask)
                        if (result != null) {
                            lastPatch = result
                            lastCleanRoiRect = capturedRoiRect
                            lastCleanTimestamp = System.currentTimeMillis()
                        }
                        requestInFlight.set(false)
                    }
                }
            } else {
                invalidateCache()
            }
        } else {
            invalidateCache()
        }

        onResult(
            ProcessingResult(
                compositedBitmap = compositedBitmap,
                faceBoxes = faceBoxes,
                glareRoiRect = roiRect,
                fps = fps,
                frameWidth = frameW,
                frameHeight = frameH,
            )
        )
    }

    private fun invalidateCache() {
        lastPatch = null
        lastCleanRoiRect = null
        lastCleanTimestamp = 0L
    }

    /** Близки ли два ROI по центру и размеру (для валидности кэша). */
    private fun roisAreClose(a: RectF, b: RectF): Boolean {
        val sizeA = (a.width() + a.height()) / 2f
        val sizeB = (b.width() + b.height()) / 2f
        val maxSize = maxOf(sizeA, sizeB).coerceAtLeast(1f)

        val shiftX = abs(a.centerX() - b.centerX()) / maxSize
        val shiftY = abs(a.centerY() - b.centerY()) / maxSize
        val sizeDelta = abs(sizeA - sizeB) / maxSize

        return shiftX < CACHE_MAX_CENTER_SHIFT &&
               shiftY < CACHE_MAX_CENTER_SHIFT &&
               sizeDelta < CACHE_MAX_SIZE_DELTA
    }

    /**
     * Растеризует Path кожи (в координатах исходного кадра) в Bitmap-маску размером с ROI.
     * 255 = кожа, 0 = не-кожа (глаза, губы, брови, фон). Затем эта маска передаётся в
     * GlareDetector чтобы блики искались ТОЛЬКО на коже.
     */
    private fun rasterizeSkinMask(skinPath: Path, roiRect: RectF): Bitmap {
        val w = roiRect.width().toInt().coerceAtLeast(1)
        val h = roiRect.height().toInt().coerceAtLeast(1)
        val mask = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(mask)
        canvas.translate(-roiRect.left, -roiRect.top)

        val paint = Paint().apply {
            isAntiAlias = true
            style = Paint.Style.FILL
            color = Color.WHITE
        }
        canvas.drawPath(skinPath, paint)
        return mask
    }

    /**
     * Накладывает PNG-патч с alpha на живой кадр. Никакого scale, никакого feathering —
     * сервер уже обрезал патч по bbox маски и прорисовал feathered alpha. Получаем
     * бесшовное наложение без видимого прямоугольника.
     *
     * Сервер вернул патч относительно ROI, в координатах ROI; ROI был обрезан из кадра
     * по [cachedRoiRect]. Учитываем смещение лица между cachedRoiRect и текущим roiRect
     * (легкий сдвиг, пока кэш ещё валиден).
     */
    private fun composeWithPatch(
        baseFrame: Bitmap,
        patch: GlarePatch,
        cachedRoiRect: RectF,
        currentRoiRect: RectF,
    ): Bitmap {
        val out = baseFrame.copy(Bitmap.Config.ARGB_8888, true)
        val canvas = Canvas(out)

        // Сдвиг текущего ROI относительно ROI на момент запроса (компенсация движения лица)
        val dx = currentRoiRect.left - cachedRoiRect.left
        val dy = currentRoiRect.top - cachedRoiRect.top

        val x = cachedRoiRect.left + patch.offsetX + dx
        val y = cachedRoiRect.top + patch.offsetY + dy
        canvas.drawBitmap(patch.bitmap, x, y, null)
        return out
    }
}

private fun rotateBitmap(source: Bitmap, degrees: Float): Bitmap {
    val matrix = Matrix().apply { postRotate(degrees) }
    return Bitmap.createBitmap(source, 0, 0, source.width, source.height, matrix, true)
}

