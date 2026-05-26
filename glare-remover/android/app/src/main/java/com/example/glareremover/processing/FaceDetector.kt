package com.example.glareremover.processing

import android.graphics.Bitmap
import android.graphics.Path
import android.graphics.PointF
import android.graphics.RectF
import android.util.Log
import com.google.android.gms.tasks.Tasks
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.face.Face
import com.google.mlkit.vision.face.FaceContour
import com.google.mlkit.vision.face.FaceDetection
import com.google.mlkit.vision.face.FaceDetector
import com.google.mlkit.vision.face.FaceDetectorOptions

/**
 * Результат детекции одного лица.
 *
 * skinPath — полигон кожи в координатах bitmap-а кадра:
 *   FACE контур (или эллипс по boundingBox в фолбэке) минус глаза/брови/губы/ноздри.
 * Никогда не null — если ML Kit не вернул контуры, используем эвристику по пропорциям.
 */
data class DetectedFace(
    val boundingBox: RectF,
    val skinPath: Path,
)

class FaceDetectorHelper {

    private val detector: FaceDetector = FaceDetection.getClient(
        FaceDetectorOptions.Builder()
            .setPerformanceMode(FaceDetectorOptions.PERFORMANCE_MODE_FAST)
            // CONTOUR_MODE_ALL даёт 133-точечную сегментацию лица (вторая нейросеть пайплайна).
            .setContourMode(FaceDetectorOptions.CONTOUR_MODE_ALL)
            .setClassificationMode(FaceDetectorOptions.CLASSIFICATION_MODE_NONE)
            .setMinFaceSize(0.1f)
            .build()
    )

    fun detect(bitmap: Bitmap): List<DetectedFace> {
        val image = InputImage.fromBitmap(bitmap, 0)
        val faces = Tasks.await(detector.process(image))
        return faces.map { face ->
            val r = face.boundingBox
            val box = RectF(r.left.toFloat(), r.top.toFloat(), r.right.toFloat(), r.bottom.toFloat())
            DetectedFace(boundingBox = box, skinPath = buildSkinPath(face, box))
        }
    }

    /**
     * Строит Path кожи: FACE контур (или эллипс по boundingBox если ML Kit
     * не вернул контур) минус глаза/брови/губы/ноздри. Если конкретные hole-контуры
     * не вернулись — вычитаются прямоугольники по типичным пропорциям лица.
     */
    private fun buildSkinPath(face: Face, box: RectF): Path {
        // Диагностика: посчитать что вернул ML Kit
        val nFace = face.getContour(FaceContour.FACE)?.points?.size ?: 0
        val nLEye = face.getContour(FaceContour.LEFT_EYE)?.points?.size ?: 0
        val nREye = face.getContour(FaceContour.RIGHT_EYE)?.points?.size ?: 0
        val nLBrowT = face.getContour(FaceContour.LEFT_EYEBROW_TOP)?.points?.size ?: 0
        val nRBrowT = face.getContour(FaceContour.RIGHT_EYEBROW_TOP)?.points?.size ?: 0
        val nUpLip = face.getContour(FaceContour.UPPER_LIP_TOP)?.points?.size ?: 0
        val nLoLip = face.getContour(FaceContour.LOWER_LIP_BOTTOM)?.points?.size ?: 0
        Log.d(
            "FaceDetector",
            "contours pts: FACE=$nFace EYES=$nLEye/$nREye BROWS=$nLBrowT/$nRBrowT LIPS=$nUpLip/$nLoLip box=${box.width().toInt()}x${box.height().toInt()}",
        )

        // База: контур лица от ML Kit либо эллипс по boundingBox
        val faceContour = face.getContour(FaceContour.FACE)?.points
        val skin = Path().apply {
            fillType = Path.FillType.EVEN_ODD
            if (faceContour != null && faceContour.size >= 3) {
                addPolygon(faceContour)
            } else {
                addOval(box, Path.Direction.CW)
            }
        }

        // Вырезаем глаза/брови/губы либо по точным контурам, либо прямоугольниками по пропорциям
        subtractContourOrFallback(face, skin, FaceContour.LEFT_EYE, leftEyeRect(box))
        subtractContourOrFallback(face, skin, FaceContour.RIGHT_EYE, rightEyeRect(box))
        subtractContourOrFallback(face, skin, FaceContour.LEFT_EYEBROW_TOP, leftBrowRect(box))
        subtractContourOrFallback(face, skin, FaceContour.LEFT_EYEBROW_BOTTOM, leftBrowRect(box))
        subtractContourOrFallback(face, skin, FaceContour.RIGHT_EYEBROW_TOP, rightBrowRect(box))
        subtractContourOrFallback(face, skin, FaceContour.RIGHT_EYEBROW_BOTTOM, rightBrowRect(box))
        subtractContourOrFallback(face, skin, FaceContour.UPPER_LIP_TOP, lipsRect(box))
        subtractContourOrFallback(face, skin, FaceContour.LOWER_LIP_BOTTOM, lipsRect(box))
        // Ноздри/центральная зона носа — у ML Kit нет отдельного контура → всегда прямоугольник
        skin.op(rectPath(nostrilsRect(box)), Path.Op.DIFFERENCE)

        return skin
    }

    private fun subtractContourOrFallback(
        face: Face,
        skin: Path,
        contourType: Int,
        fallback: RectF,
    ) {
        val pts = face.getContour(contourType)?.points
        if (pts != null && pts.size >= 3) {
            skin.op(Path().apply { addPolygon(pts) }, Path.Op.DIFFERENCE)
        } else {
            skin.op(rectPath(fallback), Path.Op.DIFFERENCE)
        }
    }

    private fun leftEyeRect(b: RectF): RectF {
        val w = b.width(); val h = b.height()
        return RectF(b.left + 0.13f * w, b.top + 0.32f * h, b.left + 0.43f * w, b.top + 0.50f * h)
    }

    private fun rightEyeRect(b: RectF): RectF {
        val w = b.width(); val h = b.height()
        return RectF(b.left + 0.57f * w, b.top + 0.32f * h, b.left + 0.87f * w, b.top + 0.50f * h)
    }

    private fun leftBrowRect(b: RectF): RectF {
        val w = b.width(); val h = b.height()
        return RectF(b.left + 0.10f * w, b.top + 0.20f * h, b.left + 0.46f * w, b.top + 0.34f * h)
    }

    private fun rightBrowRect(b: RectF): RectF {
        val w = b.width(); val h = b.height()
        return RectF(b.left + 0.54f * w, b.top + 0.20f * h, b.left + 0.90f * w, b.top + 0.34f * h)
    }

    private fun lipsRect(b: RectF): RectF {
        val w = b.width(); val h = b.height()
        return RectF(b.left + 0.28f * w, b.top + 0.68f * h, b.left + 0.72f * w, b.top + 0.88f * h)
    }

    private fun nostrilsRect(b: RectF): RectF {
        val w = b.width(); val h = b.height()
        return RectF(b.left + 0.38f * w, b.top + 0.55f * h, b.left + 0.62f * w, b.top + 0.66f * h)
    }

    private fun rectPath(r: RectF): Path = Path().apply { addRect(r, Path.Direction.CW) }

    private fun Path.addPolygon(points: List<PointF>) {
        if (points.isEmpty()) return
        moveTo(points[0].x, points[0].y)
        for (i in 1 until points.size) {
            lineTo(points[i].x, points[i].y)
        }
        close()
    }

    fun close() = detector.close()
}
