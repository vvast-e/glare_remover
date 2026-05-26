package com.example.glareremover.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

class OverlayRenderer @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val facePaint = Paint().apply {
        color = Color.GREEN
        style = Paint.Style.STROKE
        strokeWidth = 4f
        isAntiAlias = true
    }
    private val glarePaint = Paint().apply {
        color = Color.RED
        style = Paint.Style.STROKE
        strokeWidth = 3f
        isAntiAlias = true
    }
    private val textPaint = Paint().apply {
        color = Color.YELLOW
        textSize = 48f
        isAntiAlias = true
    }

    private var faceBoxes: List<RectF> = emptyList()
    private var glareRoiRect: RectF? = null
    private var fps: Float = 0f

    // Масштабный коэффициент: оверлей может иметь другой размер, чем кадр с камеры
    private var scaleX = 1f
    private var scaleY = 1f

    fun update(
        faceBoxes: List<RectF>,
        glareRoiRect: RectF?,
        fps: Float,
        frameWidth: Int,
        frameHeight: Int,
    ) {
        scaleX = width.toFloat() / frameWidth.coerceAtLeast(1)
        scaleY = height.toFloat() / frameHeight.coerceAtLeast(1)
        this.faceBoxes = faceBoxes
        this.glareRoiRect = glareRoiRect
        this.fps = fps
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)

        faceBoxes.forEach { box ->
            canvas.drawRect(box.scaled(), facePaint)
        }

        glareRoiRect?.let { rect ->
            canvas.drawRect(rect.scaled(), glarePaint)
        }

        canvas.drawText("FPS: ${"%.1f".format(fps)}", 30f, 70f, textPaint)
        if (glareRoiRect != null) {
            canvas.drawText("Засвет обнаружен", 30f, 130f, glarePaint.also { it.style = Paint.Style.FILL })
        }
    }

    private fun RectF.scaled() = RectF(
        left * scaleX, top * scaleY,
        right * scaleX, bottom * scaleY,
    )
}
