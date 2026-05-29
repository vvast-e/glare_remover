package com.example.glareremover.processing

import android.graphics.Bitmap

/**
 * Стратегия пост-обработки кадра. Скрывает выбор между локальным OpenCV-pipeline
 * (LocalProcessor) и серверным (ServerClient).
 *
 * Возвращает GlarePatch (PNG-патч с alpha + offset внутри ROI), или null если
 * обработка не дала результата.
 */
sealed interface ProcessingStrategy {
    suspend fun process(roi: Bitmap, mask: Bitmap): GlarePatch?
}

class LocalStrategy(private val processor: LocalProcessor) : ProcessingStrategy {
    override suspend fun process(roi: Bitmap, mask: Bitmap): GlarePatch? =
        processor.process(roi, mask)
}

class ServerStrategy(private val client: ServerClient) : ProcessingStrategy {
    override suspend fun process(roi: Bitmap, mask: Bitmap): GlarePatch? =
        client.processFrame(roi, mask)
}
