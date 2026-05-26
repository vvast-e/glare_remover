package com.example.glareremover.processing

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.ByteArrayOutputStream
import java.util.concurrent.TimeUnit

/**
 * Маленький PNG-патч с alpha, который накладывается на ROI в точке (offsetX, offsetY).
 * Сервер возвращает только реально исправленные пиксели → бесшовное наложение.
 */
data class GlarePatch(
    val bitmap: Bitmap,
    val offsetX: Int,
    val offsetY: Int,
)

class ServerClient(private var serverUrl: String) {

    private val client = OkHttpClient.Builder()
        .connectTimeout(5, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .writeTimeout(10, TimeUnit.SECONDS)
        .build()

    fun updateUrl(url: String) { serverUrl = url.trimEnd('/') }

    /**
     * Отправляет ROI-кадр и маску засвета на сервер.
     * Возвращает GlarePatch (PNG с alpha + смещение внутри ROI) или null при ошибке.
     */
    suspend fun processFrame(frameBitmap: Bitmap, maskBitmap: Bitmap): GlarePatch? =
        withContext(Dispatchers.IO) {
            try {
                val frameBytes = frameBitmap.toJpegBytes(quality = 95)
                val maskBytes = maskBitmap.toPngBytes()

                val body = MultipartBody.Builder()
                    .setType(MultipartBody.FORM)
                    .addFormDataPart(
                        "frame", "frame.jpg",
                        frameBytes.toRequestBody("image/jpeg".toMediaType()),
                    )
                    .addFormDataPart(
                        "mask", "mask.png",
                        maskBytes.toRequestBody("image/png".toMediaType()),
                    )
                    .build()

                val request = Request.Builder()
                    .url("$serverUrl/process")
                    .post(body)
                    .build()

                val response = client.newCall(request).execute()
                if (!response.isSuccessful) return@withContext null

                // Если бэк сообщил, что маска пустая — пропускаем
                if (response.header("X-Patch-Empty") == "1") return@withContext null

                val x = response.header("X-Patch-X")?.toIntOrNull() ?: 0
                val y = response.header("X-Patch-Y")?.toIntOrNull() ?: 0

                val bytes = response.body?.bytes() ?: return@withContext null
                val bmp = BitmapFactory.decodeByteArray(bytes, 0, bytes.size) ?: return@withContext null
                GlarePatch(bmp, x, y)
            } catch (e: Exception) {
                null
            }
        }

    /**
     * Проверяет доступность сервера.
     */
    suspend fun checkHealth(): Boolean = withContext(Dispatchers.IO) {
        try {
            val request = Request.Builder().url("$serverUrl/health").get().build()
            client.newCall(request).execute().isSuccessful
        } catch (e: Exception) {
            false
        }
    }

    private fun Bitmap.toJpegBytes(quality: Int = 85): ByteArray {
        val out = ByteArrayOutputStream()
        compress(Bitmap.CompressFormat.JPEG, quality, out)
        return out.toByteArray()
    }

    private fun Bitmap.toPngBytes(): ByteArray {
        val out = ByteArrayOutputStream()
        compress(Bitmap.CompressFormat.PNG, 100, out)
        return out.toByteArray()
    }
}
