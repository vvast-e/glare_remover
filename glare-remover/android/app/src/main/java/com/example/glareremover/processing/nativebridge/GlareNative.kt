package com.example.glareremover.processing.nativebridge

import org.opencv.core.Mat

/**
 * JNI-обвязка к нативному модулю glare_native (CMake + OpenCV Prefab).
 *
 * Зеркалит две функции из server/postprocess.py:
 *   - build_clipped_core
 *   - physical_diffuse_recovery
 *
 * Mat'ы передаются через nativeObj (long-указатель на cv::Mat). Это стандартный
 * pattern OpenCV Android: Kotlin-Mat и C++ cv::Mat — одна и та же структура в памяти.
 */
object GlareNative {

    init {
        System.loadLibrary("glare_native")
    }

    /**
     * Выделяет клиппированное ядро блика (пиксели где R,G,B >= satThr).
     * @param imgRgb  RGB Mat (CV_8UC3)
     * @param mask    маска блика (CV_8UC1, 255=блик)
     * @param satThr  порог насыщения (обычно 245)
     * @param out     выход (CV_8UC1) — создаётся вызывающим
     */
    fun buildClippedCore(imgRgb: Mat, mask: Mat, satThr: Int, out: Mat) {
        buildClippedCore(imgRgb.nativeObjAddr, mask.nativeObjAddr, satThr, out.nativeObjAddr)
    }

    /**
     * Физическое восстановление diffuse-компоненты через Dichromatic Reflection Model.
     * Подробности — комментарии в postprocess.py:160-244.
     */
    fun physicalDiffuseRecovery(
        filledRgb: Mat,
        originalRgb: Mat,
        mask: Mat,
        clippedMask: Mat,
        textureKeepPartial: Float = 0.35f,
        textureKeepClipped: Float = 0.5f,
        ringPx: Int = 25,
        out: Mat,
    ) {
        physicalDiffuseRecovery(
            filledRgb.nativeObjAddr,
            originalRgb.nativeObjAddr,
            mask.nativeObjAddr,
            clippedMask.nativeObjAddr,
            textureKeepPartial,
            textureKeepClipped,
            ringPx,
            out.nativeObjAddr,
        )
    }

    @JvmStatic
    private external fun buildClippedCore(
        imgRgbAddr: Long, maskAddr: Long, satThr: Int, outAddr: Long,
    )

    @JvmStatic
    private external fun physicalDiffuseRecovery(
        filledRgbAddr: Long, originalRgbAddr: Long,
        maskAddr: Long, clippedMaskAddr: Long,
        textureKeepPartial: Float, textureKeepClipped: Float,
        ringPx: Int,
        outAddr: Long,
    )
}
