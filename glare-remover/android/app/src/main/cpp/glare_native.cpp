// Native-реализация двух тяжёлых стадий пост-обработки засветов:
//   1. build_clipped_core — выделение клиппированного ядра блика
//   2. physical_diffuse_recovery — DRM-восстановление diffuse-цвета (Dichromatic Reflection Model)
//
// Зеркалит D:\tm_dz\glare-remover\server\postprocess.py:140-244.
// На C++ ~1:1 c numpy-кодом, без боли с boolean-индексацией.

#include <jni.h>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <vector>
#include <algorithm>
#include <android/log.h>

#define LOG_TAG "glare_native"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

using cv::Mat;
using cv::Vec3b;
using cv::Vec3f;
using cv::Point;
using cv::Rect;

// LAB-диапазон кожи (зеркало _SKIN_*_MIN/MAX из postprocess.py).
// Отсекает губы, волосы, тени, брови, ресницы.
static const float SKIN_L_MIN = 100.f, SKIN_L_MAX = 240.f;
static const float SKIN_A_MIN = 128.f, SKIN_A_MAX = 160.f;
static const float SKIN_B_MIN = 135.f, SKIN_B_MAX = 180.f;

static inline bool isSkinLab(float L, float a, float b) {
    return L >= SKIN_L_MIN && L <= SKIN_L_MAX &&
           a >= SKIN_A_MIN && a <= SKIN_A_MAX &&
           b >= SKIN_B_MIN && b <= SKIN_B_MAX;
}

// median по vector<float> с сортировкой по месту
static float medianInPlace(std::vector<float>& v) {
    if (v.empty()) return 0.f;
    const size_t n = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + n, v.end());
    return v[n];
}

// Целевой LAB-цвет skin-пикселей в кольце вокруг компоненты блика.
// Возвращает true и заполняет out_L/out_a/out_b, либо false если кожи не найдено.
static bool findSkinTarget(
        const Mat& origLab,           // CV_8UC3, LAB
        const Mat& compMask,          // CV_8UC1, 255=компонента
        const Mat& fullMask,          // CV_8UC1, 255=любой блик (для исключения из кольца)
        int ringPx,
        float& out_L, float& out_a, float& out_b) {

    // non_mask: 255 там, где НЕ блик (туда можно смотреть как на чистую кожу)
    Mat nonMask;
    cv::threshold(fullMask, nonMask, 127, 255, cv::THRESH_BINARY_INV);

    auto tryRing = [&](int radius) -> bool {
        Mat kern = cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                             cv::Size(radius * 2 + 1, radius * 2 + 1));
        Mat dilated;
        cv::dilate(compMask, dilated, kern);

        // ring = dilated - comp, оставляем только non-mask пиксели
        Mat ring;
        cv::subtract(dilated, compMask, ring);
        cv::bitwise_and(ring, nonMask, ring);

        std::vector<float> Ls, as_, bs;
        Ls.reserve(2048); as_.reserve(2048); bs.reserve(2048);

        for (int y = 0; y < ring.rows; ++y) {
            const uchar* rrow = ring.ptr<uchar>(y);
            const Vec3b* lrow = origLab.ptr<Vec3b>(y);
            for (int x = 0; x < ring.cols; ++x) {
                if (!rrow[x]) continue;
                float L = lrow[x][0], a = lrow[x][1], bv = lrow[x][2];
                if (!isSkinLab(L, a, bv)) continue;
                Ls.push_back(L); as_.push_back(a); bs.push_back(bv);
            }
        }
        if (Ls.size() < 30) return false;
        out_L = medianInPlace(Ls);
        out_a = medianInPlace(as_);
        out_b = medianInPlace(bs);
        return true;
    };

    if (tryRing(ringPx)) return true;
    if (tryRing(ringPx + 20)) return true;

    // Глобальный fallback: вся не-маска
    std::vector<float> Ls, as_, bs;
    Ls.reserve(8192); as_.reserve(8192); bs.reserve(8192);
    for (int y = 0; y < origLab.rows; ++y) {
        const uchar* nrow = nonMask.ptr<uchar>(y);
        const Vec3b* lrow = origLab.ptr<Vec3b>(y);
        for (int x = 0; x < origLab.cols; ++x) {
            if (!nrow[x]) continue;
            float L = lrow[x][0], a = lrow[x][1], bv = lrow[x][2];
            if (!isSkinLab(L, a, bv)) continue;
            Ls.push_back(L); as_.push_back(a); bs.push_back(bv);
        }
    }
    if (Ls.size() < 30) return false;
    out_L = medianInPlace(Ls);
    out_a = medianInPlace(as_);
    out_b = medianInPlace(bs);
    return true;
}

extern "C" {

// ---------- build_clipped_core ----------
// imgRgbAddr — cv::Mat* RGB8
// maskAddr   — cv::Mat* GRAY8 (255=блик)
// outAddr    — cv::Mat* GRAY8 (выход; 255=клиппированное ядро)
JNIEXPORT void JNICALL
Java_com_example_glareremover_processing_nativebridge_GlareNative_buildClippedCore(
        JNIEnv*, jclass,
        jlong imgRgbAddr, jlong maskAddr, jint satThr, jlong outAddr) {
    Mat& img = *reinterpret_cast<Mat*>(imgRgbAddr);
    Mat& mask = *reinterpret_cast<Mat*>(maskAddr);
    Mat& out = *reinterpret_cast<Mat*>(outAddr);

    if (cv::countNonZero(mask) == 0) {
        out = Mat::zeros(mask.size(), CV_8UC1);
        return;
    }

    // min по 3 каналам ≥ satThr
    std::vector<Mat> ch(3);
    cv::split(img, ch);
    Mat minCh, tmp;
    cv::min(ch[0], ch[1], tmp);
    cv::min(tmp, ch[2], minCh);

    Mat clipped;
    cv::threshold(minCh, clipped, satThr - 1, 255, cv::THRESH_BINARY);
    cv::bitwise_and(clipped, mask, clipped);

    Mat kern = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(clipped, out, cv::MORPH_CLOSE, kern);
}

// ---------- physical_diffuse_recovery ----------
// filledRgbAddr   — Mat* RGB8 (после Telea на clipped-core)
// originalRgbAddr — Mat* RGB8 (исходный кадр, содержит partial-засвет)
// maskAddr        — Mat* GRAY8 (255=весь блик)
// clippedAddr     — Mat* GRAY8 (255=клиппированное ядро)
// outAddr         — Mat* RGB8 (выход)
JNIEXPORT void JNICALL
Java_com_example_glareremover_processing_nativebridge_GlareNative_physicalDiffuseRecovery(
        JNIEnv*, jclass,
        jlong filledRgbAddr, jlong originalRgbAddr,
        jlong maskAddr, jlong clippedAddr,
        jfloat textureKeepPartial, jfloat textureKeepClipped,
        jint ringPx,
        jlong outAddr) {

    Mat& filled = *reinterpret_cast<Mat*>(filledRgbAddr);
    Mat& original = *reinterpret_cast<Mat*>(originalRgbAddr);
    Mat& mask = *reinterpret_cast<Mat*>(maskAddr);
    Mat& clipped = *reinterpret_cast<Mat*>(clippedAddr);
    Mat& out = *reinterpret_cast<Mat*>(outAddr);

    if (cv::countNonZero(mask) == 0) {
        filled.copyTo(out);
        return;
    }

    // RGB → LAB (uint8)
    Mat origLab, filledLab;
    cv::cvtColor(original, origLab, cv::COLOR_RGB2Lab);
    cv::cvtColor(filled, filledLab, cv::COLOR_RGB2Lab);

    // Связные компоненты по mask
    Mat binMask;
    cv::threshold(mask, binMask, 127, 1, cv::THRESH_BINARY);
    Mat labels;
    int numLabels = cv::connectedComponents(binMask, labels, 8, CV_32S);
    if (numLabels <= 1) {
        filled.copyTo(out);
        return;
    }

    Mat outLab = filledLab.clone();

    Mat clippedBool;
    cv::threshold(clipped, clippedBool, 127, 255, cv::THRESH_BINARY);

    for (int label = 1; label < numLabels; ++label) {
        // comp = labels == label
        Mat comp;
        cv::compare(labels, label, comp, cv::CMP_EQ);
        int area = cv::countNonZero(comp);
        if (area < 5) continue;

        float tL, ta, tb;
        if (!findSkinTarget(origLab, comp, mask, ringPx, tL, ta, tb)) continue;

        // partial vs clipped в пределах компоненты
        Mat clippedIn, partialIn;
        cv::bitwise_and(comp, clippedBool, clippedIn);
        cv::bitwise_xor(comp, clippedIn, partialIn); // comp − clipped

        // --- partial: L якорим к tL, варьируем чуть-чуть от ориг L ---
        std::vector<Point> partialPts;
        partialPts.reserve(area);
        std::vector<float> partialL;
        partialL.reserve(area);

        for (int y = 0; y < partialIn.rows; ++y) {
            const uchar* prow = partialIn.ptr<uchar>(y);
            const Vec3b* orow = origLab.ptr<Vec3b>(y);
            for (int x = 0; x < partialIn.cols; ++x) {
                if (!prow[x]) continue;
                partialPts.emplace_back(x, y);
                partialL.push_back((float)orow[x][0]);
            }
        }

        if (!partialPts.empty()) {
            std::vector<float> tmpL = partialL;
            float L_med = medianInPlace(tmpL);
            for (size_t i = 0; i < partialPts.size(); ++i) {
                const Point& p = partialPts[i];
                float newL = tL + (partialL[i] - L_med) * textureKeepPartial;
                Vec3b& dst = outLab.at<Vec3b>(p.y, p.x);
                dst[0] = (uchar)std::clamp(newL, 0.f, 255.f);
                dst[1] = (uchar)std::clamp(ta,   0.f, 255.f);
                dst[2] = (uchar)std::clamp(tb,   0.f, 255.f);
            }
        }

        // --- clipped: L берём из Telea-fill (filled_lab) ---
        std::vector<Point> clipPts;
        clipPts.reserve(area);
        std::vector<float> clipL;
        clipL.reserve(area);

        for (int y = 0; y < clippedIn.rows; ++y) {
            const uchar* crow = clippedIn.ptr<uchar>(y);
            const Vec3b* frow = filledLab.ptr<Vec3b>(y);
            for (int x = 0; x < clippedIn.cols; ++x) {
                if (!crow[x]) continue;
                clipPts.emplace_back(x, y);
                clipL.push_back((float)frow[x][0]);
            }
        }

        if (!clipPts.empty()) {
            std::vector<float> tmpL = clipL;
            float L_med = medianInPlace(tmpL);
            for (size_t i = 0; i < clipPts.size(); ++i) {
                const Point& p = clipPts[i];
                float newL = tL + (clipL[i] - L_med) * textureKeepClipped;
                Vec3b& dst = outLab.at<Vec3b>(p.y, p.x);
                dst[0] = (uchar)std::clamp(newL, 0.f, 255.f);
                dst[1] = (uchar)std::clamp(ta,   0.f, 255.f);
                dst[2] = (uchar)std::clamp(tb,   0.f, 255.f);
            }
        }
    }

    cv::cvtColor(outLab, out, cv::COLOR_Lab2RGB);
}

} // extern "C"
