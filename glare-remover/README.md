# Glare Remover — удаление засветов с лица в реальном времени

Архитектура: Android-приложение (клиент) + Python-сервер (на ноутбуке).

## Стек технологий

| Компонент | Технология |
|---|---|
| Детекция лица | MediaPipe FaceDetection (TFLite, AI, локально на телефоне) |
| Обнаружение засвета | OpenCV HSV-порог (V > 240, S < 40) |
| Удаление засвета | LaMa (Large Mask Inpainting, ONNX, на ноутбуке) |
| Связь | HTTP (OkHttp) по Wi-Fi |

---

## Быстрый старт

### 1. Подготовка сервера (ноутбук)

```bash
cd server
pip install -r requirements.txt
```

Скачать модель LaMa:
1. Открыть https://huggingface.co/Carve/LaMa-ONNX
2. Скачать `lama_fp32.onnx` (208 MB)
3. Положить в `server/models/lama_fp32.onnx`

Запустить сервер:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

Узнать IP ноутбука (нужен для приложения):
```
ipconfig        # Windows
ifconfig        # Linux/Mac
```

### 2. Подготовка Android-проекта

Скачать модель MediaPipe в `android/app/src/main/assets/`:
```bash
# PowerShell:
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite" -OutFile "android/app/src/main/assets/face_detection_short_range.tflite"
```

Открыть папку `android/` в Android Studio → собрать и установить APK.

### 3. Использование

1. Запустить сервер на ноутбуке
2. Открыть приложение на телефоне
3. Ввести IP сервера в поле внизу (телефон и ноутбук должны быть в одной Wi-Fi сети)
4. Направить камеру на лицо при ярком боковом освещении
5. Приложение обнаружит засвет (красная рамка) и отправит кадр на сервер для обработки

---

## Как работает пайплайн

```
Телефон (каждый кадр ~33мс):
  1. CameraX → RGBA Bitmap
  2. [AI] MediaPipe → bounding box лица
  3. OpenCV HSV-порог → маска засвета (255 = засвет)
  4. Если засвет найден → HTTP POST на сервер (ROI + маска)

Сервер (~300-800мс):
  5. Принять ROI (JPEG) + маску (PNG)
  6. [AI] LaMa ONNX → inpainting области засвета
  7. Вернуть обработанный ROI (JPEG)

Телефон:
  8. Вставить обработанный ROI обратно в кадр
  9. Отобразить результат
```

---

## Структура проекта

```
glare-remover/
├── server/
│   ├── main.py              # FastAPI сервер
│   ├── lama_inpainter.py    # LaMa ONNX инференс
│   ├── requirements.txt
│   └── models/
│       └── lama_fp32.onnx   # (скачать вручную)
│
└── android/
    └── app/src/main/
        ├── java/.../
        │   ├── MainActivity.kt
        │   ├── camera/CameraManager.kt
        │   ├── processing/
        │   │   ├── FaceDetector.kt   # MediaPipe
        │   │   ├── GlareDetector.kt  # OpenCV HSV
        │   │   ├── ServerClient.kt   # OkHttp
        │   │   └── FrameProcessor.kt # Пайплайн
        │   └── ui/OverlayRenderer.kt
        └── assets/
            └── face_detection_short_range.tflite  # (скачать вручную)
```
