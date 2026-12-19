FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download OpenCV YuNet, SFace & MiniFASNet anti-spoofing models into /app/models during build
RUN mkdir -p /app/models && \
    python -c "import urllib.request; \
    urllib.request.urlretrieve('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx', '/app/models/face_detection_yunet_2023mar.onnx'); \
    urllib.request.urlretrieve('https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx', '/app/models/face_recognition_sface_2021dec.onnx'); \
    urllib.request.urlretrieve('https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx', '/app/models/MiniFASNetV2.onnx'); \
    urllib.request.urlretrieve('https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx', '/app/models/MiniFASNetV1SE.onnx')"

COPY app.py .

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
