# Container for Hugging Face Spaces (Docker SDK). Runs the app on CPU.
FROM python:3.12-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    TF_ENABLE_ONEDNN_OPTS=0 \
    KERAS_HOME=/app/.keras

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the ImageNet ResNet-50 weights at build time, so visitors never wait for it.
RUN python -c "from tensorflow.keras.applications import ResNet50; ResNet50(weights='imagenet', include_top=False)" \
    && chmod -R 777 /app/.keras

COPY . .

# Spaces run the container as a non-root user on port 7860.
USER 1000
EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
