FROM python:3.11-slim

# System dependencies required by OpenCV, Pillow, and container health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000) for Hugging Face Spaces & secure container execution
RUN useradd -m -u 1000 user

WORKDIR /app

# Install Python dependencies first for better layer caching
COPY --chown=user:user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy project source, model, similarity features, and frontend assets
COPY --chown=user:user . .

# Ensure runtime directories and Keras cache are writable by non-root user
RUN mkdir -p /app/data /app/.keras \
    && chown -R user:user /app

USER user

ENV HOME=/app \
    KERAS_HOME=/app/.keras \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=7860

EXPOSE 7860

# Single worker + 4 threads avoids duplicating TensorFlow weights in memory
CMD ["sh", "-c", "gunicorn app:app --bind 0.0.0.0:${PORT:-7860} --workers 1 --threads 4 --timeout 120"]
