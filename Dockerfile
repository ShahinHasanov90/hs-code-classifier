FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends gcc libgomp1 && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY src/ src/
COPY setup.py .
COPY README.md .
COPY config/ config/
COPY data/ data/

# Install package
RUN pip install --no-cache-dir -e .

# Copy model if available
COPY models/ models/ 2>/dev/null || true

# Set environment variables
ENV PYTHONPATH=/app/src
ENV MODEL_PATH=/app/models/hs_classifier.pkl
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "classifier.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
