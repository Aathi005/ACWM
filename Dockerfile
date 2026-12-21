FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface \
    BACKEND_URL=http://127.0.0.1:8000

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as UID 1000
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch first to avoid large CUDA wheels,
# then requirements.txt plus sentence-transformers (commented out in requirements.txt)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt "sentence-transformers>=2.2.0"

COPY --chown=user:user . /app

# Normalize line endings, set permissions, and prepare writable runtime folders
RUN sed -i 's/\r$//' /app/start.sh && \
    chmod 755 /app/start.sh && \
    mkdir -p /app/data/documents /app/data/vector_store /app/experiments/results /home/user/.cache/huggingface && \
    chown -R user:user /app/start.sh /app/data /app/experiments /home/user

USER user

# Pre-cache all-MiniLM-L6-v2 so the first query doesn't stall on download
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

EXPOSE 7860

CMD ["/app/start.sh"]