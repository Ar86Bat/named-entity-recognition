# Use slim Python base image
FROM python:3.10-slim

# Env
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    TOKENIZERS_PARALLELISM=false

WORKDIR /app

# Deps
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir --upgrade pip \
 && python3 -m pip install --no-cache-dir -r requirements.txt

# Pre-download model (no heredoc!)
RUN python3 -c "from transformers import AutoTokenizer,AutoModelForTokenClassification; \
m='iiiorg/piiranha-v1-detect-personal-information'; \
AutoTokenizer.from_pretrained(m); AutoModelForTokenClassification.from_pretrained(m)"

# App
COPY app.py .
EXPOSE 8000
CMD ["python3","-m","uvicorn","app:app","--host","0.0.0.0","--port","8000","--workers","1"]
