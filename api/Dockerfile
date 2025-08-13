FROM python:3.11-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy app
COPY app.py .
COPY gunicorn_conf.py .

# Expose port
EXPOSE 8000

# Healthcheck (FastAPI /healthz)
HEALTHCHECK --interval=30s --timeout=3s --retries=5 \
  CMD curl -fsS http://localhost:8000/healthz || exit 1

# Run
CMD ["gunicorn", "-c", "gunicorn_conf.py", "app:app"]

