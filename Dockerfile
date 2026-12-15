FROM python:3.11-slim

WORKDIR /app

# libgomp1: OpenMP runtime for LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc libpq-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch (the default wheel would pull ~2 GB of CUDA libraries)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN mkdir -p data/models logs

ENV PYTHONUNBUFFERED=1

CMD ["python", "run.py"]
