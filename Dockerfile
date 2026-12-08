FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY step2_prepare_and_baselines.py .
COPY step3_train_and_ablate.py .
COPY step4_generate_assets.py .
COPY cache/best_visdom_ranker.pt ./cache/best_visdom_ranker.pt

CMD ["python", "step3_train_and_ablate.py"]