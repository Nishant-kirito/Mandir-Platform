FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only torch wheels keep the image small; drop the index URL to use CUDA builds.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.2.0 torchvision==0.17.0 \
    && pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY main.py .

ENV MANDIR_OUTPUT_DIR=/data/output \
    MANDIR_MODEL_DIR=/data/models \
    HF_HOME=/data/hf-cache
EXPOSE 8000
CMD ["python", "main.py"]
