FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/huggingface \
    TORCH_HOME=/tmp/torch

RUN useradd -m -u 1000 user \
    && mkdir -p /tmp/huggingface /tmp/torch \
    && chown -R user:user /tmp/huggingface /tmp/torch

WORKDIR /app

COPY --chown=user:user requirements.txt /app/requirements.txt

# Install CPU-only PyTorch wheel first so requirements.txt stays slim on 16 GB CPU Spaces
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r /app/requirements.txt

COPY --chown=user:user app.py /app/app.py

USER user

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
