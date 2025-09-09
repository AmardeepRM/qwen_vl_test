# Use Official PyTorch with CUDA 12.4, cuDNN 8, Ubuntu 22.04 (GPU inference-ready)
FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-devel

# Install system dependencies
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install pip dependencies except flash-attn
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir \
        transformers==4.51.3 \
        accelerate \
        qwen-vl-utils[decord] \
        decord \
        pillow \
        tokenizers==0.21.4 \
        torch==2.8.0 \
        torchvision==0.23.0 \
        Jinja2 \
        opencv-python

# Install flash-attn separately to avoid build isolation issues
RUN pip install --no-cache-dir packaging wheel \
    && pip install --no-cache-dir flash-attn --no-build-isolation

WORKDIR /workspace

# Copy requirements.txt and code
RUN mkdir models
RUN mkdir videos
RUN mkdir outputs
COPY requirements.txt .
COPY inference.py .
COPY functions functions


# # (Optional) Set up non-root user for security
# RUN useradd -m -u 1000 user
# USER user

# ENV HOME=/home/user \
#     PYTHONUNBUFFERED=1

CMD ["python", "inference.py"]
