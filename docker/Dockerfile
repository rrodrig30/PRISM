# RITE-NOW Docker Image
#
# Multi-stage build for production-ready container with GPU support.
# Based on NVIDIA CUDA runtime for GPU-accelerated medical imaging processing.
#
# Build:
#   docker build -t rite-now:latest -f docker/Dockerfile .
#
# Run:
#   docker run --gpus all -p 8080:8080 -v ./data:/data rite-now:latest
#

# ============================================================================
# Stage 1: Base environment with system dependencies
# ============================================================================
FROM nvidia/cuda:11.8.0-runtime-ubuntu22.04 AS base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3-pip \
    python3.11-venv \
    gcc \
    g++ \
    git \
    wget \
    curl \
    ca-certificates \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python3.11 as python3
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# Upgrade pip
RUN python3 -m pip install --upgrade pip setuptools wheel

# ============================================================================
# Stage 2: Python dependencies
# ============================================================================
FROM base AS dependencies

# Set working directory
WORKDIR /tmp

# Copy requirements file
COPY requirements.txt .

# Install Python dependencies
RUN python3 -m pip install --no-cache-dir -r requirements.txt

# ============================================================================
# Stage 3: Application build
# ============================================================================
FROM base AS application

# Copy installed Python packages from dependencies stage
COPY --from=dependencies /usr/local/lib/python3.11/dist-packages /usr/local/lib/python3.11/dist-packages
COPY --from=dependencies /usr/local/bin /usr/local/bin

# Create application user (non-root for security)
RUN useradd -m -u 1000 -s /bin/bash rite_now && \
    mkdir -p /app /data /models && \
    chown -R rite_now:rite_now /app /data /models

# Set working directory
WORKDIR /app

# Copy application code
COPY --chown=rite_now:rite_now . .

# Create data directory structure
RUN mkdir -p /data/studies /data/models /data/cache /data/metrics /data/logs && \
    chown -R rite_now:rite_now /data

# ============================================================================
# Stage 4: Model download
# ============================================================================
FROM application AS models

# Switch to application user
USER rite_now

# Set model directory
ENV RITE_NOW_MODEL_DIR=/data/models

# Download pretrained models during build
# This bakes models into the image, making deployment faster
RUN python3 scripts/download_models.py --all || \
    echo "Warning: Model download failed during build. Models will be downloaded on first run."

# ============================================================================
# Stage 5: Final production image
# ============================================================================
FROM application AS final

# Copy models from previous stage
COPY --from=models --chown=rite_now:rite_now /data/models /data/models

# Switch to application user
USER rite_now

# Set default environment variables
ENV RITE_NOW_HOST=0.0.0.0 \
    RITE_NOW_PORT=8080 \
    RITE_NOW_DATA_DIR=/data \
    RITE_NOW_MODEL_DIR=/data/models \
    RITE_NOW_LOG_LEVEL=INFO \
    RITE_NOW_GPU_DEVICE=0 \
    RITE_NOW_DEFAULT_SPACING=1.0

# Expose port
EXPOSE 8080

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8080/health || exit 1

# Volume mount points
VOLUME ["/data", "/dicom"]

# Set entrypoint and default command
ENTRYPOINT ["python3", "-m"]
CMD ["uvicorn", "rite_now.core.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080"]

# ============================================================================
# Build metadata
# ============================================================================
LABEL maintainer="RITE-NOW Development Team" \
      version="2.0" \
      description="RITE-NOW: Renal Intravascular Tumor Extension - Networked Optimized Workflow" \
      gpu.required="true" \
      cuda.version="11.8"
