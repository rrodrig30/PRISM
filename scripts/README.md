# RITE-NOW Scripts and Docker Setup

This directory contains production-ready scripts for setting up, managing, and deploying RITE-NOW.

## Quick Start

### Option 1: Interactive Setup (Recommended for First-Time Users)

```bash
python scripts/first_time_setup.py
```

This launches an interactive wizard that will:
- Check system requirements (Python, GPU, disk space, RAM)
- Prompt for data directory location
- Configure DICOM study paths
- Select GPU device
- Set network configuration
- Generate `.env` file
- Download all model weights
- Verify installation

### Option 2: Automated Setup (Bash Script)

```bash
bash scripts/setup_environment.sh
```

This automated script will:
- Check Python version (>= 3.11)
- Check for NVIDIA GPU and CUDA toolkit
- Create virtual environment
- Install all requirements
- Create `.env` from `.env.example`
- Create data directory structure
- Download model weights
- Run verification

### Option 3: Manual Setup

```bash
# 1. Create virtual environment
python3.11 -m venv venv
source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download models
python scripts/download_models.py --all

# 4. Configure environment
cp .env.example .env
nano .env  # Edit as needed

# 5. Verify installation
python scripts/verify_installation.py
```

---

## Script Reference

### `download_models.py`

Downloads pretrained model weights for RIFE interpolation, TotalSegmentator, and KiTS21 nnU-Net.

**Usage:**
```bash
# Download all models
python scripts/download_models.py --all

# Download specific models
python scripts/download_models.py --rife
python scripts/download_models.py --totalsegmentator
python scripts/download_models.py --kits21

# Custom model directory
RITE_NOW_MODEL_DIR=/custom/path python scripts/download_models.py --all
```

**Features:**
- Progress bars with download speed
- SHA256 hash verification
- Resumable downloads with retry logic
- Automatic extraction of zip archives
- Skips already-downloaded files

**Model Details:**
| Model | Size | Description |
|-------|------|-------------|
| RIFE v4.6 | ~67 MB | Optical flow model for CT slice interpolation |
| TotalSegmentator | ~300 MB | 104 anatomic structures including kidneys |
| KiTS21 nnU-Net | ~485 MB | Kidney/tumor/cyst specific segmentation |

---

### `verify_installation.py`

Comprehensive post-installation verification checks.

**Usage:**
```bash
# Full verification
python scripts/verify_installation.py

# Quick check (skip detailed GPU info)
python scripts/verify_installation.py --quick
```

**Checks Performed:**
- ✓ Python version (>= 3.11)
- ✓ All required packages importable with version info
- ✓ CUDA availability and GPU detection
- ✓ GPU VRAM and compute capability
- ✓ Model files exist (RIFE, TotalSegmentator, KiTS21)
- ✓ `.env` file exists and valid
- ✓ Data directory structure
- ✓ Port availability

**Exit Codes:**
- `0`: All checks passed
- `1`: One or more checks failed

---

### `setup_environment.sh`

First-time system setup (Bash script).

**Usage:**
```bash
bash scripts/setup_environment.sh
```

**What It Does:**
1. Checks Python version >= 3.11
2. Checks for NVIDIA GPU and CUDA
3. Creates virtual environment (`venv/`)
4. Upgrades pip, setuptools, wheel
5. Installs `requirements.txt`
6. Creates `.env` from `.env.example`
7. Creates data directory structure
8. Downloads all model weights
9. Runs verification
10. Prints next steps

**Requirements:**
- Python 3.11+
- bash
- NVIDIA GPU (optional, warns if missing)

---

### `start.sh`

Application start script with health checks and daemon mode support.

**Usage:**
```bash
# Start in foreground (logs to console)
bash scripts/start.sh

# Start in background (daemon mode)
bash scripts/start.sh --daemon

# Start with auto-reload (development mode)
bash scripts/start.sh --reload
```

**Features:**
- Activates virtual environment automatically
- Loads configuration from `.env`
- Checks if already running (reads PID file)
- Runs pre-flight verification check
- Writes PID to `{DATA_DIR}/rite_now.pid`
- Logs to `{DATA_DIR}/logs/rite_now.log` in daemon mode
- Prints access URL on startup

**Environment Variables:**
- `RITE_NOW_HOST`: Server bind address (default: 127.0.0.1)
- `RITE_NOW_PORT`: Server port (default: 8080)
- `RITE_NOW_LOG_LEVEL`: Log level (default: INFO)
- `RITE_NOW_DATA_DIR`: Data directory (default: ./data)

---

### `stop.sh`

Gracefully stops RITE-NOW application running in daemon mode.

**Usage:**
```bash
bash scripts/stop.sh
```

**Shutdown Process:**
1. Reads PID from `{DATA_DIR}/rite_now.pid`
2. Sends SIGTERM for graceful shutdown
3. Waits up to 10 seconds
4. Sends SIGKILL if still running
5. Removes PID file

**Fallback:**
If no PID file exists, searches for process by name and offers to terminate.

---

### `first_time_setup.py`

Interactive setup wizard (Python script).

**Usage:**
```bash
python scripts/first_time_setup.py
```

**Interactive Prompts:**
1. System requirements check (Python, disk space, RAM, GPU)
2. Data directory path configuration
3. DICOM root paths (multiple allowed)
4. GPU device selection (if multiple GPUs detected)
5. Network settings (host, port)
6. Generate `.env` file
7. Download models
8. Run verification

**Features:**
- Ctrl+C safe (graceful interrupt handling)
- Input validation with retries
- Creates directories automatically
- Detects available GPUs with detailed info
- Summarizes configuration at end

---

## Docker Deployment

### Building the Image

```bash
# Build with default settings
docker build -t rite-now:latest -f docker/Dockerfile .

# Build without model baking (faster build, models downloaded at runtime)
docker build --target application -t rite-now:latest -f docker/Dockerfile .

# Multi-platform build
docker buildx build --platform linux/amd64,linux/arm64 -t rite-now:latest -f docker/Dockerfile .
```

### Running the Container

```bash
# Simple run
docker run --gpus all -p 8080:8080 rite-now:latest

# With volume mounts
docker run --gpus all \
  -p 8080:8080 \
  -v $(pwd)/data:/data \
  -v /mnt/dicom_studies:/dicom:ro \
  rite-now:latest

# With environment variables
docker run --gpus all \
  -p 8080:8080 \
  -e RITE_NOW_GPU_DEVICE=0 \
  -e RITE_NOW_LOG_LEVEL=DEBUG \
  -v $(pwd)/data:/data \
  rite-now:latest
```

### Using Docker Compose

```bash
# Start services
docker-compose -f docker/docker-compose.yml up -d

# View logs
docker-compose -f docker/docker-compose.yml logs -f

# Stop services
docker-compose -f docker/docker-compose.yml down

# Rebuild and restart
docker-compose -f docker/docker-compose.yml up -d --build
```

### Docker Compose Configuration

The `docker-compose.yml` includes:
- GPU support via nvidia-docker runtime
- Health check endpoint
- Volume mounts for data and DICOM studies
- Environment variable configuration
- Resource limits (CPU, memory)
- Restart policy (unless-stopped)
- Logging configuration
- Security options

**Required Environment Variables in `.env`:**
```bash
RITE_NOW_PORT=8080
RITE_NOW_GPU_DEVICE=0
RITE_NOW_DICOM_HOST_PATH=/mnt/imaging_data
RITE_NOW_DATA_HOST_PATH=./data
```

### Dockerfile Multi-Stage Build

The Dockerfile uses a multi-stage build for optimization:

1. **Base**: System dependencies (Python 3.11, CUDA, system libs)
2. **Dependencies**: Python package installation
3. **Application**: Copy application code
4. **Models**: Download pretrained weights (baked into image)
5. **Final**: Production image with non-root user

**Image Size:**
- Without models: ~3.5 GB
- With models: ~4.5 GB

---

## Troubleshooting

### "CUDA not available" Error

**Cause:** NVIDIA drivers or CUDA toolkit not installed.

**Solution:**
```bash
# Check NVIDIA driver
nvidia-smi

# If not found, install drivers
# Ubuntu/Debian:
sudo apt-get install nvidia-driver-525

# Then verify CUDA
python -c "import torch; print(torch.cuda.is_available())"
```

### "Port already in use" Error

**Cause:** Another service is using port 8080.

**Solution:**
```bash
# Find process using port
sudo lsof -i :8080

# Kill the process or change port in .env
RITE_NOW_PORT=8081
```

### "Model download failed" Error

**Cause:** Network issues or invalid URLs.

**Solution:**
```bash
# Retry download
python scripts/download_models.py --all

# Download individually
python scripts/download_models.py --rife
python scripts/download_models.py --totalsegmentator
python scripts/download_models.py --kits21
```

### "Permission denied" Error

**Cause:** Scripts not executable or insufficient permissions.

**Solution:**
```bash
# Make scripts executable
chmod +x scripts/*.sh scripts/*.py

# Or run with explicit interpreter
bash scripts/start.sh
python scripts/verify_installation.py
```

### Docker "Failed to initialize NVML" Error

**Cause:** nvidia-docker runtime not installed.

**Solution:**
```bash
# Install nvidia-docker2
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Test
docker run --rm --gpus all nvidia/cuda:11.8.0-base-ubuntu22.04 nvidia-smi
```

---

## Environment Variables Reference

All scripts respect the following environment variables (set in `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `RITE_NOW_HOST` | 127.0.0.1 | Server bind address |
| `RITE_NOW_PORT` | 8080 | Server port |
| `RITE_NOW_DATA_DIR` | ./data | Data directory path |
| `RITE_NOW_MODEL_DIR` | {DATA_DIR}/models | Model weights directory |
| `RITE_NOW_GPU_DEVICE` | 0 | CUDA device index |
| `RITE_NOW_LOG_LEVEL` | INFO | Logging verbosity |
| `RITE_NOW_FORCE_CPU` | false | Disable GPU (CPU-only mode) |

See `.env.example` for complete list.

---

## Development Workflow

### Standard Development Cycle

```bash
# 1. Activate environment
source venv/bin/activate

# 2. Make code changes
# ...

# 3. Run in development mode (auto-reload)
bash scripts/start.sh --reload

# 4. Test changes in browser
# http://127.0.0.1:8080

# 5. Stop server (Ctrl+C)
```

### Running Tests

```bash
source venv/bin/activate
pytest tests/ -v
```

### Code Formatting

```bash
source venv/bin/activate
black rite_now/
mypy rite_now/
```

---

## Production Deployment Checklist

- [ ] Review and customize `.env` configuration
- [ ] Set `RITE_NOW_HOST=0.0.0.0` for network access
- [ ] Configure firewall to allow port 8080
- [ ] Set strong `RITE_NOW_AUTH_TOKEN` for authentication
- [ ] Configure DICOM root paths
- [ ] Verify GPU is detected: `nvidia-smi`
- [ ] Download all models: `python scripts/download_models.py --all`
- [ ] Run verification: `python scripts/verify_installation.py`
- [ ] Test startup: `bash scripts/start.sh --daemon`
- [ ] Check logs: `tail -f data/logs/rite_now.log`
- [ ] Verify access: `curl http://localhost:8080/health`
- [ ] Set up log rotation for production logs
- [ ] Configure backup schedule for data directory
- [ ] Document access URLs and credentials

---

## Getting Help

- **Verification Issues:** Run `python scripts/verify_installation.py` for detailed diagnostics
- **Model Downloads:** Check `data/models/` for downloaded weights
- **Application Logs:** Check `data/logs/rite_now.log`
- **GPU Issues:** Run `nvidia-smi` and check CUDA availability
- **Port Conflicts:** Check with `sudo lsof -i :8080`

For more information, see:
- `README.md` - Main project documentation
- `RITE_NOW_Program_Design_Document.md` - Architecture details
- `RITE_NOW_Software_Design_Document.md` - Implementation specifications
