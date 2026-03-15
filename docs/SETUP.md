# PRISM Setup Guide

## Prerequisites

- **Python 3.11+** (3.9+ works but 3.11 is recommended for performance)
- **NVIDIA GPU** with CUDA 11.8+ drivers (optional but strongly recommended)
- **Git** for version control
- **50 GB free disk space** minimum (models ~2 GB, DICOM studies vary)

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/prism.git
cd prism
```

### 2. Create Virtual Environment

```bash
python3.11 -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**PyTorch with CUDA**: If `pip install` installs CPU-only PyTorch, install the CUDA version explicitly:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

Verify GPU access:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Device: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'CPU only')"
```

### 4. Download Model Weights

PRISM uses pretrained neural network models for interpolation and segmentation:

```bash
# Download all models
python scripts/download_models.py --all

# Or download individually
python scripts/download_models.py --rife              # RIFE v4.25 (IFNet_HDv3)
python scripts/download_models.py --totalsegmentator  # TotalSegmentator v2
python scripts/download_models.py --kits21            # KiTS21 nnU-Net
```

Models are saved to the `models/` directory (gitignored). Expected sizes:
- RIFE v4.25: ~24 MB
- TotalSegmentator: downloaded on first use by the library
- KiTS21 nnU-Net: ~250 MB (5 folds)

### 5. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your local paths:

```bash
# Required: where PRISM stores processed data
PRISM_DATA_DIR=/path/to/prism_data

# Required: where model weights are stored
PRISM_MODEL_DIR=/path/to/prism_data/models

# Required: comma-separated paths to DICOM study directories
PRISM_DICOM_ROOT_PATHS=/path/to/dicom_studies

# GPU device index (0 for first GPU, -1 or PRISM_FORCE_CPU=true for CPU)
PRISM_GPU_DEVICE=0
```

See `.env.example` for the complete list of configurable parameters.

### 6. Verify Installation

```bash
python scripts/verify_installation.py
```

This checks all dependencies, model files, GPU access, and directory permissions.

### 7. Run

```bash
python -m prism.main
```

Open `http://127.0.0.1:8090` in your browser.

## Docker Deployment

### Build and Run

```bash
# Build the image
docker-compose -f docker/docker-compose.yml build

# Start the container
docker-compose -f docker/docker-compose.yml up -d

# View logs
docker-compose -f docker/docker-compose.yml logs -f

# Stop
docker-compose -f docker/docker-compose.yml down
```

### Docker Prerequisites

- Docker 20.10+ with Docker Compose v2
- NVIDIA Container Toolkit (`nvidia-docker2`) for GPU support
- Host `.env` file configured with paths

### Docker Volume Mounts

The Docker container mounts:
- `PRISM_DATA_HOST_PATH` → `/data` (persistent storage for processed studies)
- `PRISM_DICOM_HOST_PATH` → `/dicom` (read-only DICOM source directory)

Set these in your `.env` before starting:

```bash
PRISM_DATA_HOST_PATH=/path/to/prism_data
PRISM_DICOM_HOST_PATH=/path/to/dicom_studies
```

## GPU Configuration

### Multi-GPU Systems

Set the GPU device index in `.env`:

```bash
PRISM_GPU_DEVICE=0          # Use first GPU
PRISM_GPU_DEVICE=1          # Use second GPU
PRISM_GPU_MEMORY_FRACTION=0.9  # Use 90% of GPU memory
```

### CPU-Only Mode

```bash
PRISM_FORCE_CPU=true
```

Interpolation and segmentation will be significantly slower (10-50x) but functional.

### Memory Management

PRISM explicitly manages GPU memory between pipeline stages with `torch.cuda.empty_cache()`. For systems with limited VRAM:

- Reduce `PRISM_RIFE_BATCH_SIZE` (default 4, try 1-2)
- Use `PRISM_SEG_FAST_MODE=true` for TotalSegmentator
- Registration runs on CPU (SimpleITK) and benefits from limiting ITK threads on high-core-count systems

### ITK Thread Limiting

On systems with many CPU cores (32+), SimpleITK's B-spline registration can allocate excessive per-thread memory. PRISM automatically limits ITK threads to 16. If you experience memory issues during registration, this limit can be adjusted in `prism/imaging/registration.py`.

## Registration Parameters

The default registration parameters have been optimized through systematic benchmarking:

| Parameter | Default | Notes |
|-----------|---------|-------|
| B-spline grid spacing | 40 mm | Best quality/speed balance |
| Sampling fraction | 5% | Equivalent quality to 15% at 3x speedup |
| Pyramid | [4] | Single-level 4x downsampling |
| Coarse registration spacing | 3.0 mm | For coarse-register / fine-apply strategy |
| Noise threshold | 40 HU | For digital subtraction |

These can be overridden in `.env` — see the `PRISM_REG_*` and `PRISM_SUB_*` variables in `.env.example`.

## Directory Structure

After setup, your filesystem should look like:

```
prism/                      # Repository root
├── .env                    # Your local configuration (not tracked)
├── .env.example            # Configuration template
├── models/                 # Model weights (not tracked)
│   └── rife/
│       └── train_log/
│           └── flownet.pkl
├── data/                   # Runtime data (not tracked)
│   ├── studies/            # Processed study data
│   ├── cache/              # Temporary files
│   └── metrics/            # Performance metrics
└── prism/                  # Source code
    ├── core/
    ├── imaging/
    ├── reconstruction/
    ├── web/
    ├── db/
    └── utils/
```

## Troubleshooting

### "CUDA out of memory"

- Reduce `PRISM_RIFE_BATCH_SIZE` in `.env`
- Ensure no other GPU processes are running: `nvidia-smi`
- Try `PRISM_GPU_MEMORY_FRACTION=0.7`

### "Module not found" errors

- Ensure the virtual environment is activated: `source venv/bin/activate`
- Reinstall dependencies: `pip install -r requirements.txt`

### Registration takes too long

- Default parameters are optimized for quality/speed. If registration exceeds 15 min/phase:
  - Increase `PRISM_REG_BSPLINE_GRID_SPACING_MM` (try 50-60 mm)
  - Decrease `PRISM_REG_SAMPLING_PERCENTAGE` (try 0.03)
  - Use `PRISM_REG_COARSE_SPACING_MM=3.0` to enable coarse-register / fine-apply

### TotalSegmentator download fails

TotalSegmentator downloads its own weights on first use. If this fails behind a proxy:

```bash
# Download manually and place in the nnUNet results directory
export nnUNet_results=/path/to/prism_data/models/nnunet
```

### DICOM series not detected

- Verify the DICOM directory path in `PRISM_DICOM_ROOT_PATHS`
- PRISM expects standard DICOM directory structure: `Patient/Study/Series/`
- Files can be extension-less (common for anonymized DICOM)
