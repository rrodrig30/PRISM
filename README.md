# PRISM — Phase Resolved Isotropic Subtraction Mapping

PRISM is a web-based medical imaging pipeline for multi-phase CT analysis of renal cell carcinoma. It processes raw DICOM studies through six sequential stages — from loading and interpolation through segmentation, registration, digital subtraction, and 3D reconstruction — delivering publication-quality visualization of contrast enhancement patterns.

## What It Does

Given a multi-phase contrast-enhanced CT study (noncontrast, arterial, venous), PRISM:

1. **Loads** DICOM series and auto-detects contrast phases using weighted signal classification (contrast tags, description keywords, timing, HU histograms)
2. **Interpolates** anisotropic volumes to isotropic spacing using RIFE neural network inference (Real-Time Intermediate Flow Estimation, IFNet_HDv3 architecture)
3. **Segments** kidneys and renal structures via TotalSegmentator v2 or KiTS21 nnU-Net
4. **Edits masks** with smart ROI-guided tumor boundary extension using multi-feature cosine similarity region growing
5. **Registers** contrast phases to the noncontrast baseline (rigid → affine → B-spline deformable), computes digital subtraction, and generates color-coded enhancement overlays (arterial = red, venous = blue)
6. **Reconstructs** 3D visualizations (volume rendering, surface extraction, maximum intensity projection) and exports to NIFTI, VTK, STL, and PNG formats

## Key Features

- **Coarse-register / fine-apply strategy**: Registration is computed at 3.0 mm resolution (~4 min/phase) and the resolution-independent transform is applied to 0.5 mm volumes, decoupling speed from output quality
- **Real-time progress**: WebSocket streaming for all long-running operations
- **Browser-based UI**: HTMX + Alpine.js frontend with Cornerstone.js (2D) and VTK.js (3D) viewers
- **GPU-accelerated**: PyTorch CUDA for RIFE interpolation and segmentation inference
- **Fully configurable**: All parameters driven by `.env` environment variables

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | FastAPI + Uvicorn (async Python 3.11+) |
| Frontend | Jinja2 + HTMX + Alpine.js |
| 2D Viewer | Cornerstone.js |
| 3D Viewer | VTK.js (client) + PyVista (server) |
| Medical Imaging | SimpleITK, pydicom, nibabel |
| ML / GPU | PyTorch + CUDA, TotalSegmentator, nnU-Net |
| Database | SQLite (via aiosqlite) |
| Deployment | Docker with NVIDIA GPU support |

## Quick Start

```bash
# 1. Clone and set up environment
git clone https://github.com/yourusername/prism.git
cd prism
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Download model weights
python scripts/download_models.py --all

# 3. Configure environment
cp .env.example .env
# Edit .env: set PRISM_DATA_DIR, PRISM_DICOM_ROOT_PATHS, PRISM_GPU_DEVICE

# 4. Run
python -m prism.main
# Open http://127.0.0.1:8090
```

See [docs/SETUP.md](docs/SETUP.md) for detailed installation instructions including GPU setup, Docker deployment, and troubleshooting.

## Documentation

| Document | Description |
|----------|-------------|
| [docs/SETUP.md](docs/SETUP.md) | Installation, environment setup, GPU configuration |
| [docs/USAGE.md](docs/USAGE.md) | Pipeline walkthrough, API reference, configuration guide |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | System design, package structure, data flow |
| [CLAUDE.md](CLAUDE.md) | Development context for Claude Code AI assistant |

## Architecture

```
prism/
├── core/            # App factory, config, pipeline state machine, exceptions, logging
├── imaging/         # DICOM loading, phase classification, RIFE interpolation,
│                    #   segmentation, mask editor, registration, subtraction
├── reconstruction/  # Volume/surface/MIP rendering, overlay compositing, export
├── web/             # FastAPI routes, WebSocket progress, directory browser,
│                    #   slice serving, 3D scene serving
├── db/              # SQLite connection, migrations, dataclass models
└── utils/           # GPU manager, async task queue, file I/O
```

**Dependency layers** (strict — lower layers never import from higher):

```
main.py → core/ → web/ → imaging/ + reconstruction/ → utils/ + db/
```

## API Endpoints

```
GET  /                              Main page
GET  /api/browse?path=...           Directory listing
POST /api/study/load                Load DICOM study
POST /api/study/{id}/interpolate    Start interpolation
POST /api/study/{id}/segment        Start segmentation
POST /api/study/{id}/edit-mask      Submit ROI for mask editing
POST /api/study/{id}/register       Start registration + subtraction
POST /api/study/{id}/reconstruct    Generate 3D reconstruction
POST /api/study/{id}/export         Export (NIFTI, VTK, PNG)
WS   /ws/progress/{job_id}          Real-time progress stream
GET  /api/study/{id}/slice          2D slice with optional overlay
GET  /api/study/{id}/3d             3D scene data for VTK.js
```

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | NVIDIA with 8 GB VRAM, CUDA 11.8+ | NVIDIA with 24+ GB VRAM |
| RAM | 32 GB | 64 GB |
| CPU | 8 cores | 16+ cores |
| Storage | 50 GB free | 200+ GB (for DICOM studies) |

CPU-only mode is available (`PRISM_FORCE_CPU=true`) but significantly slower for interpolation and segmentation.

## Development

```bash
# Run tests
pytest

# Run specific test
pytest tests/test_phase_classifier.py
pytest -k "test_name"

# Code formatting
black --check .

# Type checking
mypy prism/
```

## License

MIT License. See [LICENSE](LICENSE) for details.
