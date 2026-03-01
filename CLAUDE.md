# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

RITE-NOW (Renal Imaging Technology Enhancement — Networked Optimized Workflow) is a Python web application for advanced CT scan analysis of renal cell carcinoma. It replaces the prior RITE_AID system with a streamlined ~45-file architecture organized around a six-stage sequential processing pipeline:

1. **Load** — Import DICOM study, auto-detect contrast phases (noncontrast/arterial/venous)
2. **Interpolate** — RIFE-based isotropic reconstruction (default 1mm target spacing)
3. **Segment** — Automated kidney segmentation via TotalSegmentator v2 or KiTS21 nnU-Net
4. **Edit Mask** — Smart ROI-guided tumor boundary extension using feature similarity region growing
5. **Register** — Multi-phase alignment (rigid→affine→B-spline), digital subtraction, color overlay (arterial=red, venous=blue)
6. **Reconstruct** — 3D visualization (volume/surface/MIP rendering), export (NIFTI/VTK/STL/PNG)

Each stage enforces that its prerequisite stage is complete before execution. The `PipelineController` manages state, rollback, and progress streaming.

## Tech Stack

- **Backend**: FastAPI + Uvicorn (async), Python 3.11+
- **Frontend**: Jinja2 templates + HTMX + Alpine.js (server-driven, no heavy JS framework)
- **2D Viewer**: Cornerstone.js; **3D Viewer**: VTK.js (client) + PyVista (server)
- **Medical Imaging**: SimpleITK, pydicom, nibabel
- **ML/GPU**: PyTorch + CUDA 11.8+, TotalSegmentator, nnU-Net
- **Database**: SQLite (replaced Neo4j from RITE_AID)
- **Progress**: WebSocket streaming for long-running operations

## Build & Run Commands

```bash
# Setup
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py --all   # RIFE weights + KiTS21 nnU-Net weights
cp .env.example .env                      # Configure paths, GPU device, etc.

# Run
python -m rite_now.main                   # Serves at http://127.0.0.1:8080

# Tests
pytest                                    # Full suite
pytest tests/test_phase_classifier.py     # Single test file
pytest -k "test_name"                     # Single test by name

# Linting
black --check .                           # 88-char line width
mypy rite_now/                            # Type checking

# GPU verification
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Docker
docker-compose -f docker/docker-compose.yml up
```

## Architecture — Key Packages

```
rite_now/
├── core/          # App factory, config (.env), pipeline state machine, exceptions, logging
├── imaging/       # DICOM loading, phase classification, RIFE interpolation,
│                  # segmentation (TotalSeg/nnU-Net), smart mask editor, registration, subtraction
├── reconstruction/ # Volume/surface/MIP rendering, overlay compositing, NIFTI/VTK/STL export
├── web/           # FastAPI routes, WebSocket progress, directory browser, slice/scene serving
├── db/            # SQLite connection/migrations, dataclass models
└── utils/         # GPU manager, async task queue, file I/O
```

**Dependency layers** (strict — lower layers never import from higher):
- Level 0: `main.py` → Level 1: `core/` → Level 2: `web/` → Level 3: `imaging/` + `reconstruction/` → Level 4: `utils/` + `db/`

## Critical Design Decisions

- **Phase classification** uses four weighted signals (contrast tag 0.25, description keywords 0.30, relative timing 0.20, HU histogram 0.25) with greedy best-match assignment. This replaced RITE_AID's single-tag approach that was unreliable across scanner manufacturers.
- **RIFE interpolation** handles varying spacing ratios: single pass (ratio ≤ 2), recursive passes (≤ 4), Lanczos pre-upscale + RIFE refinement (> 4). Slices are normalized to [0,1] from HU range [-1000, 2000] and padded to multiples of 32.
- **Smart mask editor** computes multi-dimensional feature vectors (HU stats, 8-bin histogram, enhancement delta, Sobel edge gradient, GLCM texture) and uses wavefront-based region growing with cosine similarity.
- **Registration** is three-step: rigid (Euler3D, 6 DOF) → affine (12 DOF) → B-spline deformable, all using Mattes Mutual Information metric.
- **Volume arrays** follow (Z, Y, X) ordering throughout; SimpleITK uses (X, Y, Z) so conversions happen at the boundary via `[::-1]`.

## Environment Configuration

All config via `.env` — key variables: `RITE_NOW_DATA_DIR`, `RITE_NOW_MODEL_DIR`, `RITE_NOW_GPU_DEVICE`, `RITE_NOW_DEFAULT_SPACING`, `RITE_NOW_DICOM_ROOT_PATHS`, `RITE_NOW_AUTH_TOKEN`, `RITE_NOW_HOST`, `RITE_NOW_PORT`.

## Development Rules (from rules.txt)

### Absolute Prohibitions

No fallbacks, No placeholders, No simulations, No mock code, No demo code, No simplified version, No partially functioning version, No nonfunctional code, No emergency bypasses, No crippled code, No frontend errors, No blueprint errors, No router errors, No orphan code, No backend/front end connection errors, No missing backend, No missing DOMs, No missing or outdated API endpoints, No duplicate API endpoints. Everything must function as intended by design.

No example forms/reports — All UI elements generate real data from actual system operations.
No hardcoded elements — All configuration values are loaded from .env variables.
Environment-driven — Complete .env configuration system for all global variables.

### Chain of Thought (COT) Analysis

In all refactoring, you must use chain of thought reasoning. Each task will be analyzed using systematic reasoning:

1. Problem identification and root cause analysis (ultrahard thinking)
2. Solution design and architecture review
3. Implementation planning and dependency mapping
4. Testing strategy and validation approach
5. Risk assessment and mitigation planning

### Tree of Thought (TOT) Evaluation

Solutions will be evaluated using multiple criteria:

1. Reliability: Solution stability and error handling
2. Efficiency: Performance impact and resource usage
3. Completeness: Full implementation without fallbacks, with all interdependent relationships addressed
4. Scalability: Ability to handle growth and load
5. Compliance: Follow all the rules regarding no mock code, fallbacks, placeholder code, TODOs or nonfunctional code

### Success Criteria

- All errors resolved without exception
- All user-reported issues addressed
- All mock/dummy code replaced with real implementations
- Comprehensive testing with 100% functionality
- Performance targets met
- Security requirements fully implemented
- Accessibility standards (WCAG 2.1 AA) achieved

## API Routes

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

## Code Standards

- Python 3.11+ with full type annotations
- PEP 8, 88-char lines (Black formatter)
- Google-style docstrings
- Import order: stdlib → third-party → local
- All long-running operations: async/await with progress callbacks
- GPU memory explicitly managed between pipeline stages (`torch.cuda.empty_cache()`)
- Tests: pytest + pytest-asyncio; GPU tests skip gracefully when CUDA unavailable
