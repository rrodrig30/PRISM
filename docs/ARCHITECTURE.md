# PRISM Architecture

## System Overview

PRISM is a full-stack medical imaging application built on FastAPI (backend) with a server-driven frontend (HTMX + Alpine.js). The architecture follows a strict layered dependency model where lower layers never import from higher layers.

```
┌─────────────────────────────────────────────┐
│                 main.py                     │  Entry point
├─────────────────────────────────────────────┤
│                  core/                      │  App factory, config, pipeline FSM
├─────────────────────────────────────────────┤
│                  web/                       │  Routes, WebSocket, serving
├──────────────────────┬──────────────────────┤
│      imaging/        │   reconstruction/    │  Processing engines
├──────────────────────┴──────────────────────┤
│           utils/  +  db/                    │  GPU, task queue, file I/O, SQLite
└─────────────────────────────────────────────┘
```

## Package Structure

### `core/` — Application Foundation

| Module | Purpose |
|--------|---------|
| `app.py` | FastAPI application factory (`create_app()`) |
| `config.py` | Singleton configuration loaded from `.env` |
| `pipeline.py` | `PipelineStage` enum (int values 0-6), `PipelineController` state machine |
| `exceptions.py` | Domain-specific exception hierarchy |
| `logging.py` | Structured logging setup |

**Config pattern**: The `config` singleton reads all `PRISM_*` environment variables at import time and exposes them as `ALL_CAPS` attributes. Access via `from prism.core.config import config`.

### `imaging/` — Image Processing Engines

| Module | Purpose |
|--------|---------|
| `dicom_loader.py` | DICOM series loading via SimpleITK, patient metadata extraction |
| `phase_classifier.py` | Four-signal weighted contrast phase detection |
| `interpolation.py` | RIFE v4.25 neural network Z-axis interpolation |
| `_rife_arch.py` | IFNet_HDv3 architecture definition (5 scale levels) |
| `segmentation.py` | TotalSegmentator and KiTS21 nnU-Net integration |
| `mask_editor.py` | ROI-guided feature similarity region growing |
| `preprocessing.py` | Volume preprocessing utilities |
| `registration.py` | Three-step SimpleITK registration (rigid → affine → B-spline) |
| `subtraction.py` | Digital subtraction and color overlay compositing |

### `reconstruction/` — 3D Visualization

| Module | Purpose |
|--------|---------|
| `volume_renderer.py` | Direct volume rendering via PyVista/VTK |
| `surface_renderer.py` | Marching cubes mesh extraction |
| `mip_renderer.py` | Maximum intensity projection |
| `overlay_composer.py` | Multi-layer overlay compositing |
| `exporter.py` | NIFTI, VTK, STL, PNG export |

### `web/` — Web Layer

| Module | Purpose |
|--------|---------|
| `routes.py` | FastAPI route handlers for all API endpoints |
| `websocket.py` | WebSocket progress streaming |
| `directory_browser.py` | Filesystem navigation for DICOM study selection |
| `slice_server.py` | 2D slice rendering and serving (PNG and raw formats) |
| `scene_server.py` | 3D scene data serving for VTK.js viewer |

### `db/` — Data Layer

| Module | Purpose |
|--------|---------|
| `database.py` | SQLite connection management via aiosqlite |
| `models.py` | `Phase` enum (string values), study/series dataclasses |

### `utils/` — Shared Utilities

| Module | Purpose |
|--------|---------|
| `gpu_manager.py` | NVIDIA GPU monitoring, memory management, device selection |
| `task_queue.py` | Async task queue for background processing |
| `file_manager.py` | Path validation, directory management |

## Pipeline State Machine

The `PipelineController` enforces a strict stage ordering defined by the `PipelineStage` enum:

```python
class PipelineStage(IntEnum):
    IDLE = 0
    LOADED = 1
    INTERPOLATED = 2
    SEGMENTED = 3
    MASK_EDITED = 4
    REGISTERED = 5
    RECONSTRUCTED = 6
```

Each stage transition validates that the prerequisite stage is complete. The controller supports rollback (e.g., re-editing a mask invalidates registration and reconstruction).

## Data Flow

### Registration Pipeline

```
DICOM files
    ↓  SimpleITK ImageSeriesReader
3D numpy arrays (Z, Y, X) in HU
    ↓  RIFE interpolation (GPU)
Isotropic volumes (e.g., 1.0 mm)
    ↓  Resample to noncontrast grid
Shape-matched volumes
    ↓  Rigid → Affine → B-spline registration (CPU, SimpleITK)
Registered contrast volumes
    ↓  Subtraction (contrast - baseline)
Enhancement maps
    ↓  Color encoding (arterial=red, venous=blue)
RGB/RGBA overlay images
```

### Coarse-Register / Fine-Apply

For production use, registration is decoupled from output resolution:

```
Fine volumes (0.5-1.0 mm)
    ↓  Downsample
Coarse volumes (3.0 mm)  ──→  Registration (rigid+affine+B-spline)  ──→  Composite transform
    ↓                                                                         ↓
Fine volumes (0.5-1.0 mm) ←──────── Apply transform (B-spline interp) ←──────┘
```

The composite transform is defined in physical (mm) coordinates and is resolution-independent.

## Frontend Architecture

The frontend uses a server-driven approach with minimal client-side JavaScript:

- **HTMX**: Handles all server communication (AJAX requests, WebSocket connections, DOM swapping)
- **Alpine.js**: Lightweight reactivity for UI state (panel toggles, viewer controls)
- **Cornerstone.js**: Medical image 2D viewer with windowing, pan, zoom
- **VTK.js**: 3D volume/surface viewer

### Progress Pattern

Long-running operations use HTMX self-replacing polling:

1. POST request starts background task, returns HTML with `hx-trigger="every 1s"`
2. Polling endpoint returns updated progress HTML with the same trigger
3. On completion, response omits the trigger attribute (stops polling)

This pattern avoids WebSocket complexity for simple progress tracking while maintaining real-time feedback.

## Key Design Decisions

### Phase Classification

Multi-signal approach with weighted voting replaces single-tag classification that was unreliable across scanner manufacturers:

| Signal | Weight | Method |
|--------|--------|--------|
| Contrast agent tag | 0.25 | DICOM tag (0018,0010) |
| Description keywords | 0.30 | Series description pattern matching |
| Relative timing | 0.20 | Acquisition time ordering |
| HU histogram | 0.25 | Aorta ROI mean HU analysis |

### RIFE Interpolation

- Single pass for spacing ratios ≤ 2x
- Recursive passes for ratios ≤ 4x
- Lanczos pre-upscale + RIFE refinement for ratios > 4x
- Input padding to 128-pixel multiples (required by 5-level IFNet encoder-decoder)
- HU normalization: [-1000, 2000] → [0, 1] → RIFE inference → denormalize

### Registration

- Three-step cascade: rigid (global alignment) → affine (scaling/shearing) → B-spline (local deformation)
- Mattes Mutual Information metric with 50 histogram bins
- L-BFGS-B optimizer for B-spline step (100 max function evaluations)
- ITK threads limited to 16 on high-core-count systems to prevent memory exhaustion

### Volume Coordinate Convention

- Internal arrays: **(Z, Y, X)** ordering (numpy convention)
- SimpleITK: **(X, Y, Z)** ordering
- Conversion at boundaries via `[::-1]` index reversal
- Physical coordinates always in millimeters
