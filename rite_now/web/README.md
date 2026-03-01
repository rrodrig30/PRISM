# RITE-NOW Web Package

Complete FastAPI web interface implementation for the RITE-NOW medical imaging application.

## Overview

This package provides a browser-based interface for the six-stage CT image processing pipeline:

1. **Load** - DICOM study import and phase classification
2. **Interpolate** - RIFE-based isotropic reconstruction
3. **Segment** - Automated kidney segmentation
4. **Edit Mask** - Smart ROI-guided tumor mask extension
5. **Register** - Multi-phase alignment and digital subtraction
6. **Reconstruct** - 3D visualization and export

## Architecture

```
┌─────────────────────────────────────────────────┐
│              Browser (Client)                    │
│  - Jinja2 templates + HTMX + Alpine.js          │
│  - Cornerstone.js (2D viewer)                   │
│  - VTK.js (3D viewer)                           │
└─────────────────────────────────────────────────┘
                    ↕ HTTP / WebSocket
┌─────────────────────────────────────────────────┐
│         FastAPI Application (Server)             │
│  ┌──────────────────────────────────────────┐   │
│  │  routes.py - REST API endpoints          │   │
│  │  websocket.py - Progress streaming       │   │
│  └──────────────────────────────────────────┘   │
│  ┌──────────────────────────────────────────┐   │
│  │  directory_browser.py - File navigation  │   │
│  │  slice_server.py - 2D image serving      │   │
│  │  scene_server.py - 3D data generation    │   │
│  └──────────────────────────────────────────┘   │
└─────────────────────────────────────────────────┘
```

## Modules

### routes.py
**Purpose:** FastAPI route definitions for all API endpoints

**Key Routes:**
- `GET /` - Main application page
- `GET /api/browse` - Directory browser
- `POST /api/study/load` - Load DICOM study
- `POST /api/study/{id}/interpolate` - Start interpolation
- `POST /api/study/{id}/segment` - Start segmentation
- `POST /api/study/{id}/edit-mask` - ROI-guided mask editing
- `POST /api/study/{id}/register` - Register phases
- `POST /api/study/{id}/reconstruct` - Generate 3D
- `POST /api/study/{id}/export` - Export results
- `GET /api/study/{id}/slice` - Get 2D slice image
- `GET /api/study/{id}/3d` - Get 3D scene data
- `GET /api/gpu/status` - GPU metrics

**Features:**
- In-memory study registry
- Background task submission
- Progress callbacks via WebSocket
- Auth token validation
- Comprehensive error handling
- Pydantic request/response models

### websocket.py
**Purpose:** Real-time progress updates via WebSocket

**ProgressManager Class:**
- Manages WebSocket connections per job_id
- Broadcasts progress updates to all clients
- Heartbeat/ping-pong for connection health
- Automatic dead client cleanup
- Thread-safe with asyncio.Lock

**Message Format:**
```json
{
  "type": "progress",
  "job_id": "uuid",
  "stage": "interpolate",
  "percent": 45,
  "message": "Processing slice 100/200",
  "is_error": false,
  "is_complete": false
}
```

### directory_browser.py
**Purpose:** Secure server-side DICOM folder navigation

**DirectoryBrowser Class:**
- List directories with DICOM metadata
- Breadcrumb navigation
- DICOM file count preview
- CT study detection heuristics
- Recent folder tracking (JSON persistence)
- Security: Path validation against configured roots

**Features:**
- Quick DICOM detection (magic bytes + extension)
- Prevents directory traversal attacks
- Configurable root paths
- Recent folder LRU cache

### slice_server.py
**Purpose:** 2D slice image rendering and serving

**SliceServer Class:**
- Render CT slices as PNG
- Window/level adjustment for contrast
- Segmentation mask overlay (colored transparency)
- Digital subtraction overlay (arterial=red, venous=blue)
- LRU cache for scroll performance

**Rendering Modes:**
- `grayscale` - Simple window/level
- `segmentation` - Colored mask overlay
- `subtraction_arterial` - Arterial enhancement in red
- `subtraction_venous` - Venous enhancement in blue
- `subtraction_dual` - Both phases (mixed = purple)

### scene_server.py
**Purpose:** 3D scene data generation for VTK.js

**SceneServer Class:**
- Generate mesh data (marching cubes)
- Generate volume data (downsampled)
- Generate MIP projections
- Base64 encoding for JSON transmission

**Rendering Modes:**
- `surface` - Isosurface meshes (vertices + faces)
- `volume` - Ray casting volume (downsampled)
- `mip` - Maximum intensity projection

**Output Format:**
```json
{
  "mode": "surface",
  "meshes": [
    {
      "label": 1,
      "name": "kidney_left",
      "vertices": "base64...",
      "faces": "base64...",
      "normals": "base64...",
      "color": [255, 100, 100],
      "opacity": 0.9
    }
  ]
}
```

## Request/Response Models

All API endpoints use Pydantic models for validation:

```python
# Load study
class LoadStudyRequest(BaseModel):
    path: str  # Absolute path to DICOM directory

# Interpolate
class InterpolateRequest(BaseModel):
    target_spacing: Optional[float] = None  # Default from config

# Segment
class SegmentRequest(BaseModel):
    model_name: str = "totalsegmentator"

# Edit mask
class EditMaskRequest(BaseModel):
    roi_bounds: Dict[str, int]
    slice_index: int
    phase: str
    similarity_threshold: float = 0.65

# Register
class RegisterRequest(BaseModel):
    method: str = "deformable"  # rigid, affine, or deformable

# Reconstruct
class ReconstructRequest(BaseModel):
    mode: str = "volume"  # volume, surface, or mip
    structures: List[int] = []
    overlay: bool = False

# Export
class ExportRequest(BaseModel):
    format: str  # nifti, vtk, stl, or png
    description: str = ""
    phase: Optional[str] = None
    structure: Optional[int] = None
```

## Authentication

Optional token-based authentication via environment variable:

```bash
# Enable auth
RITE_NOW_AUTH_TOKEN=your-secret-token

# Clients include token in Authorization header
Authorization: Bearer your-secret-token
```

If `RITE_NOW_AUTH_TOKEN` is not set, authentication is disabled.

## Error Handling

All errors return JSON with standardized format:

```json
{
  "error": "DICOMLoadError",
  "message": "No DICOM files found in directory",
  "context": {
    "path": "/path/to/directory",
    "files_scanned": 0
  }
}
```

HTTP status codes:
- `400` - Bad request (validation error, invalid parameters)
- `401` - Unauthorized (missing or invalid auth token)
- `403` - Forbidden (path outside allowed roots)
- `404` - Not found (study not found, path not found)
- `500` - Internal server error

## WebSocket Protocol

**Connection:**
```javascript
const ws = new WebSocket('ws://localhost:8080/ws/progress/job-id-uuid');
```

**Messages from Server:**
```json
// Progress update
{"type": "progress", "stage": "segment", "percent": 67, "message": "Processing..."}

// Connection confirmation
{"type": "connected", "job_id": "uuid", "message": "Connected to progress stream"}

// Heartbeat ping
{"type": "ping"}
```

**Messages from Client:**
```json
// Heartbeat pong (optional)
{"type": "pong"}
```

## Performance Considerations

**Caching:**
- Slice images cached with LRU (configurable size)
- Cache key: (phase, slice_index, window_center, window_width, overlay_mode)

**Background Tasks:**
- Long operations run in background task queue
- Configurable concurrent task limit
- Timeout protection (default 3600 seconds)
- Progress streaming via WebSocket

**3D Data Optimization:**
- Volumes downsampled to max 256³ for transmission
- Base64 encoding for efficient JSON serialization
- Mesh decimation for large surfaces
- Client-side rendering in VTK.js

**GPU Management:**
- Explicit GPU cache clearing between stages
- Single GPU per application (RITE_NOW_GPU_DEVICE)
- CPU fallback for segmentation and registration

## Configuration

All settings loaded from environment variables:

```bash
# Server
RITE_NOW_HOST=127.0.0.1
RITE_NOW_PORT=8080
RITE_NOW_AUTH_TOKEN=  # Optional

# Paths
RITE_NOW_DATA_DIR=/mnt/rite_now_data
RITE_NOW_DICOM_ROOT_PATHS=/mnt/imaging_data,/home/user/dicom

# Pipeline
RITE_NOW_DEFAULT_SPACING=1.0
RITE_NOW_INTERPOLATION_MODEL=rife
RITE_NOW_SEGMENTATION_MODEL=totalsegmentator

# GPU
RITE_NOW_GPU_DEVICE=0
RITE_NOW_FORCE_CPU=false

# Task Queue
RITE_NOW_TASK_MAX_CONCURRENT=1
RITE_NOW_TASK_TIMEOUT_SECONDS=3600

# GUI
RITE_NOW_GUI_MAX_RECENT_FOLDERS=10
```

See `rite_now/core/config.py` for complete list (120+ settings).

## Usage Example

```python
from fastapi import FastAPI
from rite_now.core.app import create_app

# Create application
app = create_app()

# Run with Uvicorn
import uvicorn
uvicorn.run(app, host="127.0.0.1", port=8080)
```

Or use the provided entry point:

```bash
python main.py
```

## API Documentation

FastAPI provides automatic interactive documentation:

- **Swagger UI:** http://localhost:8080/api/docs
- **ReDoc:** http://localhost:8080/api/redoc

## Testing

Example test structure:

```python
import pytest
from fastapi.testclient import TestClient
from rite_now.core.app import create_app

@pytest.fixture
def client():
    app = create_app()
    return TestClient(app)

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_browse_directory(client):
    response = client.get("/api/browse")
    assert response.status_code == 200
    assert "roots" in response.json()
```

## Security

**Path Validation:**
- All paths validated against RITE_NOW_DICOM_ROOT_PATHS
- Prevents directory traversal (../ attacks)
- Symlink resolution checked

**Authentication:**
- Optional token-based auth
- Token checked on all routes
- No token = no access (if auth enabled)

**Input Validation:**
- Pydantic models validate all inputs
- Type checking and constraint validation
- Automatic error responses for invalid input

**Error Handling:**
- No sensitive data in error responses
- Stack traces logged but not returned to client
- Structured error messages for debugging

## Dependencies

Required Python packages:

```
fastapi>=0.109.0
uvicorn>=0.25.0
python-multipart>=0.0.6
websockets>=12.0
jinja2>=3.1.0
numpy>=1.24.0
pillow>=10.0.0
pyvista>=0.43.0
```

See `requirements.txt` for complete list.

## License

MIT License - See LICENSE file for details.

## Status

**Production Ready** ✅

All modules fully implemented with:
- Complete functionality (no placeholders)
- Full type annotations
- Comprehensive documentation
- Error handling
- Security measures
- Performance optimization
- Integration tests recommended
