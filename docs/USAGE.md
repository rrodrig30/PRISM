# PRISM Usage Guide

## Pipeline Overview

PRISM processes multi-phase CT studies through six sequential stages. Each stage requires the previous stage to be complete before it can execute.

```
Load → Interpolate → Segment → Edit Mask → Register → Reconstruct
```

## Web Interface

### Starting the Application

```bash
source venv/bin/activate
python -m prism.main
# Server starts at http://127.0.0.1:8090
```

### Loading a Study

1. Use the directory browser in the sidebar to navigate to a DICOM study folder
2. Click **Load Study** to import the DICOM series
3. PRISM auto-detects contrast phases (noncontrast, arterial, venous) using four weighted classification signals:
   - DICOM contrast agent tag (weight 0.25)
   - Series description keywords (weight 0.30)
   - Relative acquisition timing (weight 0.20)
   - HU histogram analysis (weight 0.25)

### Interpolation

After loading, click **Interpolate** to reconstruct isotropic volumes:

- Default target: 1.0 mm isotropic spacing along the Z-axis
- Uses RIFE v4.25 (IFNet_HDv3) neural network for slice interpolation
- For spacing ratios > 4x, uses Lanczos pre-upscaling followed by RIFE refinement
- Typical time: 30-60 seconds for a standard CT volume on GPU

### Segmentation

Click **Segment** to run automated kidney segmentation:

- **TotalSegmentator v2** (default): General-purpose organ segmentation
- **KiTS21 nnU-Net**: Specialized kidney and tumor segmentation
- Configure the model in `.env` via `PRISM_SEGMENTATION_MODEL`

### Mask Editing

After segmentation, you can refine tumor boundaries:

1. Draw an ROI on the 2D viewer to define a seed region
2. PRISM computes multi-dimensional feature vectors for each voxel (HU statistics, histogram, enhancement delta, edge gradient, GLCM texture)
3. Wavefront-based region growing extends the mask using cosine similarity against the seed features
4. Adjust `PRISM_MASK_SIMILARITY_THRESHOLD` (default 0.65) for more or less aggressive growing

### Registration

Click **Register** to align contrast phases to the noncontrast baseline:

The registration pipeline runs three sequential steps:
1. **Rigid** (6 DOF): Euler3D transform, corrects translation and rotation
2. **Affine** (12 DOF): Adds scaling and shearing
3. **B-spline deformable**: Cubic B-spline transform for local tissue deformation

After registration, PRISM automatically computes:
- **Digital subtraction**: Contrast minus noncontrast, isolating enhancement
- **Color overlay**: Arterial enhancement (red) and venous enhancement (blue) on grayscale anatomy

The **coarse-register / fine-apply** strategy (enabled by default) performs registration at 3.0 mm resolution for speed, then applies the transform to full-resolution volumes.

### Reconstruction

Generate 3D visualizations:

- **Volume rendering**: Direct volume rendering with configurable transfer function
- **Surface rendering**: Marching cubes mesh extraction with Laplacian smoothing
- **MIP**: Maximum intensity projection along configurable axis
- **Export formats**: NIFTI (.nii.gz), VTK (.vtk), STL (.stl), PNG screenshots

## API Usage

All pipeline operations are available via REST API for programmatic access.

### Load a Study

```bash
curl -X POST http://localhost:8090/api/study/load \
  -H "Content-Type: application/json" \
  -d '{"path": "/path/to/dicom/study"}'
```

### Run Pipeline Stages

```bash
# Interpolate
curl -X POST http://localhost:8090/api/study/{study_id}/interpolate

# Segment
curl -X POST http://localhost:8090/api/study/{study_id}/segment

# Register
curl -X POST http://localhost:8090/api/study/{study_id}/register

# Reconstruct
curl -X POST http://localhost:8090/api/study/{study_id}/reconstruct
```

### Get a 2D Slice

```bash
# PNG rendered slice
curl http://localhost:8090/api/study/{study_id}/slice?slice_idx=100&format=png -o slice.png

# Raw pixel data (JSON + base64 Int16)
curl http://localhost:8090/api/study/{study_id}/slice?slice_idx=100&format=raw
```

### Monitor Progress

Connect to the WebSocket endpoint for real-time progress:

```javascript
const ws = new WebSocket(`ws://localhost:8090/ws/progress/${jobId}`);
ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log(`${data.stage}: ${data.progress}%`);
};
```

### Export Results

```bash
curl -X POST http://localhost:8090/api/study/{study_id}/export \
  -H "Content-Type: application/json" \
  -d '{"format": "nifti"}'  # Options: nifti, vtk, stl, png
```

## Configuration Reference

All configuration is via environment variables in `.env`. Key parameters:

### Server

| Variable | Default | Description |
|----------|---------|-------------|
| `PRISM_HOST` | `127.0.0.1` | Bind address |
| `PRISM_PORT` | `8090` | Server port |
| `PRISM_LOG_LEVEL` | `INFO` | Logging level |
| `PRISM_AUTH_TOKEN` | (empty) | Optional auth token |

### Paths

| Variable | Default | Description |
|----------|---------|-------------|
| `PRISM_DATA_DIR` | `/mnt/prism_data` | Working data directory |
| `PRISM_MODEL_DIR` | `/mnt/prism_data/models` | Model weights directory |
| `PRISM_DICOM_ROOT_PATHS` | (none) | Comma-separated DICOM source paths |

### GPU

| Variable | Default | Description |
|----------|---------|-------------|
| `PRISM_GPU_DEVICE` | `0` | CUDA device index |
| `PRISM_GPU_MEMORY_FRACTION` | `0.9` | Max GPU memory fraction |
| `PRISM_FORCE_CPU` | `false` | Force CPU-only mode |

### Registration

| Variable | Default | Description |
|----------|---------|-------------|
| `PRISM_REG_METHOD` | `deformable` | Registration method |
| `PRISM_REG_BSPLINE_GRID_SPACING_MM` | `40.0` | B-spline control point spacing |
| `PRISM_REG_SAMPLING_PERCENTAGE` | `0.1` | Metric sampling fraction |
| `PRISM_REG_COARSE_SPACING_MM` | `3.0` | Coarse registration resolution |

### Digital Subtraction

| Variable | Default | Description |
|----------|---------|-------------|
| `PRISM_SUB_WINDOW_CENTER` | `40.0` | Grayscale window center (HU) |
| `PRISM_SUB_WINDOW_WIDTH` | `400.0` | Grayscale window width (HU) |
| `PRISM_SUB_ENHANCEMENT_WINDOW` | `200.0` | Max enhancement for color scaling (HU) |
| `PRISM_SUB_NOISE_THRESHOLD` | `40.0` | Noise suppression threshold (HU) |
| `PRISM_SUB_DEFAULT_MODE` | `dual` | Display mode: `arterial_only`, `venous_only`, `dual` |

See `.env.example` for the complete list.

## Digital Subtraction Modes

PRISM supports three subtraction display modes:

- **`arterial_only`**: Grayscale anatomy + red arterial enhancement overlay
- **`venous_only`**: Grayscale anatomy + blue venous enhancement overlay
- **`dual`** (default): Grayscale + red (arterial) + blue (venous); overlapping regions appear purple/magenta

The noise threshold (default 40 HU) suppresses low-amplitude misregistration artifacts. Higher thresholds (60-80 HU) improve specificity at the cost of sensitivity; lower thresholds (20 HU) detect subtle enhancement but include more noise.

## Data Format Notes

- **Volume arrays**: All volumes use (Z, Y, X) axis ordering internally
- **SimpleITK boundary**: SimpleITK uses (X, Y, Z); conversions happen automatically via `[::-1]` at the interface
- **HU values**: All internal processing uses Hounsfield Units. RIFE interpolation normalizes to [0, 1] from range [-1000, 2000] and denormalizes back
- **DICOM compatibility**: Supports standard DICOM directory structure with extension-less files (common in anonymized datasets)
