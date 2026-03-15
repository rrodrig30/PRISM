"""
FastAPI routes for PRISM web application.

Implements all REST API endpoints and web page rendering as specified in SDD Section 6.4.
Handles study loading, pipeline operations, and data serving.
"""

import asyncio
import base64
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from prism import __version__
from prism.core.config import config
from prism.core.exceptions import (
    RiteNowError,
    PipelineOrderError,
    DICOMLoadError,
)
from prism.core.logging import get_logger
from prism.core.pipeline import PipelineStage
from prism.db.models import PatientStudy, Phase
from prism.imaging.dicom_loader import DICOMLoader
from prism.imaging.interpolation import RIFEInterpolationEngine
from prism.imaging.segmentation import SegmentationEngine
from prism.imaging.mask_editor import SmartMaskEditor
from prism.imaging.registration import RegistrationEngine
from prism.imaging.subtraction import DigitalSubtractionEngine
from prism.utils.gpu_manager import GPUManager
from prism.utils.task_queue import TaskQueue
from prism.web.directory_browser import DirectoryBrowser
from prism.web.slice_server import SliceServer
from prism.web.scene_server import SceneServer
from prism.web.websocket import ProgressManager

logger = get_logger(__name__)

# Initialize router
router = APIRouter()

# Template rendering
templates = Jinja2Templates(directory="templates")

# In-memory study registry (study_id -> PatientStudy)
# In production, this would be backed by database with session management
study_registry: Dict[str, PatientStudy] = {}

# In-memory load job tracking for HTMX polling progress
# {job_id: {status, percent, message, study_path, study_id, error}}
_load_jobs: Dict[str, Dict[str, Any]] = {}

# In-memory interpolation job tracking for HTMX polling progress
# {job_id: {status, percent, message, study_id, phase_name, error}}
_interpolation_jobs: Dict[str, Dict[str, Any]] = {}

# In-memory segmentation job tracking for HTMX polling progress
# {job_id: {status, percent, message, study_id, model, error}}
_segmentation_jobs: Dict[str, Dict[str, Any]] = {}

# In-memory registration job tracking for HTMX polling progress
# {job_id: {status, percent, message, study_id, method, phase_name, error}}
_registration_jobs: Dict[str, Dict[str, Any]] = {}

# Shared service instances
directory_browser = DirectoryBrowser()
slice_server = SliceServer()
scene_server = SceneServer()
progress_manager = ProgressManager()
task_queue = TaskQueue()
gpu_manager = GPUManager()


# ============================================================================
# Request/Response Models
# ============================================================================


class LoadStudyRequest(BaseModel):
    """Request model for loading a DICOM study."""
    path: str = Field(..., description="Absolute path to DICOM study directory")


class InterpolateRequest(BaseModel):
    """Request model for interpolation operation."""
    target_spacing: Optional[float] = Field(
        None,
        description="Target isotropic spacing in mm (default from config)",
    )


class SegmentRequest(BaseModel):
    """Request model for segmentation operation."""
    model_name: str = Field(
        "totalsegmentator",
        description="Segmentation model to use",
    )


class EditMaskRequest(BaseModel):
    """Request model for smart mask editing."""
    roi_bounds: Dict[str, int] = Field(
        ...,
        description="ROI bounding box as {z_start, z_end, y_start, y_end, x_start, x_end}",
    )
    slice_index: int = Field(..., description="Slice index where ROI was drawn")
    phase: str = Field(..., description="Phase on which ROI was drawn (arterial/venous)")
    similarity_threshold: float = Field(
        0.65,
        ge=0.0,
        le=1.0,
        description="Feature similarity threshold for region growing",
    )


class RegisterRequest(BaseModel):
    """Request model for registration operation."""
    method: str = Field(
        "deformable",
        description="Registration method: rigid, affine, or deformable",
    )


class ReconstructRequest(BaseModel):
    """Request model for 3D reconstruction."""
    mode: str = Field(
        "volume",
        description="Rendering mode: volume, surface, or mip",
    )
    structures: List[int] = Field(
        default_factory=list,
        description="List of label IDs to include in reconstruction",
    )
    overlay: bool = Field(
        False,
        description="Include subtraction overlay in 3D visualization",
    )


class ExportRequest(BaseModel):
    """Request model for export operation."""
    format: str = Field(..., description="Export format: nifti, vtk, stl, or png")
    description: str = Field("", description="Optional description for export metadata")
    phase: Optional[str] = Field(None, description="Phase to export (if applicable)")
    structure: Optional[int] = Field(None, description="Structure label to export (if applicable)")


class UpdateSettingsRequest(BaseModel):
    """Request model for runtime settings update."""
    settings: Dict[str, Any] = Field(..., description="Settings dictionary")


# ============================================================================
# Helper Functions
# ============================================================================


def get_study(study_id: str) -> PatientStudy:
    """
    Retrieve a study from the registry.

    Args:
        study_id: Study identifier.

    Returns:
        PatientStudy object.

    Raises:
        HTTPException: If study not found.
    """
    if study_id not in study_registry:
        raise HTTPException(status_code=404, detail=f"Study not found: {study_id}")
    return study_registry[study_id]


def error_response(error: Exception, status_code: int = 500) -> JSONResponse:
    """
    Create standardized error response.

    Args:
        error: Exception that occurred.
        status_code: HTTP status code.

    Returns:
        JSONResponse with error details.
    """
    error_detail = {
        "error": error.__class__.__name__,
        "message": str(error),
        "context": getattr(error, "context", {}),
    }
    logger.error(f"Error: {error_detail}")
    return JSONResponse(status_code=status_code, content=error_detail)


def _htmx_error_response(
    request: Request, message: str, title: str = "Error"
) -> HTMLResponse:
    """
    Return an HTML error message suitable for HTMX swap.

    Args:
        request: FastAPI request.
        message: Error message to display.
        title: Error title.

    Returns:
        HTMLResponse with styled error HTML.
    """
    html = f"""
    <div class="controls-panel">
        <div class="error-banner" role="alert">
            <div class="error-banner-header">
                <svg class="error-icon" width="24" height="24" viewBox="0 0 24 24"
                     fill="none" stroke="currentColor" stroke-width="2">
                    <circle cx="12" cy="12" r="10"></circle>
                    <line x1="15" y1="9" x2="9" y2="15"></line>
                    <line x1="9" y1="9" x2="15" y2="15"></line>
                </svg>
                <h3>{title}</h3>
            </div>
            <p class="error-message">{message}</p>
            <button class="button button-secondary"
                    hx-get="/api/controls/load"
                    hx-target="#controls-panel"
                    hx-swap="innerHTML">
                Back to Browser
            </button>
        </div>
    </div>
    """
    return HTMLResponse(content=html, status_code=200)


def check_auth(request: Request) -> bool:
    """
    Check authentication token if configured.

    Args:
        request: FastAPI request object.

    Returns:
        True if authenticated or auth disabled.

    Raises:
        HTTPException: If authentication fails.
    """
    if config.AUTH_TOKEN is None:
        return True

    auth_header = request.headers.get("Authorization")
    if not auth_header:
        raise HTTPException(status_code=401, detail="Authorization header required")

    if not auth_header.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization format")

    token = auth_header.replace("Bearer ", "")
    if token != config.AUTH_TOKEN:
        raise HTTPException(status_code=401, detail="Invalid authentication token")

    return True


async def _background_load_study(job_id: str, study_path: Path) -> None:
    """
    Execute study loading in a background thread to avoid blocking the event loop.

    DICOMLoader.load_study() is declared async but performs blocking file I/O
    (pydicom.dcmread, SimpleITK volume loading). Running it directly via
    asyncio.create_task() would block the event loop and prevent HTMX polling
    responses. This function offloads the blocking work to a thread pool via
    asyncio.to_thread(), keeping the main event loop responsive for progress
    polling requests.

    Updates _load_jobs[job_id] with progress so the polling endpoint
    can serve live progress HTML to the frontend.

    Args:
        job_id: Unique load job identifier for progress tracking.
        study_path: Absolute path to DICOM study directory.
    """
    try:
        _load_jobs[job_id]["status"] = "loading"
        _load_jobs[job_id]["percent"] = 0
        _load_jobs[job_id]["message"] = "Initializing DICOM loader..."

        def _blocking_load():
            """Run DICOMLoader in a thread to avoid blocking the main event loop.

            DICOMLoader.load_study() is async (uses await for progress callback),
            so we create a dedicated event loop in this thread. The progress
            callback only writes to _load_jobs dict (thread-safe in CPython for
            simple dict assignments).
            """
            thread_loop = asyncio.new_event_loop()
            try:
                async def _load_async():
                    async def progress_cb(stage: str, percent: int, message: str):
                        _load_jobs[job_id]["percent"] = percent
                        _load_jobs[job_id]["message"] = message

                    loader = DICOMLoader()
                    return await loader.load_study(study_path, progress_cb)

                return thread_loop.run_until_complete(_load_async())
            finally:
                thread_loop.close()

        # Run blocking I/O in thread pool — main event loop stays responsive
        phases_dict = await asyncio.to_thread(_blocking_load)

        # Back on the main event loop — register study (non-blocking)
        first_phase_info = next(iter(phases_dict.values()))

        study_id = str(uuid4())
        study = PatientStudy(
            patient_id=first_phase_info.patient_id_tag or first_phase_info.series_uid[:16],
            patient_name=first_phase_info.patient_name or "Unknown",
            study_uid=first_phase_info.series_uid,
            study_date=first_phase_info.acquisition_time if first_phase_info.acquisition_time else 0,
            study_description=first_phase_info.description,
            phases=phases_dict,
            current_stage=PipelineStage.LOADED,
        )

        study_registry[study_id] = study
        _set_current_study_id(study_id)
        directory_browser.add_recent_folder(str(study_path))

        _load_jobs[job_id]["status"] = "complete"
        _load_jobs[job_id]["percent"] = 100
        _load_jobs[job_id]["message"] = "Study loaded successfully"
        _load_jobs[job_id]["study_id"] = study_id

        logger.info(f"Background load complete: {study_path} -> study_id={study_id}")

    except Exception as e:
        logger.exception(f"Background study loading failed: {study_path}")
        _load_jobs[job_id]["status"] = "error"
        _load_jobs[job_id]["percent"] = -1
        _load_jobs[job_id]["message"] = str(e)
        _load_jobs[job_id]["error"] = str(e)


async def _background_interpolate(
    job_id: str, study_id: str, target_spacing: float
) -> None:
    """
    Execute RIFE interpolation in a background thread to avoid blocking the event loop.

    RIFEInterpolationEngine.interpolate_volume() performs heavy PyTorch inference
    (GPU or CPU) that blocks the thread it runs on. This function offloads the
    work to a thread pool via asyncio.to_thread(), keeping the main event loop
    responsive for HTMX progress polling requests.

    Updates _interpolation_jobs[job_id] with per-phase progress so the polling
    endpoint can serve live progress HTML to the frontend.

    Args:
        job_id: Unique job identifier for progress tracking.
        study_id: Study to interpolate.
        target_spacing: Target isotropic spacing in mm.
    """
    try:
        study = study_registry[study_id]
        phases_to_process = [
            (phase, info)
            for phase, info in study.phases.items()
            if info.pixel_data is not None
        ]
        total_phases = len(phases_to_process)

        if total_phases == 0:
            _interpolation_jobs[job_id]["status"] = "error"
            _interpolation_jobs[job_id]["error"] = "No phases with pixel data"
            return

        _interpolation_jobs[job_id]["status"] = "running"
        _interpolation_jobs[job_id]["percent"] = 0
        _interpolation_jobs[job_id]["message"] = "Initializing RIFE model..."

        def _blocking_interpolate():
            """Run RIFE interpolation in a thread with a dedicated event loop.

            The interpolation engine is async (uses await for progress callback),
            so we create a dedicated event loop in this thread. Progress updates
            are written to _interpolation_jobs dict (thread-safe for simple dict
            assignments under CPython GIL).
            """
            thread_loop = asyncio.new_event_loop()
            try:
                async def _interp_async():
                    model_path = (
                        config.MODEL_DIR / "rife" / "train_log" / "flownet.pkl"
                    )
                    engine = RIFEInterpolationEngine(model_path)

                    results = {}
                    new_spacing = None

                    for idx, (phase, series_info) in enumerate(phases_to_process):
                        phase_name = phase.value
                        base_pct = int(idx / total_phases * 100)
                        phase_range = int(100 / total_phases)

                        _interpolation_jobs[job_id]["phase_name"] = phase_name
                        _interpolation_jobs[job_id]["message"] = (
                            f"Interpolating {phase_name} phase..."
                        )
                        _interpolation_jobs[job_id]["percent"] = base_pct

                        async def progress_cb(
                            stage: str, percent: int, message: str
                        ):
                            combined = base_pct + int(percent * phase_range / 100)
                            _interpolation_jobs[job_id]["percent"] = min(
                                combined, 99
                            )
                            _interpolation_jobs[job_id]["message"] = (
                                f"[{phase_name}] {message}"
                            )

                        interpolated, spacing = await engine.interpolate_volume(
                            series_info.pixel_data,
                            series_info.spacing,
                            target_spacing,
                            progress_cb,
                        )
                        results[phase] = interpolated
                        new_spacing = spacing

                    engine.clear_cache()

                    # Resample all phases to noncontrast reference grid
                    # so registration never encounters shape mismatches
                    nc_phase = Phase.NONCONTRAST
                    if nc_phase in results and len(results) > 1:
                        from scipy.ndimage import zoom as ndimage_zoom

                        ref_shape = results[nc_phase].shape
                        for phase, vol in results.items():
                            if phase == nc_phase:
                                continue
                            if vol.shape != ref_shape:
                                logger.warning(
                                    f"Phase {phase.value} shape {vol.shape} "
                                    f"differs from noncontrast {ref_shape}, "
                                    f"resampling to match"
                                )
                                _interpolation_jobs[job_id]["message"] = (
                                    f"Resampling {phase.value} to match "
                                    f"noncontrast grid..."
                                )
                                zoom_factors = tuple(
                                    ref_shape[i] / vol.shape[i]
                                    for i in range(3)
                                )
                                results[phase] = ndimage_zoom(
                                    vol, zoom_factors, order=1, mode='nearest'
                                ).astype(vol.dtype)
                                logger.info(
                                    f"Resampled {phase.value}: {vol.shape} "
                                    f"-> {results[phase].shape}"
                                )

                    return results, new_spacing

                return thread_loop.run_until_complete(_interp_async())
            finally:
                thread_loop.close()

        # Run blocking inference in thread pool — main event loop stays responsive
        results, new_spacing = await asyncio.to_thread(_blocking_interpolate)

        # Back on main event loop — update study state (non-blocking)
        for phase, interpolated in results.items():
            study.interpolated_phases[phase] = interpolated
        study.interpolated_spacing = new_spacing
        study.current_stage = PipelineStage.INTERPOLATED
        study.log_processing_event(
            "interpolate",
            PipelineStage.INTERPOLATED,
            True,
            0,
            parameters={"target_spacing": target_spacing},
        )

        _interpolation_jobs[job_id]["status"] = "complete"
        _interpolation_jobs[job_id]["percent"] = 100
        _interpolation_jobs[job_id]["message"] = "Interpolation complete"

        logger.info(
            f"Background interpolation complete: study_id={study_id}, "
            f"spacing={new_spacing}"
        )

    except Exception as e:
        logger.exception(f"Background interpolation failed: study_id={study_id}")
        _interpolation_jobs[job_id]["status"] = "error"
        _interpolation_jobs[job_id]["percent"] = -1
        _interpolation_jobs[job_id]["message"] = str(e)
        _interpolation_jobs[job_id]["error"] = str(e)


async def _background_segment(
    job_id: str, study_id: str, model_name: str
) -> None:
    """
    Execute segmentation in a background thread to avoid blocking the event loop.

    SegmentationEngine.segment() performs heavy GPU inference (TotalSegmentator
    or nnU-Net) that blocks the calling thread. This function offloads the work
    to a thread pool, keeping the main event loop responsive for progress polling.

    Args:
        job_id: Unique job identifier for progress tracking.
        study_id: Study to segment.
        model_name: Segmentation model ('totalsegmentator' or 'kits21').
    """
    try:
        study = study_registry[study_id]

        # Select best phase for segmentation
        phase_priority = [Phase.ARTERIAL, Phase.VENOUS, Phase.NONCONTRAST]
        seg_phase = None
        for phase in phase_priority:
            if phase in study.interpolated_phases:
                seg_phase = phase
                break
        if seg_phase is None:
            _segmentation_jobs[job_id]["status"] = "error"
            _segmentation_jobs[job_id]["error"] = "No interpolated phases available"
            return

        _segmentation_jobs[job_id]["status"] = "running"
        _segmentation_jobs[job_id]["percent"] = 5
        _segmentation_jobs[job_id]["message"] = (
            f"Loading {model_name} model for {seg_phase.value} phase..."
        )

        def _blocking_segment():
            """Run segmentation in a thread with a dedicated event loop."""
            thread_loop = asyncio.new_event_loop()
            try:
                async def _seg_async():
                    async def progress_cb(
                        stage: str, percent: int, message: str
                    ):
                        _segmentation_jobs[job_id]["percent"] = min(percent, 99)
                        _segmentation_jobs[job_id]["message"] = message

                    engine = SegmentationEngine(
                        model_dir=config.MODEL_DIR, device=None
                    )
                    volume = study.interpolated_phases[seg_phase]
                    spacing = study.interpolated_spacing
                    return await engine.segment(
                        volume, spacing, model_name, progress_cb
                    )

                return thread_loop.run_until_complete(_seg_async())
            finally:
                thread_loop.close()

        result = await asyncio.to_thread(_blocking_segment)

        study.segmentation = result
        study.current_stage = PipelineStage.SEGMENTED
        study.log_processing_event(
            "segment",
            PipelineStage.SEGMENTED,
            True,
            result.processing_time,
            parameters={"model": model_name},
        )

        _segmentation_jobs[job_id]["status"] = "complete"
        _segmentation_jobs[job_id]["percent"] = 100
        _segmentation_jobs[job_id]["message"] = "Segmentation complete"

        logger.info(
            f"Background segmentation complete: study_id={study_id}, "
            f"model={model_name}, labels={len(result.labels)}"
        )

    except Exception as e:
        logger.exception(f"Background segmentation failed: study_id={study_id}")
        _segmentation_jobs[job_id]["status"] = "error"
        _segmentation_jobs[job_id]["percent"] = -1
        _segmentation_jobs[job_id]["message"] = str(e)
        _segmentation_jobs[job_id]["error"] = str(e)


async def _background_register(
    job_id: str, study_id: str, method: str
) -> None:
    """
    Execute registration + subtraction in a background thread.

    RegistrationEngine.register_to_baseline() uses SimpleITK iterative
    registration (rigid/affine/B-spline) which blocks for 10-40+ seconds
    per phase. This function offloads the work to a thread pool.

    Args:
        job_id: Unique job identifier for progress tracking.
        study_id: Study to register.
        method: Registration method ('rigid', 'affine', 'deformable').
    """
    try:
        study = study_registry[study_id]

        nc = study.interpolated_phases.get(Phase.NONCONTRAST)
        if nc is None:
            _registration_jobs[job_id]["status"] = "error"
            _registration_jobs[job_id]["error"] = (
                "Noncontrast phase required for registration"
            )
            return

        nc_shape = nc.shape
        all_contrast = [
            p for p in [Phase.ARTERIAL, Phase.VENOUS]
            if p in study.interpolated_phases
        ]
        phases_to_register = [
            p for p in all_contrast
            if study.interpolated_phases[p].shape == nc_shape
        ]
        skipped = [p for p in all_contrast if p not in phases_to_register]
        if skipped:
            skip_msg = ", ".join(
                f"{p.value} {study.interpolated_phases[p].shape}"
                for p in skipped
            )
            logger.warning(
                f"Skipping phases due to shape mismatch with "
                f"noncontrast {nc_shape}: {skip_msg}"
            )
        _registration_jobs[job_id]["skipped_phases"] = [
            p.value for p in skipped
        ]

        total_phases = len(phases_to_register)
        if total_phases == 0:
            _registration_jobs[job_id]["status"] = "error"
            _registration_jobs[job_id]["error"] = (
                "No contrast phases to register — all phases have "
                "mismatched shapes with noncontrast baseline"
            )
            return

        _registration_jobs[job_id]["status"] = "running"
        _registration_jobs[job_id]["percent"] = 0
        _registration_jobs[job_id]["message"] = "Initializing registration..."

        # Coarse-register / fine-apply strategy:
        # If the interpolated spacing is finer than the configured coarse
        # registration resolution, downsample for registration (fast), then
        # apply the resulting transform to the full-resolution volumes (quality).
        fine_spacing = study.interpolated_spacing  # (Z, Y, X)
        coarse_mm = config.REG_COARSE_SPACING_MM
        use_coarse = fine_spacing[0] < coarse_mm * 0.9  # 10% tolerance

        if use_coarse:
            from scipy.ndimage import zoom as ndimage_zoom
            zoom_factors = tuple(
                fine_spacing[i] / coarse_mm for i in range(3)
            )
            coarse_spacing = (coarse_mm, coarse_mm, coarse_mm)
            nc_coarse = ndimage_zoom(nc, zoom_factors, order=1)
            logger.info(
                f"Coarse-register/fine-apply: "
                f"{fine_spacing[0]:.1f}mm → {coarse_mm:.1f}mm for "
                f"registration, shape {nc.shape} → {nc_coarse.shape}"
            )
        else:
            nc_coarse = nc
            coarse_spacing = fine_spacing

        def _blocking_register():
            """Run registration in a thread with a dedicated event loop."""
            thread_loop = asyncio.new_event_loop()
            try:
                async def _reg_async():
                    reg_engine = RegistrationEngine()
                    sub_engine = DigitalSubtractionEngine()

                    for idx, phase in enumerate(phases_to_register):
                        phase_name = phase.value
                        base_pct = int(idx / total_phases * 100)
                        phase_range = int(100 / total_phases)

                        _registration_jobs[job_id]["phase_name"] = phase_name
                        _registration_jobs[job_id]["message"] = (
                            f"Registering {phase_name} phase ({method})..."
                        )
                        _registration_jobs[job_id]["percent"] = base_pct

                        vol = study.interpolated_phases[phase]

                        # Downsample contrast phase if using coarse strategy
                        if use_coarse:
                            vol_reg = ndimage_zoom(vol, zoom_factors, order=1)
                        else:
                            vol_reg = vol

                        async def _reg_progress(**kwargs):
                            eng_pct = kwargs.get("percent", 0)
                            eng_msg = kwargs.get("message", "")
                            overall = base_pct + int(
                                phase_range * eng_pct / 100
                            )
                            _registration_jobs[job_id]["percent"] = overall
                            _registration_jobs[job_id]["message"] = (
                                f"{phase_name}: {eng_msg}"
                            )

                        registered_coarse, metrics = await reg_engine.register_to_baseline(
                            nc_coarse, vol_reg, coarse_spacing,
                            method=method,
                            progress_callback=_reg_progress,
                        )

                        if use_coarse and '_transform' in metrics:
                            # Apply the coarse-computed transform to the
                            # full-resolution volume for fine detail
                            _registration_jobs[job_id]["message"] = (
                                f"Applying transform to {phase_name} "
                                f"at {fine_spacing[0]:.1f}mm..."
                            )
                            registered = RegistrationEngine.apply_transform(
                                volume=vol,
                                volume_spacing=fine_spacing,
                                reference_shape=nc.shape,
                                reference_spacing=fine_spacing,
                                transform=metrics['_transform'],
                            )
                        else:
                            registered = registered_coarse

                        study.registered_phases[phase] = registered

                        _registration_jobs[job_id]["message"] = (
                            f"Computing {phase_name} subtraction..."
                        )
                        _registration_jobs[job_id]["percent"] = (
                            base_pct + int(phase_range * 0.8)
                        )

                        subtraction = sub_engine.compute_subtraction(
                            nc, registered
                        )
                        study.subtraction_maps[phase] = subtraction

                        # Free coarse intermediates
                        del registered_coarse
                        if use_coarse:
                            del vol_reg
                        gc.collect()

                return thread_loop.run_until_complete(_reg_async())
            finally:
                thread_loop.close()

        await asyncio.to_thread(_blocking_register)

        study.current_stage = PipelineStage.REGISTERED
        study.log_processing_event(
            "register",
            PipelineStage.REGISTERED,
            True,
            0,
            parameters={"method": method},
        )

        _registration_jobs[job_id]["status"] = "complete"
        _registration_jobs[job_id]["percent"] = 100
        _registration_jobs[job_id]["message"] = "Registration complete"

        logger.info(
            f"Background registration complete: study_id={study_id}, "
            f"method={method}"
        )

    except Exception as e:
        logger.exception(f"Background registration failed: study_id={study_id}")
        _registration_jobs[job_id]["status"] = "error"
        _registration_jobs[job_id]["percent"] = -1
        _registration_jobs[job_id]["message"] = str(e)
        _registration_jobs[job_id]["error"] = str(e)


# ============================================================================
# Web Page Routes
# ============================================================================


@router.get("/")
async def index(request: Request):
    """
    Render main application page.

    Returns Jinja2 template with initial context including configuration
    and pipeline state.
    """
    check_auth(request)

    # Check if there's a current study loaded
    study_id = _get_current_study_id()
    study = study_registry.get(study_id) if study_id else None

    # Build phase info for JavaScript
    phases_json = "[]"
    max_slice = 0
    selected_phase = "noncontrast"
    if study and study.phases:
        phases_list = list(study.phases.keys())
        phases_json = json.dumps([p.value for p in phases_list])
        if phases_list:
            selected_phase = phases_list[0].value
            max_slice = study.phases[phases_list[0]].slice_count

    context = {
        "request": request,
        "app_name": "PRISM",
        "version": __version__,
        "config": {
            "default_spacing": config.DEFAULT_SPACING,
            "interpolation_model": config.INTERPOLATION_MODEL,
            "segmentation_model": config.SEGMENTATION_MODEL,
            "gpu_device": config.GPU_DEVICE,
            "gpu_enabled": not config.FORCE_CPU,
        },
        "pipeline_stages": [stage.value for stage in PipelineStage],
        "pipeline_stage_value": study.current_stage.value if study else 0,
        "current_stage": study.current_stage.name.lower() if study else None,
        "study": study,
        "study_id": study_id,
        "max_slice": max_slice,
        "selected_phase": selected_phase,
        "phases_json": phases_json,
    }

    return templates.TemplateResponse("index.html", context)


# ============================================================================
# Directory Browsing API
# ============================================================================


@router.get("/api/browse")
async def browse_directory(
    request: Request,
    path: Optional[str] = Query(None, description="Directory path to browse"),
):
    """
    Server-side directory browser for DICOM study selection.

    Args:
        path: Optional directory path. If None, returns root paths.

    Returns:
        JSON with directory listing, DICOM counts, and navigation info.
    """
    check_auth(request)
    is_htmx = request.headers.get("HX-Request") == "true"

    try:
        if not path:
            # No path specified (None or empty string) — return root paths
            roots = directory_browser.get_root_paths()
            if is_htmx:
                default_path = roots[0] if roots else "/"
                try:
                    listing = directory_browser.list_directory(Path(default_path))
                    context = {
                        "request": request,
                        "current_path": listing.get("current_path", default_path),
                        "directories": listing.get("entries", []),
                        "parent_path": listing.get("parent_path", ""),
                        "scanning": False,
                        "recent_folders": directory_browser.get_recent_folders(),
                        "selected_path": "",
                        "has_dicom": False,
                    }
                except Exception:
                    context = {
                        "request": request,
                        "current_path": default_path,
                        "directories": [],
                        "parent_path": "",
                        "scanning": False,
                        "recent_folders": [],
                        "selected_path": "",
                        "has_dicom": False,
                    }
                return templates.TemplateResponse(
                    "partials/directory_browser.html", context
                )
            return JSONResponse({
                "roots": roots,
                "recent": directory_browser.get_recent_folders(),
            })

        listing = directory_browser.list_directory(Path(path))

        if is_htmx:
            current_has_dicom = listing.get("current_dir_has_dicom", False)
            context = {
                "request": request,
                "current_path": listing.get("current_path", path),
                "directories": listing.get("entries", []),
                "parent_path": listing.get("parent_path", ""),
                "scanning": False,
                "recent_folders": directory_browser.get_recent_folders(),
                "selected_path": path if current_has_dicom else "",
                "has_dicom": current_has_dicom,
                "current_dir_dicom_count": listing.get("current_dir_dicom_count", 0),
            }
            return templates.TemplateResponse(
                "partials/directory_browser.html", context
            )

        return JSONResponse(listing)

    except PermissionError as e:
        return error_response(e, status_code=403)
    except FileNotFoundError as e:
        return error_response(e, status_code=404)
    except NotADirectoryError as e:
        return error_response(e, status_code=400)
    except Exception as e:
        return error_response(e)


# ============================================================================
# Study Loading and Status API
# ============================================================================


@router.post("/api/study/load")
async def load_study(request: Request, body: LoadStudyRequest):
    """
    Load a DICOM study from directory path.

    Creates a new study in the registry and performs phase classification.
    Returns study metadata and assigned study_id for subsequent operations.
    """
    check_auth(request)

    try:
        study_path = Path(body.path)
        if not study_path.exists():
            raise DICOMLoadError(f"Path does not exist: {body.path}")

        if not study_path.is_dir():
            raise DICOMLoadError(f"Path is not a directory: {body.path}")

        is_htmx = request.headers.get("HX-Request") == "true"

        if is_htmx:
            # Start background loading — return progress bar immediately
            job_id = str(uuid4())
            _load_jobs[job_id] = {
                "status": "loading",
                "percent": 0,
                "message": "Initializing DICOM loader...",
                "study_path": str(study_path),
                "study_id": None,
                "error": None,
            }
            asyncio.create_task(_background_load_study(job_id, study_path))

            context = {
                "request": request,
                "job_id": job_id,
                "percent": 0,
                "message": "Initializing DICOM loader...",
                "study_path": str(study_path),
            }
            return templates.TemplateResponse(
                "components/load_progress.html", context
            )

        # Synchronous path for JSON API clients
        study_id = str(uuid4())

        async def progress_callback(stage: str, percent: int, message: str):
            await progress_manager.broadcast_progress(study_id, stage, percent, message)

        loader = DICOMLoader()
        phases_dict = await loader.load_study(study_path, progress_callback)

        first_phase_info = next(iter(phases_dict.values()))

        study = PatientStudy(
            patient_id=first_phase_info.patient_id_tag or first_phase_info.series_uid[:16],
            patient_name=first_phase_info.patient_name or "Unknown",
            study_uid=first_phase_info.series_uid,
            study_date=first_phase_info.acquisition_time if first_phase_info.acquisition_time else 0,
            study_description=first_phase_info.description,
            phases=phases_dict,
            current_stage=PipelineStage.LOADED,
        )

        study_registry[study_id] = study
        _set_current_study_id(study_id)
        directory_browser.add_recent_folder(str(study_path))

        # JSON response for API clients
        phases_info = {}
        for phase, series_info in phases_dict.items():
            phases_info[phase.value] = {
                "series_uid": series_info.series_uid,
                "description": series_info.description,
                "slice_count": series_info.slice_count,
                "spacing": series_info.spacing,
                "shape": series_info.get_volume_shape(),
                "confidence": series_info.phase_confidence,
            }

        return JSONResponse({
            "study_id": study_id,
            "patient_id": study.patient_id,
            "study_description": study.study_description,
            "phases": phases_info,
            "current_stage": study.current_stage.value,
            "message": "Study loaded successfully",
        })

    except DICOMLoadError as e:
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Load Failed")
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Failed to load study")
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Load Failed")
        return error_response(e)


@router.get("/api/study/load-progress/{job_id}")
async def get_load_progress(request: Request, job_id: str):
    """
    Poll endpoint for HTMX load progress.

    Returns self-replacing HTML that continues polling while loading,
    then returns final study controls HTML when complete.

    This implements the HTMX polling pattern: each response either
    continues polling (still loading) or delivers final content
    (load complete/error), which stops polling automatically because
    the final content has no hx-trigger.
    """
    check_auth(request)

    job = _load_jobs.get(job_id)
    if job is None:
        return _htmx_error_response(
            request, "Load job not found or expired", "Load Error"
        )

    if job["status"] == "loading":
        # Return updated progress bar HTML — continues polling
        context = {
            "request": request,
            "job_id": job_id,
            "percent": job["percent"],
            "message": job["message"],
            "study_path": job.get("study_path", ""),
        }
        return templates.TemplateResponse(
            "components/load_progress.html", context
        )

    elif job["status"] == "complete":
        # Return full controls_load.html with study data — stops polling
        study_id = job["study_id"]
        study = study_registry.get(study_id)
        if study is None:
            del _load_jobs[job_id]
            return _htmx_error_response(
                request, "Study data not found after load", "Load Error"
            )

        context = {
            "request": request,
            "study_id": study_id,
            "study": study,
            "current_stage": study.current_stage.name.lower(),
            "has_study": True,
            "config": {
                "default_spacing": config.DEFAULT_SPACING,
                "interpolation_model": config.INTERPOLATION_MODEL,
                "segmentation_model": config.SEGMENTATION_MODEL,
                "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
                "registration_method": config.REG_METHOD,
                "subtraction_mode": config.SUB_DEFAULT_MODE,
                "reconstruction_mode": config.RECON_DEFAULT_MODE,
            },
            "current_path": job.get("study_path", ""),
            "directories": [],
            "parent_path": "",
            "has_dicom": False,
            "selected_path": "",
            "current_dir_dicom_count": 0,
            "scanning": False,
            "recent_folders": directory_browser.get_recent_folders(),
        }
        response = templates.TemplateResponse(
            "partials/controls_load.html", context
        )
        # Build study metadata for viewer initialization
        phases_list = list(study.phases.keys())
        default_phase = phases_list[0] if phases_list else None
        default_slice_count = (
            study.phases[default_phase].slice_count if default_phase else 0
        )
        trigger_data = json.dumps({
            "pipelineUpdate": None,
            "studyLoaded": {
                "studyId": study_id,
                "phase": default_phase.value if default_phase else "",
                "maxSlice": default_slice_count,
                "phases": [p.value for p in phases_list],
            },
        })
        response.headers["HX-Trigger"] = trigger_data

        # Clean up job tracking
        del _load_jobs[job_id]
        return response

    else:
        # Error state — return error HTML, stops polling
        error_msg = job.get("error", "Unknown error during loading")
        del _load_jobs[job_id]
        return _htmx_error_response(request, error_msg, "Load Failed")


@router.get("/api/study/{study_id}/status")
async def get_study_status(request: Request, study_id: str):
    """
    Get current pipeline status and metadata for a study.

    Returns comprehensive study information including pipeline stage,
    available phases, processing log, and data availability.
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        # Build phase information
        phases_info = {}
        for phase in study.get_available_phases():
            series = study.phases[phase]
            phases_info[phase.value] = {
                "description": series.description,
                "slice_count": series.slice_count,
                "spacing": series.spacing,
                "shape": series.get_volume_shape(),
                "interpolated": phase in study.interpolated_phases,
                "registered": phase in study.registered_phases,
            }

        # Build data availability flags
        data_available = {
            "raw_phases": [p.value for p in study.phases.keys()],
            "interpolated": len(study.interpolated_phases) > 0,
            "segmentation": study.segmentation is not None,
            "edited_mask": study.edited_mask is not None,
            "registration": len(study.registered_phases) > 0,
            "subtraction": len(study.subtraction_maps) > 0,
        }

        return JSONResponse({
            "study_id": study_id,
            "patient_id": study.patient_id,
            "current_stage": study.current_stage.value,
            "phases": phases_info,
            "data_available": data_available,
            "processing_log": study.processing_log[-10:],  # Last 10 entries
            "interpolated_spacing": study.interpolated_spacing,
            "segmentation_labels": (
                list(study.segmentation.labels.values()) if study.segmentation else []
            ),
        })

    except HTTPException:
        raise
    except Exception as e:
        return error_response(e)


# ============================================================================
# Pipeline Operation APIs
# ============================================================================


@router.post("/api/study/{study_id}/interpolate")
async def interpolate_study(request: Request, study_id: str, body: InterpolateRequest):
    """
    Submit interpolation task for study.

    Returns job_id for progress tracking via WebSocket.
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        if study.current_stage < PipelineStage.LOADED:
            raise PipelineOrderError("Study must be loaded before interpolation")

        target_spacing = body.target_spacing or config.DEFAULT_SPACING

        # Create background task
        job_id = str(uuid4())

        async def interpolation_task():
            try:
                # Create progress callback
                async def progress_callback(stage: str, percent: int, message: str):
                    await progress_manager.broadcast_progress(job_id, stage, percent, message)

                # Initialize interpolation engine
                model_path = config.MODEL_DIR / "rife" / "train_log" / "flownet.pkl"
                device = f"cuda:{config.GPU_DEVICE}" if not config.FORCE_CPU else "cpu"
                engine = RIFEInterpolationEngine(model_path, device)

                # Interpolate each phase
                for phase, series_info in study.phases.items():
                    await progress_callback(
                        "interpolate",
                        0,
                        f"Starting interpolation for {phase.value}...",
                    )

                    interpolated, new_spacing = await engine.interpolate_volume(
                        series_info.pixel_data,
                        series_info.spacing,
                        target_spacing,
                        progress_callback,
                    )

                    study.interpolated_phases[phase] = interpolated
                    study.interpolated_spacing = new_spacing

                # Update pipeline stage
                study.advance_stage(PipelineStage.INTERPOLATED)
                study.log_processing_event(
                    operation="interpolate",
                    stage=PipelineStage.INTERPOLATED,
                    success=True,
                    duration_seconds=0,  # Would track actual duration
                    parameters={"target_spacing": target_spacing},
                )

                await progress_callback("interpolate", 100, "Interpolation complete")

                # Clear GPU cache
                gpu_manager.clear_cache()

            except Exception as e:
                logger.exception("Interpolation task failed")
                await progress_manager.broadcast_progress(
                    job_id, "interpolate", -1, f"Error: {str(e)}"
                )

        # Submit task
        task_queue.submit_task(job_id, interpolation_task)

        return JSONResponse({
            "job_id": job_id,
            "message": "Interpolation task submitted",
            "websocket_url": f"/ws/progress/{job_id}",
        })

    except (HTTPException, PipelineOrderError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        return error_response(e)


@router.post("/api/study/{study_id}/segment")
async def segment_study(request: Request, study_id: str, body: SegmentRequest):
    """
    Submit segmentation task for study.

    Runs automated kidney segmentation on interpolated volumes.
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        if study.current_stage < PipelineStage.INTERPOLATED:
            raise PipelineOrderError("Study must be interpolated before segmentation")

        # Create background task
        job_id = str(uuid4())

        async def segmentation_task():
            try:
                async def progress_callback(stage: str, percent: int, message: str):
                    await progress_manager.broadcast_progress(job_id, stage, percent, message)

                # Initialize segmentation engine
                device = f"cuda:{config.GPU_DEVICE}" if not config.FORCE_CPU else "cpu"
                engine = SegmentationEngine(config.MODEL_DIR, device)

                # Use first available interpolated phase for segmentation
                # (typically arterial or venous provides best contrast)
                phase_priority = [Phase.ARTERIAL, Phase.VENOUS, Phase.NONCONTRAST]
                segmentation_phase = None
                for phase in phase_priority:
                    if phase in study.interpolated_phases:
                        segmentation_phase = phase
                        break

                if segmentation_phase is None:
                    raise ValueError("No interpolated phases available for segmentation")

                volume = study.interpolated_phases[segmentation_phase]
                spacing = study.interpolated_spacing

                # Run segmentation
                result = await engine.segment(
                    volume, spacing, body.model_name, progress_callback
                )

                study.segmentation = result
                study.advance_stage(PipelineStage.SEGMENTED)
                study.log_processing_event(
                    operation="segment",
                    stage=PipelineStage.SEGMENTED,
                    success=True,
                    duration_seconds=result.processing_time,
                    parameters={"model": body.model_name},
                )

                await progress_callback("segment", 100, "Segmentation complete")

                # Clear GPU cache
                gpu_manager.clear_cache()

            except Exception as e:
                logger.exception("Segmentation task failed")
                await progress_manager.broadcast_progress(
                    job_id, "segment", -1, f"Error: {str(e)}"
                )

        # Submit task
        task_queue.submit_task(job_id, segmentation_task)

        return JSONResponse({
            "job_id": job_id,
            "message": "Segmentation task submitted",
            "websocket_url": f"/ws/progress/{job_id}",
        })

    except (HTTPException, PipelineOrderError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        return error_response(e)


@router.post("/api/study/{study_id}/edit-mask")
async def edit_mask(request: Request, study_id: str, body: EditMaskRequest):
    """
    Perform smart mask editing with ROI-guided region growing.

    Synchronous operation as it's relatively fast (<5 seconds typically).
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        if study.current_stage < PipelineStage.SEGMENTED:
            raise PipelineOrderError("Study must be segmented before mask editing")

        # Parse ROI bounds
        roi_bounds = (
            slice(body.roi_bounds["z_start"], body.roi_bounds["z_end"]),
            slice(body.roi_bounds["y_start"], body.roi_bounds["y_end"]),
            slice(body.roi_bounds["x_start"], body.roi_bounds["x_end"]),
        )

        # Get phase volume
        phase = Phase.from_string(body.phase)
        if phase not in study.interpolated_phases:
            raise ValueError(f"Phase not available: {body.phase}")

        contrast_volume = study.interpolated_phases[phase]
        noncontrast_volume = study.interpolated_phases.get(Phase.NONCONTRAST)

        # Initialize mask editor
        editor = SmartMaskEditor()

        # Compute ROI features
        features = editor.compute_roi_features(
            contrast_volume, roi_bounds, noncontrast_volume
        )

        # Create seed mask from ROI
        import numpy as np
        seed_mask = np.zeros_like(contrast_volume, dtype=np.int16)
        seed_mask[roi_bounds] = 1

        # Grow region
        tumor_mask = editor.grow_region(
            volume=contrast_volume,
            seed_mask=seed_mask,
            reference_features=features,
            existing_kidney_mask=study.segmentation.mask,
            similarity_threshold=body.similarity_threshold,
            noncontrast_volume=noncontrast_volume,
        )

        # Merge with kidney mask
        edited_mask = editor.merge_with_kidney_mask(
            study.segmentation.mask,
            tumor_mask,
            tumor_label=config.MASK_TUMOR_LABEL,
        )

        study.edited_mask = edited_mask
        study.advance_stage(PipelineStage.MASK_EDITED)
        study.log_processing_event(
            operation="edit_mask",
            stage=PipelineStage.MASK_EDITED,
            success=True,
            duration_seconds=0,
            parameters={
                "roi_bounds": body.roi_bounds,
                "phase": body.phase,
                "threshold": body.similarity_threshold,
            },
        )

        # Count tumor voxels
        import numpy as np
        tumor_voxel_count = int(np.sum(tumor_mask > 0))
        voxel_vol = (
            study.interpolated_spacing[0]
            * study.interpolated_spacing[1]
            * study.interpolated_spacing[2]
        )
        tumor_volume_mm3 = tumor_voxel_count * voxel_vol

        is_htmx = request.headers.get("HX-Request") == "true"
        if is_htmx:
            context = {
                "request": request,
                "study_id": study_id,
                "study": study,
                "current_stage": "mask_edited",
                "has_study": True,
                "config": {
                    "default_spacing": config.DEFAULT_SPACING,
                    "interpolation_model": config.INTERPOLATION_MODEL,
                    "segmentation_model": config.SEGMENTATION_MODEL,
                    "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
                    "registration_method": config.REG_METHOD,
                    "subtraction_mode": config.SUB_DEFAULT_MODE,
                    "reconstruction_mode": config.RECON_DEFAULT_MODE,
                },
                "analysis_phase": body.phase,
                "similarity_threshold": body.similarity_threshold,
                "grown_region": {
                    "voxels_added": tumor_voxel_count,
                    "iterations": 0,
                },
                "accepted_regions": [{
                    "id": 1,
                    "voxel_count": tumor_voxel_count,
                    "volume_ml": tumor_volume_mm3 / 1000.0,
                }],
            }
            response = templates.TemplateResponse(
                "partials/controls_edit.html", context
            )
            response.headers["HX-Trigger"] = "pipelineUpdate"
            return response

        return JSONResponse({
            "message": "Mask editing complete",
            "tumor_voxels_added": tumor_voxel_count,
            "tumor_volume_mm3": tumor_volume_mm3,
        })

    except (HTTPException, PipelineOrderError, ValueError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Mask editing failed")
        return error_response(e)


@router.post("/api/study/{study_id}/register")
async def register_study(request: Request, study_id: str, body: RegisterRequest):
    """
    Submit registration and digital subtraction task.

    Registers contrast phases to noncontrast baseline and computes
    enhancement maps.
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        if study.current_stage < PipelineStage.MASK_EDITED:
            raise PipelineOrderError("Study must have edited mask before registration")

        if Phase.NONCONTRAST not in study.interpolated_phases:
            raise ValueError("Noncontrast phase required for registration")

        # Create background task
        job_id = str(uuid4())

        async def registration_task():
            try:
                async def progress_callback(stage: str, percent: int, message: str):
                    await progress_manager.broadcast_progress(job_id, stage, percent, message)

                # Initialize engines
                reg_engine = RegistrationEngine()
                sub_engine = DigitalSubtractionEngine()

                noncontrast = study.interpolated_phases[Phase.NONCONTRAST]
                spacing = study.interpolated_spacing

                # Register each contrast phase
                contrast_phases = [Phase.ARTERIAL, Phase.VENOUS]
                for i, phase in enumerate(contrast_phases):
                    if phase not in study.interpolated_phases:
                        continue

                    await progress_callback(
                        "register",
                        int(50 * i / len(contrast_phases)),
                        f"Registering {phase.value} phase...",
                    )

                    contrast_volume = study.interpolated_phases[phase]
                    registered, metrics = await reg_engine.register_to_baseline(
                        noncontrast,
                        contrast_volume,
                        spacing,
                        body.method,
                        progress_callback,
                    )

                    study.registered_phases[phase] = registered

                    # Compute subtraction
                    subtraction = sub_engine.compute_subtraction(
                        noncontrast, registered
                    )
                    study.subtraction_maps[phase] = subtraction

                study.advance_stage(PipelineStage.REGISTERED)
                study.log_processing_event(
                    operation="register",
                    stage=PipelineStage.REGISTERED,
                    success=True,
                    duration_seconds=0,
                    parameters={"method": body.method},
                )

                await progress_callback("register", 100, "Registration complete")

            except Exception as e:
                logger.exception("Registration task failed")
                await progress_manager.broadcast_progress(
                    job_id, "register", -1, f"Error: {str(e)}"
                )

        # Submit task
        task_queue.submit_task(job_id, registration_task)

        return JSONResponse({
            "job_id": job_id,
            "message": "Registration task submitted",
            "websocket_url": f"/ws/progress/{job_id}",
        })

    except (HTTPException, PipelineOrderError, ValueError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        return error_response(e)


@router.post("/api/study/{study_id}/reconstruct")
async def reconstruct_study(
    request: Request, study_id: str, body: ReconstructRequest
):
    """
    Generate 3D reconstruction.

    Creates 3D visualization data for browser rendering.
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        if study.current_stage < PipelineStage.REGISTERED:
            raise PipelineOrderError("Study must be registered before reconstruction")

        # Generate scene data
        scene_data = scene_server.get_scene_data(
            study, body.mode, body.structures, body.overlay
        )

        study.advance_stage(PipelineStage.RECONSTRUCTED)
        study.log_processing_event(
            operation="reconstruct",
            stage=PipelineStage.RECONSTRUCTED,
            success=True,
            duration_seconds=0,
            parameters={"mode": body.mode, "overlay": body.overlay},
        )

        return JSONResponse(scene_data)

    except (HTTPException, PipelineOrderError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Reconstruction failed")
        return error_response(e)


@router.post("/api/study/{study_id}/export")
async def export_study(request: Request, study_id: str, body: ExportRequest):
    """
    Export study data or reconstructions.

    Saves volumes, masks, or 3D meshes to disk in specified format.
    """
    check_auth(request)

    try:
        study = get_study(study_id)
        from prism.reconstruction.exporter import Exporter

        export_dir = config.DATA_DIR / "studies" / study_id / "exports"
        export_dir.mkdir(parents=True, exist_ok=True)

        exporter = Exporter()
        export_path = None

        if body.format == "nifti":
            # Export volume or mask as NIFTI
            if body.phase:
                phase = Phase.from_string(body.phase)
                volume = study.interpolated_phases.get(phase)
                if volume is None:
                    raise ValueError(f"Phase not available: {body.phase}")

                # Create affine matrix from spacing
                affine = np.diag([
                    study.interpolated_spacing[2],
                    study.interpolated_spacing[1],
                    study.interpolated_spacing[0],
                    1.0
                ])

                export_path = export_dir / f"{phase.value}_volume.nii.gz"
                exporter.export_nifti(
                    volume,
                    study.interpolated_spacing,
                    affine,
                    export_path,
                    description=body.description or f"{phase.value}_volume",
                )
            elif body.structure is not None:
                if study.edited_mask is not None:
                    affine = np.diag([
                        study.interpolated_spacing[2],
                        study.interpolated_spacing[1],
                        study.interpolated_spacing[0],
                        1.0
                    ])

                    export_path = export_dir / "edited_mask.nii.gz"
                    exporter.export_nifti(
                        study.edited_mask,
                        study.interpolated_spacing,
                        affine,
                        export_path,
                        description=body.description or "edited_mask",
                    )
                else:
                    raise ValueError("No edited mask available")

        elif body.format == "vtk":
            # Export VTK mesh — extract surface from mask then export
            if study.segmentation is None:
                raise ValueError("No segmentation available for mesh export")

            mask = study.edited_mask if study.edited_mask is not None else study.segmentation.mask
            structure_id = body.structure if body.structure else 1

            from prism.reconstruction.surface_renderer import SurfaceRenderer
            surface_renderer = SurfaceRenderer(offscreen=True)
            mesh = surface_renderer.extract_surface(
                volume=mask,
                spacing=study.interpolated_spacing,
                threshold=0.5,
                label_value=structure_id,
            )
            mesh = surface_renderer.smooth_surface(mesh)

            export_path = export_dir / f"structure_{structure_id}.vtk"
            exporter.export_vtk(mesh, export_path)

        elif body.format == "stl":
            # Export STL mesh — extract surface from mask then export
            if study.segmentation is None:
                raise ValueError("No segmentation available for mesh export")

            mask = study.edited_mask if study.edited_mask is not None else study.segmentation.mask
            structure_id = body.structure if body.structure else 1

            from prism.reconstruction.surface_renderer import SurfaceRenderer
            surface_renderer = SurfaceRenderer(offscreen=True)
            mesh = surface_renderer.extract_surface(
                volume=mask,
                spacing=study.interpolated_spacing,
                threshold=0.5,
                label_value=structure_id,
            )
            mesh = surface_renderer.smooth_surface(mesh)

            export_path = export_dir / f"structure_{structure_id}.stl"
            exporter.export_stl(mesh, export_path)

        elif body.format == "png":
            # Export PNG snapshot — render 3D view of segmented structures
            if study.segmentation is None:
                raise ValueError("No segmentation available for PNG snapshot")

            mask = study.edited_mask if study.edited_mask is not None else study.segmentation.mask

            from prism.reconstruction.surface_renderer import SurfaceRenderer
            surface_renderer = SurfaceRenderer(offscreen=True)

            # Render all segmented structures as a multi-label surface image
            labels = study.segmentation.labels
            colors = {
                label_id: (0.8, 0.2, 0.2) if "tumor" in name.lower()
                else (0.7, 0.5, 0.3) if "kidney" in name.lower()
                else (0.6, 0.6, 0.8)
                for label_id, name in labels.items()
            }
            image_array = surface_renderer.render_multi_label(
                volume=mask,
                spacing=study.interpolated_spacing,
                labels_dict=labels,
                colors_dict=colors,
                smooth=True,
            )

            # Drop alpha channel for PNG export (RGBA -> RGB)
            if image_array.shape[-1] == 4:
                image_array = image_array[:, :, :3]

            export_path = export_dir / "snapshot.png"
            exporter.export_png(image_array, export_path)

        else:
            raise ValueError(f"Unsupported export format: {body.format}")

        return JSONResponse({
            "message": "Export successful",
            "file_path": str(export_path),
            "format": body.format,
        })

    except (HTTPException, ValueError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Export failed")
        return error_response(e)


# ============================================================================
# Data Serving APIs
# ============================================================================


@router.get("/api/study/{study_id}/slice")
async def get_slice_image(
    request: Request,
    study_id: str,
    phase: str = Query(..., description="Phase name"),
    index: int = Query(..., description="Slice index"),
    overlay: Optional[str] = Query(None, description="Overlay mode"),
    window_center: float = Query(40.0),
    window_width: float = Query(400.0),
    format: str = Query("raw", description="Response format: 'raw' (JSON+base64) or 'png'"),
):
    """
    Serve 2D slice image data.

    When format=raw (default): Returns JSON with base64-encoded Int16 raw pixel data
    for Cornerstone.js rendering with client-side window/level and HU queries.

    When format=png: Returns pre-rendered PNG image with server-side window/level.
    """
    check_auth(request)

    try:
        study = get_study(study_id)
        phase_enum = Phase.from_string(phase)

        if format == "raw":
            # Return raw Int16 pixel data for Cornerstone
            volume = study.get_phase_volume(phase_enum, use_interpolated=True)
            if volume is None:
                volume = study.get_phase_volume(phase_enum, use_interpolated=False)
            if volume is None:
                raise ValueError(f"Phase not available: {phase}")
            if not 0 <= index < volume.shape[0]:
                raise ValueError(
                    f"Slice index {index} out of range [0, {volume.shape[0]})"
                )
            slice_2d = volume[index, :, :].astype(np.int16)
            height, width = slice_2d.shape

            # Get pixel spacing from series info
            pixel_spacing = 1.0
            if phase_enum in study.phases:
                spacing = study.phases[phase_enum].spacing
                if spacing and len(spacing) >= 3:
                    pixel_spacing = spacing[1]  # Y spacing (row spacing)

            # Base64-encode the raw Int16 bytes
            image_b64 = base64.b64encode(slice_2d.tobytes()).decode("ascii")

            return JSONResponse({
                "image_data": image_b64,
                "width": width,
                "height": height,
                "window_center": window_center,
                "window_width": window_width,
                "pixel_spacing": pixel_spacing,
                "slice_index": index,
                "total_slices": volume.shape[0],
                "phase": phase,
            })
        else:
            # Return rendered PNG
            png_bytes = slice_server.get_slice(
                study, phase_enum, index, window_center, window_width, overlay
            )
            return Response(content=png_bytes, media_type="image/png")

    except (HTTPException, ValueError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        return error_response(e)


@router.get("/api/study/{study_id}/3d")
async def get_3d_scene(
    request: Request,
    study_id: str,
    mode: str = Query("volume", description="Rendering mode"),
    structures: str = Query("", description="Comma-separated structure IDs"),
    overlay: bool = Query(False),
):
    """
    Serve 3D scene data for VTK.js viewer.

    Returns mesh/volume data as JSON.
    """
    check_auth(request)

    try:
        study = get_study(study_id)

        structure_list = (
            [int(s) for s in structures.split(",") if s] if structures else []
        )

        scene_data = scene_server.get_scene_data(study, mode, structure_list, overlay)

        return JSONResponse(scene_data)

    except (HTTPException, ValueError) as e:
        return error_response(e, status_code=400)
    except Exception as e:
        return error_response(e)


# ============================================================================
# System Status APIs
# ============================================================================


@router.get("/api/gpu/status")
async def get_gpu_status(request: Request):
    """
    Get current GPU utilization and memory status.

    Returns GPU metrics for status display.
    """
    check_auth(request)

    try:
        status = gpu_manager.get_status()

        if request.headers.get("HX-Request") == "true":
            vram_used = status.get("nvml_used_memory_gb", status.get("allocated_memory_gb", 0))
            vram_total = status.get("nvml_total_memory_gb", status.get("total_memory_gb", 0))
            vram_percent = (vram_used / vram_total * 100) if vram_total > 0 else 0
            context = {
                "request": request,
                "gpu_available": status.get("cuda_available", False),
                "gpu_name": status.get("device_name", "CPU"),
                "vram_used": vram_used,
                "vram_total": vram_total,
                "vram_percent": vram_percent,
                "utilization": status.get("utilization_percent", 0),
                "temperature": status.get("temperature_c", 0),
            }
            return templates.TemplateResponse(
                "components/gpu_status.html", context
            )

        return JSONResponse(status)

    except Exception as e:
        return error_response(e)


@router.get("/api/settings")
async def get_settings(request: Request):
    """
    Get current configuration settings.

    Returns user-configurable settings for GUI controls.
    """
    check_auth(request)

    settings = {
        "default_spacing": config.DEFAULT_SPACING,
        "interpolation_model": config.INTERPOLATION_MODEL,
        "segmentation_model": config.SEGMENTATION_MODEL,
        "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
        "registration_method": config.REG_METHOD,
        "subtraction_mode": config.SUB_DEFAULT_MODE,
        "reconstruction_mode": config.RECON_DEFAULT_MODE,
        "gpu_device": config.GPU_DEVICE,
        "force_cpu": config.FORCE_CPU,
    }

    return JSONResponse(settings)


@router.post("/api/settings")
async def update_settings(request: Request, body: UpdateSettingsRequest):
    """
    Update runtime configuration settings.

    Allows dynamic adjustment of parameters without restart.
    Note: Some settings require restart to take effect.
    """
    check_auth(request)

    try:
        # Update config attributes dynamically
        updated_keys = []
        for key, value in body.settings.items():
            config_key = key.upper()
            if hasattr(config, config_key):
                setattr(config, config_key, value)
                updated_keys.append(key)

        return JSONResponse({
            "message": "Settings updated",
            "updated": updated_keys,
        })

    except Exception as e:
        return error_response(e)


# ============================================================================
# HTMX Partial Routes — serve HTML partials for dynamic control panel
# ============================================================================

# Track current active study for session-based HTMX operations
_current_study_id: Optional[str] = None


def _get_current_study_id() -> Optional[str]:
    """Get the ID of the currently active study."""
    global _current_study_id
    return _current_study_id


def _set_current_study_id(study_id: Optional[str]) -> None:
    """Set the currently active study."""
    global _current_study_id
    _current_study_id = study_id


@router.get("/api/pipeline/sidebar")
async def get_pipeline_sidebar(request: Request):
    """Serve the pipeline sidebar HTML partial."""
    check_auth(request)

    study_id = _get_current_study_id()
    study = study_registry.get(study_id) if study_id else None

    context = {
        "request": request,
        "study_id": study_id,
        "current_stage": study.current_stage.name.lower() if study else "empty",
        "pipeline_stage_value": study.current_stage.value if study else 0,
        "has_study": study is not None,
        "study": study,
    }
    return templates.TemplateResponse("partials/pipeline_sidebar.html", context)


@router.get("/api/controls/{stage}")
async def get_controls_panel(request: Request, stage: str):
    """Serve the control panel HTML partial for the given pipeline stage."""
    check_auth(request)

    study_id = _get_current_study_id()
    study = study_registry.get(study_id) if study_id else None

    template_map = {
        "load": "partials/controls_load.html",
        "interpolate": "partials/controls_interpolate.html",
        "segment": "partials/controls_segment.html",
        "edit": "partials/controls_edit.html",
        "register": "partials/controls_register.html",
        "reconstruct": "partials/controls_reconstruct.html",
    }

    template_name = template_map.get(stage, "partials/controls_load.html")

    context = {
        "request": request,
        "study_id": study_id,
        "study": study,
        "current_stage": study.current_stage.name.lower() if study else "empty",
        "has_study": study is not None,
        "config": {
            "default_spacing": config.DEFAULT_SPACING,
            "interpolation_model": config.INTERPOLATION_MODEL,
            "segmentation_model": config.SEGMENTATION_MODEL,
            "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
            "registration_method": config.REG_METHOD,
            "subtraction_mode": config.SUB_DEFAULT_MODE,
            "reconstruction_mode": config.RECON_DEFAULT_MODE,
        },
    }

    # Add stage-specific context
    if stage == "load":
        # Directory browser defaults for initial render
        root_paths = directory_browser.get_root_paths()
        default_path = root_paths[0] if root_paths else "/"
        try:
            listing = directory_browser.list_directory(Path(default_path))
            current_has_dicom = listing.get("current_dir_has_dicom", False)
            context["current_path"] = listing.get("current_path", default_path)
            context["directories"] = listing.get("entries", [])
            context["parent_path"] = listing.get("parent_path", "")
            context["has_dicom"] = current_has_dicom
            context["selected_path"] = default_path if current_has_dicom else ""
            context["current_dir_dicom_count"] = listing.get("current_dir_dicom_count", 0)
        except Exception:
            context["current_path"] = default_path
            context["directories"] = []
            context["parent_path"] = ""
            context["has_dicom"] = False
            context["selected_path"] = ""
            context["current_dir_dicom_count"] = 0
        context["scanning"] = False
        context["recent_folders"] = []

    if study:
        if stage == "load":
            phases_info = {}
            for phase, series_info in study.phases.items():
                phases_info[phase.value] = {
                    "description": series_info.description,
                    "slice_count": series_info.slice_count,
                    "spacing": series_info.spacing,
                    "confidence": series_info.phase_confidence,
                }
            context["phases"] = phases_info

        elif stage == "interpolate":
            # Provide spacing info from first available phase
            first_phase = next(iter(study.phases.values()), None)
            if first_phase:
                context["current_spacing"] = first_phase.spacing
                context["volume_dimensions"] = first_phase.get_volume_shape()
            context["target_spacing"] = config.DEFAULT_SPACING
            context["gpu_available"] = gpu_manager.is_cuda_available()
            context["processing"] = False
            if study.interpolated_spacing:
                context["interpolated_spacing"] = study.interpolated_spacing
                first_interp = next(iter(study.interpolated_phases.values()), None)
                if first_interp is not None:
                    context["interpolated_dimensions"] = list(first_interp.shape)
                context["processing_time"] = 0
                context["phases_processed"] = [
                    p.value for p in study.interpolated_phases.keys()
                ]

        elif stage == "segment" and study.segmentation:
            context["labels"] = study.segmentation.labels

        elif stage == "register":
            context["processing"] = False
            context["registration_method"] = config.REG_METHOD
            if study.registered_phases:
                registration_results = {}
                for phase in [Phase.ARTERIAL, Phase.VENOUS]:
                    if phase in study.registered_phases:
                        registration_results[phase.value] = {
                            "method": config.REG_METHOD,
                            "time": 0,
                        }
                context["registration_complete"] = True
                context["registration_results"] = registration_results
                # No skipped phases info available from persisted state,
                # so default to empty (phases that were skipped wouldn't
                # be in registered_phases anyway)
                context["skipped_phases"] = []
                context["subtraction_complete"] = (
                    len(study.subtraction_maps) > 0
                )

        elif stage == "reconstruct" and study.segmentation:
            context["labels"] = study.segmentation.labels

    return templates.TemplateResponse(template_name, context)


# ============================================================================
# Session-aware study operation routes (study_id from body, not URL)
# These match the URL patterns used by HTMX templates.
# ============================================================================


class StudyOpRequest(BaseModel):
    """Generic request model for study operations that include study_id."""
    study_id: Optional[str] = Field(None, description="Study identifier")


class InterpolateOpRequest(StudyOpRequest):
    """Request for interpolation from HTMX."""
    target_spacing: Optional[float] = None


class SegmentOpRequest(StudyOpRequest):
    """Request for segmentation from HTMX."""
    model: str = "totalsegmentator"


class RegisterOpRequest(StudyOpRequest):
    """Request for registration from HTMX."""
    method: str = "deformable"


class ExportOpRequest(StudyOpRequest):
    """Request for export from HTMX."""
    format: str = "nifti"
    phase: Optional[str] = None
    structure: Optional[int] = None
    description: str = ""


class ROIOpRequest(StudyOpRequest):
    """Request for ROI operations from HTMX."""
    roi_bounds: Optional[Dict[str, int]] = None
    slice_index: int = 0
    phase: str = "arterial"
    similarity_threshold: float = 0.65


class OverridePhaseRequest(StudyOpRequest):
    """Request for phase override."""
    series_uid: str = ""
    new_phase: str = ""


def _resolve_study_id(body_study_id: Optional[str]) -> str:
    """Resolve study ID from body or current session."""
    sid = body_study_id or _get_current_study_id()
    if not sid or sid not in study_registry:
        raise HTTPException(status_code=404, detail="No active study")
    return sid


@router.post("/api/study/interpolate")
async def htmx_interpolate(request: Request, body: InterpolateOpRequest):
    """
    HTMX-compatible interpolation endpoint.

    Returns progress HTML immediately and runs RIFE inference in background.
    The returned HTML self-polls /api/study/interpolation-progress/{job_id}
    every second for live progress updates.
    """
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.current_stage < PipelineStage.LOADED:
            raise PipelineOrderError("Study must be loaded before interpolation")

        target = body.target_spacing or config.DEFAULT_SPACING

        # Create job tracker and start background interpolation
        job_id = str(uuid4())
        _interpolation_jobs[job_id] = {
            "status": "starting",
            "percent": 0,
            "message": "Initializing RIFE model...",
            "study_id": study_id,
            "target_spacing": target,
            "phase_name": "",
            "error": None,
        }

        asyncio.create_task(_background_interpolate(job_id, study_id, target))

        is_htmx = request.headers.get("HX-Request") == "true"
        if is_htmx:
            # Get spacing info for progress display
            first_phase = next(iter(study.phases.values()), None)
            current_spacing = first_phase.spacing if first_phase else (0, 0, 0)
            phases_list = [p.value for p in study.phases.keys()]

            context = {
                "request": request,
                "job_id": job_id,
                "study_id": study_id,
                "target_spacing": target,
                "current_spacing": current_spacing,
                "phases_list": phases_list,
                "percent": 0,
                "message": "Initializing RIFE model...",
            }
            return templates.TemplateResponse(
                "components/interpolation_progress.html", context
            )

        return JSONResponse({
            "job_id": job_id,
            "message": "Interpolation started",
            "study_id": study_id,
        })

    except (HTTPException, PipelineOrderError) as e:
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Interpolation Failed")
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Interpolation failed")
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Interpolation Failed")
        return error_response(e)


@router.get("/api/study/interpolation-progress/{job_id}")
async def get_interpolation_progress(request: Request, job_id: str):
    """
    HTMX polling endpoint for interpolation progress.

    Returns progress HTML while running, or completed controls template
    when interpolation finishes. The response without hx-trigger="every 1s"
    stops the polling cycle.
    """
    check_auth(request)

    job = _interpolation_jobs.get(job_id)
    if not job:
        return _htmx_error_response(request, "Interpolation job not found", "Error")

    if job["status"] in ("starting", "running"):
        context = {
            "request": request,
            "job_id": job_id,
            "study_id": job["study_id"],
            "target_spacing": job.get("target_spacing", 1.0),
            "current_spacing": (0, 0, 0),
            "phases_list": [],
            "percent": job["percent"],
            "message": job["message"],
        }
        # Fill in spacing info from study if available
        study = study_registry.get(job["study_id"])
        if study:
            first_phase = next(iter(study.phases.values()), None)
            if first_phase:
                context["current_spacing"] = first_phase.spacing
            context["phases_list"] = [p.value for p in study.phases.keys()]

        return templates.TemplateResponse(
            "components/interpolation_progress.html", context
        )

    if job["status"] == "complete":
        # Render completed controls template — no hx-trigger stops polling
        study_id = job["study_id"]
        study = study_registry.get(study_id)
        if not study:
            del _interpolation_jobs[job_id]
            return _htmx_error_response(
                request, "Study not found after interpolation", "Error"
            )

        first_phase = next(iter(study.phases.values()), None)
        first_interp = next(iter(study.interpolated_phases.values()), None)

        context = {
            "request": request,
            "study_id": study_id,
            "study": study,
            "current_stage": "interpolated",
            "has_study": True,
            "config": {
                "default_spacing": config.DEFAULT_SPACING,
                "interpolation_model": config.INTERPOLATION_MODEL,
                "segmentation_model": config.SEGMENTATION_MODEL,
                "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
                "registration_method": config.REG_METHOD,
                "subtraction_mode": config.SUB_DEFAULT_MODE,
                "reconstruction_mode": config.RECON_DEFAULT_MODE,
            },
            "target_spacing": job.get("target_spacing", config.DEFAULT_SPACING),
            "current_spacing": first_phase.spacing if first_phase else None,
            "volume_dimensions": (
                first_phase.get_volume_shape() if first_phase else None
            ),
            "gpu_available": gpu_manager.is_cuda_available(),
            "processing": False,
            "interpolated_spacing": study.interpolated_spacing,
            "interpolated_dimensions": (
                list(first_interp.shape) if first_interp is not None else None
            ),
            "processing_time": 0,
            "phases_processed": [
                p.value for p in study.interpolated_phases.keys()
            ],
        }
        response = templates.TemplateResponse(
            "partials/controls_interpolate.html", context
        )
        response.headers["HX-Trigger"] = "pipelineUpdate"
        del _interpolation_jobs[job_id]
        return response

    # Error state
    error_msg = job.get("error", "Unknown error during interpolation")
    del _interpolation_jobs[job_id]
    return _htmx_error_response(request, error_msg, "Interpolation Failed")


@router.post("/api/study/segment")
async def htmx_segment(request: Request, body: SegmentOpRequest):
    """
    HTMX-compatible segmentation endpoint.

    Returns progress HTML immediately and runs inference in background.
    The returned HTML self-polls /api/study/segmentation-progress/{job_id}.
    """
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.current_stage < PipelineStage.INTERPOLATED:
            raise PipelineOrderError("Study must be interpolated before segmentation")

        model_name = body.model or config.SEGMENTATION_MODEL

        job_id = str(uuid4())
        _segmentation_jobs[job_id] = {
            "status": "starting",
            "percent": 0,
            "message": f"Initializing {model_name} model...",
            "study_id": study_id,
            "model": model_name,
            "error": None,
        }

        asyncio.create_task(_background_segment(job_id, study_id, model_name))

        is_htmx = request.headers.get("HX-Request") == "true"
        if is_htmx:
            context = {
                "request": request,
                "job_id": job_id,
                "study_id": study_id,
                "model_name": model_name,
                "percent": 0,
                "message": f"Initializing {model_name} model...",
            }
            return templates.TemplateResponse(
                "components/segmentation_progress.html", context
            )

        return JSONResponse({
            "job_id": job_id,
            "message": "Segmentation started",
            "study_id": study_id,
        })

    except (HTTPException, PipelineOrderError) as e:
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Segmentation Failed")
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Segmentation failed")
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Segmentation Failed")
        return error_response(e)


@router.get("/api/study/segmentation-progress/{job_id}")
async def get_segmentation_progress(request: Request, job_id: str):
    """
    HTMX polling endpoint for segmentation progress.

    Returns progress HTML while running, or completed controls template
    when segmentation finishes.
    """
    check_auth(request)

    job = _segmentation_jobs.get(job_id)
    if not job:
        return _htmx_error_response(
            request, "Segmentation job not found", "Error"
        )

    if job["status"] in ("starting", "running"):
        context = {
            "request": request,
            "job_id": job_id,
            "study_id": job["study_id"],
            "model_name": job.get("model", ""),
            "percent": job["percent"],
            "message": job["message"],
        }
        return templates.TemplateResponse(
            "components/segmentation_progress.html", context
        )

    if job["status"] == "complete":
        study_id = job["study_id"]
        study = study_registry.get(study_id)
        if not study or not study.segmentation:
            del _segmentation_jobs[job_id]
            return _htmx_error_response(
                request, "Study not found after segmentation", "Error"
            )

        # Compute per-label voxel counts and volumes
        seg = study.segmentation
        voxel_counts = {}
        volumes_ml = {}
        spacing = study.interpolated_spacing or (1.0, 1.0, 1.0)
        voxel_vol_mm3 = spacing[0] * spacing[1] * spacing[2]
        for label_id in seg.labels:
            count = int(np.sum(seg.mask == label_id))
            voxel_counts[label_id] = count
            volumes_ml[label_id] = round(count * voxel_vol_mm3 / 1000.0, 1)

        # Label colors for visualization
        label_colors = {
            1: '#e74c3c', 2: '#3498db', 3: '#e67e22', 4: '#f39c12',
            5: '#9b59b6', 6: '#8e44ad', 7: '#c0392b', 8: '#2980b9',
        }

        context = {
            "request": request,
            "study_id": study_id,
            "study": study,
            "current_stage": "segmented",
            "has_study": True,
            "config": {
                "default_spacing": config.DEFAULT_SPACING,
                "interpolation_model": config.INTERPOLATION_MODEL,
                "segmentation_model": config.SEGMENTATION_MODEL,
                "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
                "registration_method": config.REG_METHOD,
                "subtraction_mode": config.SUB_DEFAULT_MODE,
                "reconstruction_mode": config.RECON_DEFAULT_MODE,
            },
            "selected_model": job.get("model", ""),
            "processing": False,
            "segmentation_result": seg,
            "labels": seg.labels,
            "voxel_counts": voxel_counts,
            "volumes_ml": volumes_ml,
            "label_colors": label_colors,
        }
        response = templates.TemplateResponse(
            "partials/controls_segment.html", context
        )
        response.headers["HX-Trigger"] = "pipelineUpdate"
        del _segmentation_jobs[job_id]
        return response

    error_msg = job.get("error", "Unknown error during segmentation")
    del _segmentation_jobs[job_id]
    return _htmx_error_response(request, error_msg, "Segmentation Failed")


@router.post("/api/study/register")
async def htmx_register(request: Request, body: RegisterOpRequest):
    """
    HTMX-compatible registration endpoint.

    Returns progress HTML immediately and runs registration + subtraction
    in background. The returned HTML self-polls
    /api/study/registration-progress/{job_id}.
    """
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.current_stage < PipelineStage.MASK_EDITED:
            raise PipelineOrderError(
                "Study must have edited mask before registration"
            )

        method = body.method or config.REG_METHOD

        job_id = str(uuid4())
        _registration_jobs[job_id] = {
            "status": "starting",
            "percent": 0,
            "message": f"Initializing {method} registration...",
            "study_id": study_id,
            "method": method,
            "phase_name": "",
            "error": None,
        }

        asyncio.create_task(_background_register(job_id, study_id, method))

        is_htmx = request.headers.get("HX-Request") == "true"
        if is_htmx:
            phases_to_reg = [
                p.value for p in [Phase.ARTERIAL, Phase.VENOUS]
                if p in study.interpolated_phases
            ]
            context = {
                "request": request,
                "job_id": job_id,
                "study_id": study_id,
                "method": method,
                "phases_list": phases_to_reg,
                "percent": 0,
                "message": f"Initializing {method} registration...",
            }
            return templates.TemplateResponse(
                "components/registration_progress.html", context
            )

        return JSONResponse({
            "job_id": job_id,
            "message": "Registration started",
            "study_id": study_id,
        })

    except (HTTPException, PipelineOrderError) as e:
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Registration Failed")
        return error_response(e, status_code=400)
    except Exception as e:
        logger.exception("Registration failed")
        if request.headers.get("HX-Request") == "true":
            return _htmx_error_response(request, str(e), "Registration Failed")
        return error_response(e)


@router.get("/api/study/registration-progress/{job_id}")
async def get_registration_progress(request: Request, job_id: str):
    """
    HTMX polling endpoint for registration progress.

    Returns progress HTML while running, or completed controls template
    when registration finishes.
    """
    check_auth(request)

    job = _registration_jobs.get(job_id)
    if not job:
        return _htmx_error_response(
            request, "Registration job not found", "Error"
        )

    if job["status"] in ("starting", "running"):
        study = study_registry.get(job["study_id"])
        phases_to_reg = []
        if study:
            phases_to_reg = [
                p.value for p in [Phase.ARTERIAL, Phase.VENOUS]
                if p in study.interpolated_phases
            ]
        context = {
            "request": request,
            "job_id": job_id,
            "study_id": job["study_id"],
            "method": job.get("method", "deformable"),
            "phases_list": phases_to_reg,
            "percent": job["percent"],
            "message": job["message"],
        }
        return templates.TemplateResponse(
            "components/registration_progress.html", context
        )

    if job["status"] == "complete":
        study_id = job["study_id"]
        study = study_registry.get(study_id)
        if not study:
            del _registration_jobs[job_id]
            return _htmx_error_response(
                request, "Study not found after registration", "Error"
            )

        method = job.get("method", "deformable")
        registration_results = {}
        for phase in [Phase.ARTERIAL, Phase.VENOUS]:
            if phase in study.registered_phases:
                registration_results[phase.value] = {
                    "method": method,
                    "time": 0,
                }

        context = {
            "request": request,
            "study_id": study_id,
            "study": study,
            "current_stage": "registered",
            "has_study": True,
            "config": {
                "default_spacing": config.DEFAULT_SPACING,
                "interpolation_model": config.INTERPOLATION_MODEL,
                "segmentation_model": config.SEGMENTATION_MODEL,
                "mask_similarity_threshold": config.MASK_SIMILARITY_THRESHOLD,
                "registration_method": config.REG_METHOD,
                "subtraction_mode": config.SUB_DEFAULT_MODE,
                "reconstruction_mode": config.RECON_DEFAULT_MODE,
            },
            "registration_method": method,
            "processing": False,
            "registration_complete": True,
            "registration_results": registration_results,
            "skipped_phases": job.get("skipped_phases", []),
            "subtraction_complete": len(study.subtraction_maps) > 0,
        }
        response = templates.TemplateResponse(
            "partials/controls_register.html", context
        )
        response.headers["HX-Trigger"] = "pipelineUpdate"
        del _registration_jobs[job_id]
        return response

    error_msg = job.get("error", "Unknown error during registration")
    del _registration_jobs[job_id]
    return _htmx_error_response(request, error_msg, "Registration Failed")


@router.post("/api/study/export")
async def htmx_export(request: Request, body: ExportOpRequest):
    """HTMX-compatible export endpoint."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        export_body = ExportRequest(
            format=body.format,
            description=body.description,
            phase=body.phase,
            structure=body.structure,
        )
        result = await export_study(request, study_id, export_body)

        if request.headers.get("HX-Request"):
            # Parse the JSON result to get file path
            result_data = json.loads(result.body.decode())
            if "error" in result_data:
                return _htmx_error_response(
                    request, result_data.get("message", "Export failed"), "Export Failed"
                )
            file_path = result_data.get("file_path", "")
            filename = Path(file_path).name if file_path else "export"
            fmt = body.format.upper()
            html = f"""
            <div class="success-message">
                <svg class="success-icon" width="20" height="20" viewBox="0 0 24 24"
                     fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
                    <polyline points="22 4 12 14.01 9 11.01"></polyline>
                </svg>
                <span>Export complete: {filename}</span>
            </div>
            <a href="/api/study/{study_id}/download/{filename}" download
               class="button button-primary button-block"
               style="margin-top: var(--spacing-md); text-decoration: none; text-align: center;">
                <svg class="button-icon" width="20" height="20" viewBox="0 0 24 24"
                     fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                    <polyline points="7 10 12 15 17 10"></polyline>
                    <line x1="12" y1="15" x2="12" y2="3"></line>
                </svg>
                Download {fmt}
            </a>
            """
            return HTMLResponse(html)

        return result

    except Exception as e:
        logger.exception("Export failed")
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "Export Failed")
        return error_response(e)


@router.get("/api/study/{study_id}/download/{filename:path}")
async def download_export(request: Request, study_id: str, filename: str):
    """Serve an exported file for download."""
    check_auth(request)
    export_path = config.DATA_DIR / "studies" / study_id / "exports" / filename
    if not export_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")
    return FileResponse(
        path=str(export_path),
        filename=filename,
        media_type="application/octet-stream",
    )


@router.post("/api/study/analyze-roi")
async def analyze_roi(request: Request, body: ROIOpRequest):
    """Analyze user-drawn ROI and return feature vector."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.segmentation is None:
            raise ValueError("Segmentation required before ROI analysis")

        phase_enum = Phase.from_string(body.phase)
        volume = study.interpolated_phases.get(phase_enum)
        if volume is None:
            raise ValueError(f"Phase {body.phase} not available")

        editor = SmartMaskEditor()
        bounds = body.roi_bounds or {}
        # ROI editor sends single 'z' (slice index) or 'z_start'/'z_end' range
        z_start = bounds.get("z_start", bounds.get("z", body.slice_index))
        z_end = bounds.get("z_end", z_start + 1)
        roi_slices = (
            slice(z_start, z_end),
            slice(bounds.get("y_start", 0), bounds.get("y_end", 1)),
            slice(bounds.get("x_start", 0), bounds.get("x_end", 1)),
        )

        nc_vol = study.interpolated_phases.get(Phase.NONCONTRAST)
        features = editor.compute_roi_features(volume, roi_slices, nc_vol)

        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(
                "partials/controls_edit.html",
                {
                    "request": request,
                    "analysis_phase": body.phase,
                    "similarity_threshold": body.similarity_threshold,
                    "roi_features": {
                        "mean_hu": features.mean_hu,
                        "std_hu": features.std_hu,
                        "enhancement_delta": features.enhancement_delta,
                        "edge_gradient": features.edge_gradient,
                        "histogram": getattr(features, "histogram", [0] * 8),
                        "glcm_features": {
                            "energy": getattr(features, "glcm_energy", 0),
                            "contrast": getattr(features, "glcm_contrast", 0),
                            "homogeneity": getattr(features, "glcm_homogeneity", 0),
                            "correlation": getattr(features, "glcm_correlation", 0),
                        },
                    },
                },
            )

        return JSONResponse({
            "status": "ok",
            "mean_hu": features.mean_hu,
            "std_hu": features.std_hu,
            "enhancement_delta": features.enhancement_delta,
            "edge_gradient": features.edge_gradient,
        })

    except Exception as e:
        logger.exception("ROI analysis failed")
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "ROI Analysis Failed")
        return error_response(e)


@router.post("/api/study/grow-region")
async def grow_region(request: Request, body: ROIOpRequest):
    """Grow region from analyzed ROI using feature similarity."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.segmentation is None:
            raise ValueError("Segmentation required before region growing")

        phase_enum = Phase.from_string(body.phase)
        volume = study.interpolated_phases.get(phase_enum)
        if volume is None:
            raise ValueError(f"Phase {body.phase} not available")

        editor = SmartMaskEditor()
        bounds = body.roi_bounds or {}
        z_start = bounds.get("z_start", bounds.get("z", body.slice_index))
        z_end = bounds.get("z_end", z_start + 1)
        roi_slices = (
            slice(z_start, z_end),
            slice(bounds.get("y_start", 0), bounds.get("y_end", 1)),
            slice(bounds.get("x_start", 0), bounds.get("x_end", 1)),
        )

        nc_vol = study.interpolated_phases.get(Phase.NONCONTRAST)
        existing_mask = study.edited_mask if study.edited_mask is not None else study.segmentation.mask

        # 1. Compute reference features from the ROI
        features = editor.compute_roi_features(volume, roi_slices, nc_vol)

        # 2. Create seed mask from ROI bounds
        seed_mask = np.zeros_like(volume, dtype=np.int16)
        seed_mask[roi_slices] = 1

        # 3. Grow region using feature similarity
        tumor_mask = editor.grow_region(
            volume=volume,
            seed_mask=seed_mask,
            reference_features=features,
            existing_kidney_mask=existing_mask,
            similarity_threshold=body.similarity_threshold,
            noncontrast_volume=nc_vol,
        )

        # 4. Merge tumor mask with existing segmentation
        merged_mask = editor.merge_with_kidney_mask(
            existing_mask, tumor_mask, tumor_label=config.MASK_TUMOR_LABEL,
        )
        study.edited_mask = merged_mask
        study.current_stage = PipelineStage.MASK_EDITED

        voxel_count = int(np.sum(tumor_mask > 0))

        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(
                "partials/controls_edit.html",
                {
                    "request": request,
                    "analysis_phase": body.phase,
                    "similarity_threshold": body.similarity_threshold,
                    "roi_features": True,
                    "grown_region": {
                        "voxels_added": voxel_count,
                        "iterations": 1,
                    },
                },
            )

        return JSONResponse({
            "status": "ok",
            "voxels_added": voxel_count,
            "stage": "mask_edited",
        })

    except Exception as e:
        logger.exception("Region growing failed")
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "Region Growing Failed")
        return error_response(e)


@router.post("/api/study/reset-roi")
async def reset_roi(request: Request, body: StudyOpRequest):
    """Reset the edited mask to original segmentation."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]
        study.edited_mask = None

        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(
                "partials/controls_edit.html",
                {"request": request, "analysis_phase": "arterial", "similarity_threshold": 0.65},
            )

        return JSONResponse({"status": "ok", "message": "Mask reset to original segmentation"})
    except Exception as e:
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "Reset Failed")
        return error_response(e)


@router.post("/api/study/accept-region")
async def accept_region(request: Request, body: StudyOpRequest):
    """Accept the current grown region and advance to mask_edited stage."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.edited_mask is None:
            if study.segmentation is not None:
                study.edited_mask = study.segmentation.mask.copy()

        study.current_stage = PipelineStage.MASK_EDITED
        study.log_processing_event(
            "edit_mask", PipelineStage.MASK_EDITED, True, 0,
        )

        if request.headers.get("HX-Request"):
            # Build accepted regions summary
            accepted_regions = []
            if study.edited_mask is not None:
                tumor_voxels = int(np.sum(study.edited_mask == config.MASK_TUMOR_LABEL))
                if tumor_voxels > 0:
                    spacing = study.interpolated_spacing or (1.0, 1.0, 1.0)
                    voxel_vol_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0
                    accepted_regions.append({
                        "id": 1,
                        "voxel_count": tumor_voxels,
                        "volume_ml": tumor_voxels * voxel_vol_ml,
                    })
            response = templates.TemplateResponse(
                "partials/controls_edit.html",
                {
                    "request": request,
                    "analysis_phase": "arterial",
                    "similarity_threshold": 0.65,
                    "accepted_regions": accepted_regions,
                },
            )
            response.headers["HX-Trigger"] = "pipelineUpdate"
            return response

        return JSONResponse({"status": "ok", "stage": "mask_edited"})
    except Exception as e:
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "Accept Region Failed")
        return error_response(e)


@router.post("/api/study/adjust-threshold")
async def adjust_threshold(request: Request, body: ROIOpRequest):
    """Adjust similarity threshold and return updated value."""
    check_auth(request)

    if request.headers.get("HX-Request"):
        return templates.TemplateResponse(
            "partials/controls_edit.html",
            {
                "request": request,
                "analysis_phase": body.phase,
                "similarity_threshold": body.similarity_threshold,
                "roi_features": True,
            },
        )

    return JSONResponse({
        "status": "ok",
        "threshold": body.similarity_threshold,
    })


@router.post("/api/study/undo-grow")
async def undo_grow(request: Request, body: StudyOpRequest):
    """Undo last region growing operation."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]
        if study.segmentation is not None:
            study.edited_mask = study.segmentation.mask.copy()

        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(
                "partials/controls_edit.html",
                {
                    "request": request,
                    "analysis_phase": "arterial",
                    "similarity_threshold": 0.65,
                    "roi_features": True,
                },
            )

        return JSONResponse({"status": "ok", "message": "Region growing undone"})
    except Exception as e:
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "Undo Failed")
        return error_response(e)


@router.post("/api/study/remove-region")
async def remove_region(request: Request, body: ROIOpRequest):
    """Remove a labeled region from the edited mask."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        if study.edited_mask is not None:
            study.edited_mask[study.edited_mask == config.MASK_TUMOR_LABEL] = 0

        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(
                "partials/controls_edit.html",
                {
                    "request": request,
                    "analysis_phase": "arterial",
                    "similarity_threshold": 0.65,
                },
            )

        return JSONResponse({"status": "ok", "message": "Region removed"})
    except Exception as e:
        if request.headers.get("HX-Request"):
            return _htmx_error_response(request, str(e), "Remove Region Failed")
        return error_response(e)


@router.post("/api/study/override-phase")
async def override_phase(request: Request, body: OverridePhaseRequest):
    """Override the automatically classified phase for a series."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        new_phase = Phase.from_string(body.new_phase)

        # Find and re-assign the series
        for phase, series_info in list(study.phases.items()):
            if series_info.series_uid == body.series_uid:
                del study.phases[phase]
                series_info.phase = new_phase
                study.phases[new_phase] = series_info
                break

        return JSONResponse({"status": "ok", "message": f"Phase overridden to {body.new_phase}"})
    except Exception as e:
        return error_response(e)


@router.post("/api/study/confirm-load")
async def confirm_load(request: Request, body: StudyOpRequest):
    """Confirm study load and proceed."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        return JSONResponse({"status": "ok", "study_id": study_id, "stage": "loaded"})
    except Exception as e:
        return error_response(e)


@router.post("/api/study/rerun-interpolate")
async def rerun_interpolate(request: Request, body: InterpolateOpRequest):
    """Re-run interpolation with new parameters (rollback then execute)."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        # Clear interpolation and downstream data
        study.interpolated_phases = {}
        study.interpolated_spacing = None
        study.segmentation = None
        study.edited_mask = None
        study.registered_phases = {}
        study.subtraction_maps = {}
        study.current_stage = PipelineStage.LOADED

        # Re-run
        return await htmx_interpolate(request, body)
    except Exception as e:
        return error_response(e)


@router.post("/api/study/rerun-segment")
async def rerun_segment(request: Request, body: SegmentOpRequest):
    """Re-run segmentation with new parameters (rollback then execute)."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        # Clear segmentation and downstream data
        study.segmentation = None
        study.edited_mask = None
        study.registered_phases = {}
        study.subtraction_maps = {}
        study.current_stage = PipelineStage.INTERPOLATED

        return await htmx_segment(request, body)
    except Exception as e:
        return error_response(e)


@router.post("/api/study/compute-subtraction")
async def compute_subtraction(request: Request, body: StudyOpRequest):
    """Compute digital subtraction after registration."""
    check_auth(request)
    try:
        study_id = _resolve_study_id(body.study_id)
        study = study_registry[study_id]

        nc = study.interpolated_phases.get(Phase.NONCONTRAST)
        if nc is None:
            raise ValueError("Noncontrast phase required for subtraction")

        sub_engine = DigitalSubtractionEngine()

        for phase in [Phase.ARTERIAL, Phase.VENOUS]:
            registered = study.registered_phases.get(phase)
            if registered is None:
                continue
            subtraction = sub_engine.compute_subtraction(nc, registered)
            study.subtraction_maps[phase] = subtraction

        return JSONResponse({"status": "ok", "message": "Subtraction computed"})
    except Exception as e:
        logger.exception("Subtraction computation failed")
        return error_response(e)


@router.post("/api/study/new")
async def new_study(request: Request):
    """Reset session for a new study."""
    check_auth(request)
    _set_current_study_id(None)
    return JSONResponse({"status": "ok", "message": "Ready for new study"})


# Export router
__all__ = ["router"]
