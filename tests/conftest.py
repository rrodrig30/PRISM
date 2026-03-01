"""
Pytest configuration and fixtures for RITE-NOW test suite.

Provides fixtures for:
- Sample medical imaging data (volumes, spacing, masks)
- DICOM series metadata
- Patient study objects at various pipeline stages
- Progress callbacks for async operations
- GPU testing markers
"""

import pytest
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


# Mock data models (matching actual module interfaces)

class Phase(Enum):
    NONCONTRAST = 'noncontrast'
    ARTERIAL = 'arterial'
    VENOUS = 'venous'
    UNKNOWN = 'unknown'


class PipelineStage(Enum):
    EMPTY = 0
    LOADED = 1
    INTERPOLATED = 2
    SEGMENTED = 3
    MASK_EDITED = 4
    REGISTERED = 5
    RECONSTRUCTED = 6


@dataclass
class DICOMSeriesInfo:
    """Metadata and pixel data for one DICOM series."""
    series_uid: str
    phase: Phase
    file_paths: List[str]
    pixel_data: np.ndarray = None
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    description: str = ''
    acquisition_time: float = None
    contrast_agent: str = None
    slice_count: int = 0
    phase_confidence: float = 0.0


@dataclass
class ROIFeatureVector:
    """Multi-dimensional feature descriptor for a region of interest."""
    mean_hu: float
    std_hu: float
    histogram: np.ndarray
    enhancement_delta: float = None
    edge_gradient: float = 0.0
    glcm_features: Dict[str, float] = field(default_factory=dict)


@dataclass
class SegmentationResult:
    """Output of segmentation engine."""
    mask: np.ndarray
    labels: Dict[int, str]
    confidence: Dict[int, float]
    model_name: str
    processing_time: float


@dataclass
class PatientStudy:
    """Top-level container for all data associated with one patient scan."""
    patient_id: str
    patient_name: str
    study_uid: str
    study_date: datetime
    study_description: str
    phases: Dict[Phase, DICOMSeriesInfo] = field(default_factory=dict)
    interpolated_phases: Dict[Phase, np.ndarray] = field(default_factory=dict)
    interpolated_spacing: Tuple[float, float, float] = None
    segmentation: SegmentationResult = None
    edited_mask: np.ndarray = None
    registered_phases: Dict[Phase, np.ndarray] = field(default_factory=dict)
    subtraction_maps: Dict[Phase, np.ndarray] = field(default_factory=dict)
    current_stage: PipelineStage = PipelineStage.EMPTY
    processing_log: List[Dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)


# Fixtures

@pytest.fixture
def sample_volume() -> np.ndarray:
    """
    Generate 64x128x128 realistic CT volume with heterogeneous HU values.

    Returns volume with:
    - Air regions (-1000 HU)
    - Soft tissue (20-60 HU with Gaussian noise)
    - Bone regions (800-1200 HU)
    - Contrast-enhanced vessels (250-350 HU)
    """
    volume = np.zeros((64, 128, 128), dtype=np.float32)

    # Base soft tissue
    volume[:] = 40 + np.random.normal(0, 10, volume.shape)

    # Air regions (lungs/bowel)
    volume[:, :20, :20] = -1000 + np.random.normal(0, 50, (64, 20, 20))

    # Bone (spine)
    for z in range(64):
        center_y, center_x = 64, 64
        y, x = np.ogrid[:128, :128]
        bone_mask = ((y - center_y)**2 + (x - center_x)**2) < 100
        volume[z, bone_mask] = 1000 + np.random.normal(0, 100, np.sum(bone_mask))

    # Contrast-enhanced vessels (aorta/IVC)
    for z in range(64):
        # Aorta (left)
        cy, cx = 64, 40
        y, x = np.ogrid[:128, :128]
        vessel_mask = ((y - cy)**2 + (x - cx)**2) < 25
        volume[z, vessel_mask] = 300 + np.random.normal(0, 20, np.sum(vessel_mask))

        # IVC (right)
        cy, cx = 64, 88
        vessel_mask = ((y - cy)**2 + (x - cx)**2) < 25
        volume[z, vessel_mask] = 280 + np.random.normal(0, 20, np.sum(vessel_mask))

    return volume.astype(np.float32)


@pytest.fixture
def sample_spacing() -> Tuple[float, float, float]:
    """Typical CT spacing: thick slices, thin in-plane resolution."""
    return (2.5, 0.5, 0.5)


@pytest.fixture
def sample_series_info_list() -> List[DICOMSeriesInfo]:
    """
    Generate three DICOMSeriesInfo objects simulating NC/ART/VEN phases
    with realistic metadata for phase classification testing.
    """
    # Noncontrast series
    nc_volume = np.zeros((64, 128, 128), dtype=np.float32)
    nc_volume[:] = 40 + np.random.normal(0, 10, nc_volume.shape)
    # Aorta at ~40 HU (no contrast)
    for z in range(64):
        y, x = np.ogrid[:128, :128]
        vessel_mask = ((y - 64)**2 + (x - 40)**2) < 25
        nc_volume[z, vessel_mask] = 42 + np.random.normal(0, 5, np.sum(vessel_mask))

    nc_series = DICOMSeriesInfo(
        series_uid='1.2.3.100',
        phase=Phase.UNKNOWN,
        file_paths=[f'/data/nc/slice_{i:03d}.dcm' for i in range(64)],
        pixel_data=nc_volume,
        spacing=(2.5, 0.5, 0.5),
        description='Abd/Pelvis Wo Contrast',
        acquisition_time=10.0,
        contrast_agent='',
        slice_count=64
    )

    # Arterial series
    art_volume = np.zeros((64, 128, 128), dtype=np.float32)
    art_volume[:] = 40 + np.random.normal(0, 10, art_volume.shape)
    # Aorta at ~320 HU (arterial enhancement)
    for z in range(64):
        y, x = np.ogrid[:128, :128]
        vessel_mask = ((y - 64)**2 + (x - 40)**2) < 25
        art_volume[z, vessel_mask] = 320 + np.random.normal(0, 20, np.sum(vessel_mask))

    art_series = DICOMSeriesInfo(
        series_uid='1.2.3.200',
        phase=Phase.UNKNOWN,
        file_paths=[f'/data/art/slice_{i:03d}.dcm' for i in range(64)],
        pixel_data=art_volume,
        spacing=(2.5, 0.5, 0.5),
        description='Abd/Pelvis Arterial',
        acquisition_time=40.0,
        contrast_agent='Omnipaque 350',
        slice_count=64
    )

    # Venous series
    ven_volume = np.zeros((64, 128, 128), dtype=np.float32)
    ven_volume[:] = 40 + np.random.normal(0, 10, ven_volume.shape)
    # Aorta at ~180 HU (venous enhancement)
    for z in range(64):
        y, x = np.ogrid[:128, :128]
        vessel_mask = ((y - 64)**2 + (x - 40)**2) < 25
        ven_volume[z, vessel_mask] = 180 + np.random.normal(0, 15, np.sum(vessel_mask))

    ven_series = DICOMSeriesInfo(
        series_uid='1.2.3.300',
        phase=Phase.UNKNOWN,
        file_paths=[f'/data/ven/slice_{i:03d}.dcm' for i in range(64)],
        pixel_data=ven_volume,
        spacing=(2.5, 0.5, 0.5),
        description='Abd/Pelvis Venous',
        acquisition_time=80.0,
        contrast_agent='Omnipaque 350',
        slice_count=64
    )

    return [nc_series, art_series, ven_series]


@pytest.fixture
def sample_segmentation_mask() -> np.ndarray:
    """
    Generate 64x128x128 segmentation mask with kidney labels.

    Labels:
    - 0: background
    - 1: left kidney
    - 2: right kidney
    """
    mask = np.zeros((64, 128, 128), dtype=np.int16)

    # Left kidney (ellipsoid)
    for z in range(20, 50):
        for y in range(40, 80):
            for x in range(30, 60):
                z_norm = (z - 35) / 15.0
                y_norm = (y - 60) / 20.0
                x_norm = (x - 45) / 15.0
                if z_norm**2 + y_norm**2 + x_norm**2 < 1.0:
                    mask[z, y, x] = 1

    # Right kidney (ellipsoid)
    for z in range(20, 50):
        for y in range(40, 80):
            for x in range(68, 98):
                z_norm = (z - 35) / 15.0
                y_norm = (y - 60) / 20.0
                x_norm = (x - 83) / 15.0
                if z_norm**2 + y_norm**2 + x_norm**2 < 1.0:
                    mask[z, y, x] = 2

    return mask


@pytest.fixture
def sample_roi_bounds() -> Tuple[slice, slice, slice]:
    """Return slices defining a small ROI for tumor analysis."""
    return (slice(30, 40), slice(50, 65), slice(40, 55))


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for export tests."""
    output_dir = tmp_path / "exports"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def mock_progress_callback():
    """
    Async callable that records progress updates.

    Usage:
        callback = mock_progress_callback()
        await callback(stage='load', percent=50, message='Loading...')
        assert len(callback.calls) == 1
        assert callback.calls[0]['percent'] == 50
    """
    class MockCallback:
        def __init__(self):
            self.calls = []

        async def __call__(self, **kwargs):
            self.calls.append(kwargs)

    return MockCallback()


@pytest.fixture
def patient_study_loaded(sample_series_info_list) -> PatientStudy:
    """PatientStudy at LOADED stage with three phases."""
    study = PatientStudy(
        patient_id='PT001',
        patient_name='Test Patient',
        study_uid='1.2.3.4.5',
        study_date=datetime(2026, 1, 15),
        study_description='Renal Protocol CT',
        current_stage=PipelineStage.LOADED
    )

    # Assign phases
    study.phases = {
        Phase.NONCONTRAST: sample_series_info_list[0],
        Phase.ARTERIAL: sample_series_info_list[1],
        Phase.VENOUS: sample_series_info_list[2]
    }

    return study


@pytest.fixture
def patient_study_interpolated(patient_study_loaded, sample_volume) -> PatientStudy:
    """PatientStudy at INTERPOLATED stage."""
    study = patient_study_loaded
    study.current_stage = PipelineStage.INTERPOLATED
    study.interpolated_spacing = (1.0, 1.0, 1.0)

    # Create interpolated volumes (in real system these would be upsampled)
    for phase in [Phase.NONCONTRAST, Phase.ARTERIAL, Phase.VENOUS]:
        study.interpolated_phases[phase] = sample_volume.copy()

    return study


@pytest.fixture
def patient_study_segmented(patient_study_interpolated, sample_segmentation_mask) -> PatientStudy:
    """PatientStudy at SEGMENTED stage."""
    study = patient_study_interpolated
    study.current_stage = PipelineStage.SEGMENTED

    study.segmentation = SegmentationResult(
        mask=sample_segmentation_mask,
        labels={1: 'kidney_left', 2: 'kidney_right'},
        confidence={1: 0.92, 2: 0.89},
        model_name='totalsegmentator',
        processing_time=12.5
    )

    return study


# GPU testing marker
def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers", "gpu: mark test as requiring GPU (deselect with '-m \"not gpu\"')"
    )


@pytest.fixture
def cuda_available():
    """Check if CUDA is available, skip GPU tests if not."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def pytest_collection_modifyitems(config, items):
    """Auto-skip GPU tests if CUDA is not available."""
    try:
        import torch
        cuda_available = torch.cuda.is_available()
    except ImportError:
        cuda_available = False

    if not cuda_available:
        skip_gpu = pytest.mark.skip(reason="CUDA not available")
        for item in items:
            if "gpu" in item.keywords:
                item.add_marker(skip_gpu)
