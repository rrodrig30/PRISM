"""
Data models for RITE-NOW application.

Provides all dataclasses and enums as specified in SDD Section 5.1.
All models use full type annotations and are designed for type safety.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from rite_now.core.pipeline import PipelineStage


class Phase(Enum):
    """
    CT imaging phase classification.

    Values correspond to the standard renal protocol phases used in
    RCC imaging workflows.
    """
    NONCONTRAST = "noncontrast"
    ARTERIAL = "arterial"
    VENOUS = "venous"
    UNKNOWN = "unknown"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def from_string(cls, value: str) -> "Phase":
        """
        Create Phase from string value.

        Args:
            value: String representation of phase.

        Returns:
            Phase enum value.

        Raises:
            ValueError: If value is not a valid phase.
        """
        value_lower = value.lower()
        for phase in cls:
            if phase.value == value_lower:
                return phase
        raise ValueError(f"Invalid phase: {value}")


@dataclass
class DICOMSeriesInfo:
    """
    Metadata and pixel data for one DICOM series.

    Represents a complete DICOM series (typically one phase of a multi-phase study).
    Includes both metadata extracted from DICOM headers and the loaded pixel data.

    Attributes:
        series_uid: Unique identifier for the series (SeriesInstanceUID).
        phase: Classified CT phase (noncontrast, arterial, venous, or unknown).
        file_paths: List of absolute paths to DICOM files in this series.
        pixel_data: Loaded 3D volume as numpy array with shape (Z, Y, X).
        spacing: Voxel spacing in mm as (Z, Y, X).
        origin: Physical origin point in mm as (X, Y, Z) in patient coordinates.
        direction: 3x3 orientation matrix defining spatial axes.
        description: Human-readable series description from DICOM header.
        acquisition_time: Time of acquisition in seconds since study start.
        contrast_agent: Name of contrast agent if present (from ContrastBolusAgent tag).
        slice_count: Number of slices in the series.
        phase_confidence: Confidence score [0, 1] for phase classification.
        patient_name: Patient name extracted from DICOM PatientName tag.
        patient_id_tag: Patient ID extracted from DICOM PatientID tag.
    """
    series_uid: str
    phase: Phase
    file_paths: List[str]
    pixel_data: Optional[np.ndarray] = None
    spacing: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: np.ndarray = field(default_factory=lambda: np.eye(3))
    description: str = ""
    acquisition_time: Optional[float] = None
    contrast_agent: Optional[str] = None
    slice_count: int = 0
    phase_confidence: float = 0.0
    patient_name: str = ""
    patient_id_tag: str = ""

    def __post_init__(self) -> None:
        """Validate data after initialization."""
        if self.pixel_data is not None:
            if not isinstance(self.pixel_data, np.ndarray):
                raise TypeError("pixel_data must be a numpy array")
            if self.pixel_data.ndim != 3:
                raise ValueError(f"pixel_data must be 3D, got {self.pixel_data.ndim}D")

        if len(self.spacing) != 3:
            raise ValueError(f"spacing must have 3 elements, got {len(self.spacing)}")

        if len(self.origin) != 3:
            raise ValueError(f"origin must have 3 elements, got {len(self.origin)}")

        if not isinstance(self.direction, np.ndarray):
            self.direction = np.array(self.direction)

        if self.direction.shape != (3, 3):
            raise ValueError(f"direction must be 3x3, got {self.direction.shape}")

    def get_volume_shape(self) -> Optional[Tuple[int, int, int]]:
        """
        Get the shape of the loaded volume.

        Returns:
            Tuple of (Z, Y, X) dimensions, or None if pixel_data not loaded.
        """
        if self.pixel_data is None:
            return None
        return tuple(self.pixel_data.shape)

    def get_physical_size_mm(self) -> Optional[Tuple[float, float, float]]:
        """
        Calculate physical size of volume in millimeters.

        Returns:
            Tuple of (Z_size, Y_size, X_size) in mm, or None if pixel_data not loaded.
        """
        shape = self.get_volume_shape()
        if shape is None:
            return None
        return tuple(s * sp for s, sp in zip(shape, self.spacing))


@dataclass
class ROIFeatureVector:
    """
    Multi-dimensional feature descriptor for a region of interest.

    Computed from a user-defined ROI to characterize tissue properties
    for smart mask editing. Combines intensity, texture, and enhancement features.

    Attributes:
        mean_hu: Mean Hounsfield Unit value in the ROI.
        std_hu: Standard deviation of HU values in the ROI.
        histogram: Normalized density distribution (8 bins).
        enhancement_delta: HU increase from noncontrast baseline (if available).
        edge_gradient: Mean gradient magnitude at ROI boundary.
        glcm_features: Gray-level co-occurrence matrix texture features
            (energy, contrast, homogeneity, correlation).
    """
    mean_hu: float
    std_hu: float
    histogram: np.ndarray
    enhancement_delta: Optional[float]
    edge_gradient: float
    glcm_features: Dict[str, float]

    def __post_init__(self) -> None:
        """Validate feature vector after initialization."""
        if not isinstance(self.histogram, np.ndarray):
            self.histogram = np.array(self.histogram)

        if self.histogram.size != 8:
            raise ValueError(f"histogram must have 8 bins, got {self.histogram.size}")

        required_glcm_features = {"energy", "contrast", "homogeneity", "correlation"}
        missing_features = required_glcm_features - set(self.glcm_features.keys())
        if missing_features:
            raise ValueError(f"Missing GLCM features: {missing_features}")

    def compute_similarity(self, other: "ROIFeatureVector") -> float:
        """
        Compute similarity score with another feature vector.

        Uses a weighted combination of feature similarities:
        - HU mean/std similarity: 30%
        - Histogram correlation: 40%
        - Enhancement similarity: 20%
        - Texture similarity: 10%

        Args:
            other: Another ROIFeatureVector to compare against.

        Returns:
            Similarity score in range [0, 1], where 1 is identical.
        """
        # HU intensity similarity (inverse normalized difference)
        hu_diff = abs(self.mean_hu - other.mean_hu) / max(abs(self.mean_hu), abs(other.mean_hu), 1.0)
        std_diff = abs(self.std_hu - other.std_hu) / max(self.std_hu, other.std_hu, 1.0)
        hu_similarity = 1.0 - (hu_diff + std_diff) / 2.0

        # Histogram correlation
        hist_corr = np.corrcoef(self.histogram, other.histogram)[0, 1]
        hist_similarity = (hist_corr + 1.0) / 2.0  # Map from [-1, 1] to [0, 1]

        # Enhancement similarity (if both have enhancement data)
        if self.enhancement_delta is not None and other.enhancement_delta is not None:
            enh_diff = abs(self.enhancement_delta - other.enhancement_delta)
            enh_max = max(abs(self.enhancement_delta), abs(other.enhancement_delta), 1.0)
            enh_similarity = 1.0 - (enh_diff / enh_max)
        else:
            enh_similarity = 0.5  # Neutral if no enhancement data

        # Texture similarity (GLCM feature correlation)
        texture_sims = []
        for key in ["energy", "contrast", "homogeneity", "correlation"]:
            val_diff = abs(self.glcm_features[key] - other.glcm_features[key])
            val_max = max(abs(self.glcm_features[key]), abs(other.glcm_features[key]), 1e-6)
            texture_sims.append(1.0 - (val_diff / val_max))
        texture_similarity = np.mean(texture_sims)

        # Weighted combination
        similarity = (
            0.30 * hu_similarity +
            0.40 * hist_similarity +
            0.20 * enh_similarity +
            0.10 * texture_similarity
        )

        return float(np.clip(similarity, 0.0, 1.0))


@dataclass
class SegmentationResult:
    """
    Output of automated segmentation engine.

    Contains the segmentation mask, label mappings, and metadata about
    the segmentation process.

    Attributes:
        mask: Integer label map with shape (Z, Y, X). Background is 0.
        labels: Mapping from integer label to anatomical structure name.
        confidence: Per-label confidence scores in range [0, 1].
        model_name: Name of the segmentation model used.
        processing_time: Wall-clock time in seconds for segmentation.
    """
    mask: np.ndarray
    labels: Dict[int, str]
    confidence: Dict[int, float]
    model_name: str
    processing_time: float

    def __post_init__(self) -> None:
        """Validate segmentation result after initialization."""
        if not isinstance(self.mask, np.ndarray):
            raise TypeError("mask must be a numpy array")

        if self.mask.ndim != 3:
            raise ValueError(f"mask must be 3D, got {self.mask.ndim}D")

        if not np.issubdtype(self.mask.dtype, np.integer):
            raise TypeError(f"mask must have integer dtype, got {self.mask.dtype}")

        # Validate that all confidence values are in [0, 1]
        for label, conf in self.confidence.items():
            if not 0.0 <= conf <= 1.0:
                raise ValueError(f"Confidence for label {label} must be in [0, 1], got {conf}")

        if self.processing_time < 0:
            raise ValueError(f"processing_time must be non-negative, got {self.processing_time}")

    def get_label_name(self, label: int) -> str:
        """
        Get the name of a label.

        Args:
            label: Integer label value.

        Returns:
            Name of the label, or "unknown" if not found.
        """
        return self.labels.get(label, f"unknown_{label}")

    def get_label_volume_mm3(self, label: int, spacing: Tuple[float, float, float]) -> float:
        """
        Calculate physical volume of a labeled region.

        Args:
            label: Integer label value.
            spacing: Voxel spacing in mm as (Z, Y, X).

        Returns:
            Volume in cubic millimeters.
        """
        voxel_count = np.sum(self.mask == label)
        voxel_volume_mm3 = spacing[0] * spacing[1] * spacing[2]
        return float(voxel_count * voxel_volume_mm3)

    def get_all_labels(self) -> List[int]:
        """
        Get list of all non-zero labels present in the mask.

        Returns:
            Sorted list of label values (excluding background 0).
        """
        unique_labels = np.unique(self.mask)
        return sorted([int(label) for label in unique_labels if label > 0])


@dataclass
class PatientStudy:
    """
    Top-level container for all data associated with one patient scan.

    Represents the complete state of a study as it progresses through
    the six-stage processing pipeline. Contains raw DICOM data, intermediate
    processing results, and pipeline tracking metadata.

    Attributes:
        patient_id: Patient identifier (anonymized or real).
        patient_name: Patient name (anonymized or real).
        study_uid: Unique study identifier (StudyInstanceUID).
        study_date: Date of the imaging study.
        study_description: Human-readable study description.
        phases: Dictionary mapping Phase enum to DICOMSeriesInfo for each detected phase.
        interpolated_phases: Dictionary mapping Phase enum to interpolated volumes.
        interpolated_spacing: Isotropic spacing after interpolation (same for all phases).
        segmentation: Automated segmentation result (kidney mask).
        edited_mask: User-edited mask with tumor extensions.
        registered_phases: Dictionary mapping Phase enum to registered volumes.
        subtraction_maps: Dictionary mapping Phase enum to digital subtraction results.
        current_stage: Current position in the processing pipeline.
        processing_log: List of processing events with timestamps and parameters.
        created_at: Timestamp when study was first loaded.
    """
    patient_id: str
    patient_name: str
    study_uid: str
    study_date: datetime
    study_description: str
    phases: Dict[Phase, DICOMSeriesInfo] = field(default_factory=dict)
    interpolated_phases: Dict[Phase, np.ndarray] = field(default_factory=dict)
    interpolated_spacing: Optional[Tuple[float, float, float]] = None
    segmentation: Optional[SegmentationResult] = None
    edited_mask: Optional[np.ndarray] = None
    registered_phases: Dict[Phase, np.ndarray] = field(default_factory=dict)
    subtraction_maps: Dict[Phase, np.ndarray] = field(default_factory=dict)
    current_stage: PipelineStage = PipelineStage.EMPTY
    processing_log: List[Dict[str, Any]] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)

    def has_phase(self, phase: Phase) -> bool:
        """
        Check if a specific phase is present in the study.

        Args:
            phase: Phase to check.

        Returns:
            True if the phase exists and has data loaded.
        """
        return phase in self.phases and self.phases[phase].pixel_data is not None

    def get_available_phases(self) -> List[Phase]:
        """
        Get list of all phases with loaded data.

        Returns:
            List of Phase enums that have pixel data loaded.
        """
        return [phase for phase in Phase if self.has_phase(phase)]

    def get_phase_volume(self, phase: Phase, use_interpolated: bool = False) -> Optional[np.ndarray]:
        """
        Get volume data for a specific phase.

        Args:
            phase: Phase to retrieve.
            use_interpolated: If True, return interpolated volume; otherwise raw.

        Returns:
            3D numpy array, or None if phase not available.
        """
        if use_interpolated:
            return self.interpolated_phases.get(phase)
        elif self.has_phase(phase):
            return self.phases[phase].pixel_data
        return None

    def log_processing_event(
        self,
        operation: str,
        stage: PipelineStage,
        success: bool,
        duration_seconds: float,
        error_message: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Add an entry to the processing log.

        Args:
            operation: Name of the operation performed.
            stage: Pipeline stage associated with this operation.
            success: Whether the operation succeeded.
            duration_seconds: Wall-clock time for the operation.
            error_message: Error message if the operation failed.
            parameters: Dictionary of operation parameters.
        """
        log_entry = {
            "timestamp": datetime.now().isoformat(),
            "operation": operation,
            "stage": stage.value,
            "success": success,
            "duration_seconds": duration_seconds,
            "error_message": error_message,
            "parameters": parameters or {},
        }
        self.processing_log.append(log_entry)

    def advance_stage(self, new_stage: PipelineStage) -> None:
        """
        Advance the pipeline to a new stage.

        Args:
            new_stage: New pipeline stage.

        Raises:
            ValueError: If attempting to move backwards in the pipeline.
        """
        if new_stage < self.current_stage:
            raise ValueError(
                f"Cannot move backwards from {self.current_stage.value} to {new_stage.value}"
            )
        self.current_stage = new_stage

    def can_advance_to(self, target_stage: PipelineStage) -> bool:
        """
        Check if all prerequisites are met to advance to a target stage.

        Args:
            target_stage: Desired pipeline stage.

        Returns:
            True if the study can advance to the target stage.
        """
        if target_stage == PipelineStage.LOADED:
            return len(self.phases) > 0

        if target_stage == PipelineStage.INTERPOLATED:
            return self.current_stage >= PipelineStage.LOADED

        if target_stage == PipelineStage.SEGMENTED:
            return self.current_stage >= PipelineStage.INTERPOLATED

        if target_stage == PipelineStage.MASK_EDITED:
            return self.current_stage >= PipelineStage.SEGMENTED

        if target_stage == PipelineStage.REGISTERED:
            return (
                self.current_stage >= PipelineStage.MASK_EDITED and
                self.has_phase(Phase.NONCONTRAST)
            )

        if target_stage == PipelineStage.RECONSTRUCTED:
            return self.current_stage >= PipelineStage.REGISTERED

        return False
