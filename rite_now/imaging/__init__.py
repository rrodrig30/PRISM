"""
RITE-NOW Imaging Package

Medical imaging processing modules for CT scan analysis.
Includes DICOM I/O, phase classification, RIFE interpolation,
segmentation, mask editing, registration, and digital subtraction.
"""

from rite_now.imaging.preprocessing import (
    normalize_hu,
    denormalize_hu,
    apply_window_level,
    clip_and_rescale,
    pad_to_multiple,
    unpad,
    resample_volume,
    extract_central_region,
)
from rite_now.imaging.dicom_loader import DICOMLoader
from rite_now.imaging.phase_classifier import PhaseClassifier
from rite_now.imaging.interpolation import RIFEInterpolationEngine
from rite_now.imaging.segmentation import SegmentationEngine
from rite_now.imaging.mask_editor import SmartMaskEditor
from rite_now.imaging.registration import RegistrationEngine
from rite_now.imaging.subtraction import DigitalSubtractionEngine

__all__ = [
    # Preprocessing utilities
    "normalize_hu",
    "denormalize_hu",
    "apply_window_level",
    "clip_and_rescale",
    "pad_to_multiple",
    "unpad",
    "resample_volume",
    "extract_central_region",
    # Core processing classes
    "DICOMLoader",
    "PhaseClassifier",
    "RIFEInterpolationEngine",
    "SegmentationEngine",
    "SmartMaskEditor",
    "RegistrationEngine",
    "DigitalSubtractionEngine",
]
