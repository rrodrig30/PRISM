"""
PRISM Imaging Package

Medical imaging processing modules for CT scan analysis.
Includes DICOM I/O, phase classification, RIFE interpolation,
segmentation, mask editing, registration, and digital subtraction.
"""

from prism.imaging.preprocessing import (
    normalize_hu,
    denormalize_hu,
    apply_window_level,
    clip_and_rescale,
    pad_to_multiple,
    unpad,
    resample_volume,
    extract_central_region,
)
from prism.imaging.dicom_loader import DICOMLoader
from prism.imaging.phase_classifier import PhaseClassifier
from prism.imaging.interpolation import RIFEInterpolationEngine
from prism.imaging.segmentation import SegmentationEngine
from prism.imaging.mask_editor import SmartMaskEditor
from prism.imaging.registration import RegistrationEngine
from prism.imaging.subtraction import DigitalSubtractionEngine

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
