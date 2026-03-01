"""
Exception hierarchy for RITE-NOW application.

All exceptions inherit from RiteNowError base class for easy catching
and structured error handling throughout the application.
"""

from typing import Any, Dict, Optional


class RiteNowError(Exception):
    """
    Base exception for all RITE-NOW errors.

    Attributes:
        message: Human-readable error message
        context: Additional context information for debugging
    """

    def __init__(self, message: str, context: Optional[Dict[str, Any]] = None) -> None:
        """
        Initialize exception with message and optional context.

        Args:
            message: Human-readable error description
            context: Dictionary of additional error context
        """
        self.message = message
        self.context = context or {}
        super().__init__(self.message)

    def __str__(self) -> str:
        """Return formatted error message with context."""
        if self.context:
            context_str = ", ".join(f"{k}={v}" for k, v in self.context.items())
            return f"{self.message} ({context_str})"
        return self.message


class DICOMLoadError(RiteNowError):
    """
    DICOM file or directory loading error.

    Raised when:
    - Directory contains no valid DICOM files
    - DICOM files are corrupted or unreadable
    - Required DICOM tags are missing
    - Series organization fails
    """

    pass


class PhaseClassificationError(RiteNowError):
    """
    CT phase detection and classification error.

    Raised when:
    - Cannot classify series to contrast phase with sufficient confidence
    - Conflicting phase assignments
    - Insufficient metadata for multi-signal classification
    - Missing required phases for workflow
    """

    pass


class InterpolationError(RiteNowError):
    """
    RIFE model or interpolation process error.

    Raised when:
    - RIFE model weights not found or corrupted
    - Model inference fails
    - Input volume has invalid dimensions or spacing
    - GPU memory exhausted during interpolation
    - Output volume dimensions are incorrect
    """

    pass


class SegmentationError(RiteNowError):
    """
    Segmentation model loading or inference error.

    Raised when:
    - Model weights not found or incompatible
    - Model inference fails
    - GPU memory insufficient
    - Output mask has invalid dimensions or labels
    - TotalSegmentator or nnU-Net installation issues
    """

    pass


class MaskEditError(RiteNowError):
    """
    Mask editing operation error.

    Raised when:
    - ROI bounds are invalid or out of volume range
    - Feature extraction fails
    - Region growing algorithm fails to converge
    - Similarity computation produces invalid values
    - Mask merge operation fails
    """

    pass


class RegistrationError(RiteNowError):
    """
    Image registration or alignment error.

    Raised when:
    - Registration fails to converge
    - Transform computation produces invalid results
    - Input volumes have incompatible dimensions
    - Numerical instability in optimization
    - SimpleITK registration method fails
    """

    pass


class SubtractionError(RiteNowError):
    """
    Digital subtraction or overlay generation error.

    Raised when:
    - Input volumes have incompatible dimensions
    - Subtraction produces invalid values
    - Color overlay encoding fails
    - Window/level parameters are invalid
    """

    pass


class PipelineOrderError(RiteNowError):
    """
    Pipeline stage ordering violation.

    Raised when:
    - Attempt to execute stage without prerequisite stage completion
    - Invalid stage transition
    - Pipeline state is inconsistent
    - Rollback to invalid stage
    """

    pass


class GPUError(RiteNowError):
    """
    GPU allocation, memory, or CUDA error.

    Raised when:
    - CUDA not available when required
    - GPU memory exhausted
    - Device allocation fails
    - CUDA runtime error occurs
    - GPU device ID is invalid
    """

    pass


class ExportError(RiteNowError):
    """
    File export or format conversion error.

    Raised when:
    - Output path is invalid or not writable
    - Format conversion fails (NIFTI, VTK, STL)
    - Volume or mesh data is invalid
    - Compression fails
    - File write operation fails
    """

    pass


class ConfigurationError(RiteNowError):
    """
    Application configuration error.

    Raised when:
    - .env file missing or malformed
    - Required configuration values missing
    - Configuration values have invalid types or ranges
    - Paths do not exist or are not accessible
    """

    pass


class DatabaseError(RiteNowError):
    """
    SQLite database operation error.

    Raised when:
    - Database file cannot be created or opened
    - Schema migration fails
    - Query execution fails
    - Transaction commit fails
    - Data integrity constraint violated
    """

    pass


class WebSocketError(RiteNowError):
    """
    WebSocket connection or communication error.

    Raised when:
    - WebSocket connection fails
    - Message serialization/deserialization fails
    - Client disconnects unexpectedly
    - Progress update transmission fails
    """

    pass


# Export all exception classes
__all__ = [
    "RiteNowError",
    "DICOMLoadError",
    "PhaseClassificationError",
    "InterpolationError",
    "SegmentationError",
    "MaskEditError",
    "RegistrationError",
    "SubtractionError",
    "PipelineOrderError",
    "GPUError",
    "ExportError",
    "ConfigurationError",
    "DatabaseError",
    "WebSocketError",
]
