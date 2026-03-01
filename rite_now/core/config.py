"""
Configuration management for RITE-NOW application.

Loads all configuration from environment variables, with sensible defaults.
Uses python-dotenv to load .env files automatically.
"""

import os
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv

# Load .env file from project root
PROJECT_ROOT = Path(__file__).parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Config:
    """
    Centralized configuration object.

    All settings are loaded from environment variables with the RITE_NOW_ prefix.
    Boolean values are parsed from strings ('true', '1', 'yes' are True).
    """

    # Server Settings
    HOST: str = os.getenv("RITE_NOW_HOST", "127.0.0.1")
    PORT: int = int(os.getenv("RITE_NOW_PORT", "8080"))
    LOG_LEVEL: str = os.getenv("RITE_NOW_LOG_LEVEL", "INFO")
    AUTH_TOKEN: Optional[str] = os.getenv("RITE_NOW_AUTH_TOKEN") or None

    # Data Paths
    DATA_DIR: Path = Path(os.getenv("RITE_NOW_DATA_DIR", "/mnt/rite_now_data"))
    MODEL_DIR: Path = Path(os.getenv("RITE_NOW_MODEL_DIR", str(DATA_DIR / "models")))
    DICOM_ROOT_PATHS: List[str] = [
        p.strip() for p in os.getenv(
            "RITE_NOW_DICOM_ROOT_PATHS",
            "/mnt/imaging_data,/home/user/dicom_studies"
        ).split(",")
    ]
    MAX_UPLOAD_SIZE_GB: float = float(os.getenv("RITE_NOW_MAX_UPLOAD_SIZE_GB", "10"))

    # GPU Settings
    GPU_DEVICE: int = int(os.getenv("RITE_NOW_GPU_DEVICE", "0"))
    GPU_MEMORY_FRACTION: float = float(os.getenv("RITE_NOW_GPU_MEMORY_FRACTION", "0.9"))
    FORCE_CPU: bool = os.getenv("RITE_NOW_FORCE_CPU", "false").lower() in ("true", "1", "yes")

    # Pipeline Defaults
    DEFAULT_SPACING: float = float(os.getenv("RITE_NOW_DEFAULT_SPACING", "1.0"))
    INTERPOLATION_MODEL: str = os.getenv("RITE_NOW_INTERPOLATION_MODEL", "rife")
    SEGMENTATION_MODEL: str = os.getenv("RITE_NOW_SEGMENTATION_MODEL", "totalsegmentator")

    # Interpolation Hyperparameters
    RIFE_MAX_RATIO: float = float(os.getenv("RITE_NOW_RIFE_MAX_RATIO", "4.0"))
    RIFE_LANCZOS_FALLBACK_RATIO: float = float(os.getenv("RITE_NOW_RIFE_LANCZOS_FALLBACK_RATIO", "4.0"))
    RIFE_BATCH_SIZE: int = int(os.getenv("RITE_NOW_RIFE_BATCH_SIZE", "4"))
    RIFE_PRECISION: str = os.getenv("RITE_NOW_RIFE_PRECISION", "float32")
    SPACING_TOLERANCE: float = float(os.getenv("RITE_NOW_SPACING_TOLERANCE", "0.05"))

    # Segmentation Hyperparameters
    SEG_FAST_MODE: bool = os.getenv("RITE_NOW_SEG_FAST_MODE", "false").lower() in ("true", "1", "yes")
    SEG_CONFIDENCE_THRESHOLD: float = float(os.getenv("RITE_NOW_SEG_CONFIDENCE_THRESHOLD", "0.5"))
    SEG_BATCH_SIZE: int = int(os.getenv("RITE_NOW_SEG_BATCH_SIZE", "1"))

    # Phase Classification Weights
    PHASE_WEIGHT_CONTRAST_TAG: float = float(os.getenv("RITE_NOW_PHASE_WEIGHT_CONTRAST_TAG", "0.25"))
    PHASE_WEIGHT_DESCRIPTION: float = float(os.getenv("RITE_NOW_PHASE_WEIGHT_DESCRIPTION", "0.30"))
    PHASE_WEIGHT_TIMING: float = float(os.getenv("RITE_NOW_PHASE_WEIGHT_TIMING", "0.20"))
    PHASE_WEIGHT_HU_HISTOGRAM: float = float(os.getenv("RITE_NOW_PHASE_WEIGHT_HU_HISTOGRAM", "0.25"))
    PHASE_MIN_CONFIDENCE: float = float(os.getenv("RITE_NOW_PHASE_MIN_CONFIDENCE", "0.3"))

    # Mask Editor Hyperparameters
    MASK_SIMILARITY_THRESHOLD: float = float(os.getenv("RITE_NOW_MASK_SIMILARITY_THRESHOLD", "0.65"))
    MASK_MAX_GROW_ITERATIONS: int = int(os.getenv("RITE_NOW_MASK_MAX_GROW_ITERATIONS", "5000"))
    MASK_WINDOW_SIZE: int = int(os.getenv("RITE_NOW_MASK_WINDOW_SIZE", "5"))
    MASK_TUMOR_LABEL: int = int(os.getenv("RITE_NOW_MASK_TUMOR_LABEL", "10"))
    MASK_GPU_BATCH_SIZE: int = int(os.getenv("RITE_NOW_MASK_GPU_BATCH_SIZE", "0"))

    # Registration Hyperparameters
    REG_METHOD: str = os.getenv("RITE_NOW_REG_METHOD", "deformable")
    REG_RIGID_ITERATIONS: int = int(os.getenv("RITE_NOW_REG_RIGID_ITERATIONS", "200"))
    REG_RIGID_LEARNING_RATE: float = float(os.getenv("RITE_NOW_REG_RIGID_LEARNING_RATE", "1.0"))
    REG_AFFINE_ITERATIONS: int = int(os.getenv("RITE_NOW_REG_AFFINE_ITERATIONS", "100"))
    REG_BSPLINE_GRID_SPACING_MM: float = float(os.getenv("RITE_NOW_REG_BSPLINE_GRID_SPACING_MM", "40.0"))
    REG_BSPLINE_ITERATIONS: int = int(os.getenv("RITE_NOW_REG_BSPLINE_ITERATIONS", "100"))
    REG_SAMPLING_PERCENTAGE: float = float(os.getenv("RITE_NOW_REG_SAMPLING_PERCENTAGE", "0.1"))
    REG_HISTOGRAM_BINS: int = int(os.getenv("RITE_NOW_REG_HISTOGRAM_BINS", "50"))

    # Digital Subtraction Settings
    SUB_WINDOW_CENTER: float = float(os.getenv("RITE_NOW_SUB_WINDOW_CENTER", "40.0"))
    SUB_WINDOW_WIDTH: float = float(os.getenv("RITE_NOW_SUB_WINDOW_WIDTH", "400.0"))
    SUB_ENHANCEMENT_WINDOW: float = float(os.getenv("RITE_NOW_SUB_ENHANCEMENT_WINDOW", "200.0"))
    SUB_OVERLAY_OPACITY: float = float(os.getenv("RITE_NOW_SUB_OVERLAY_OPACITY", "0.6"))
    SUB_DEFAULT_MODE: str = os.getenv("RITE_NOW_SUB_DEFAULT_MODE", "dual")

    # 3D Reconstruction Settings
    RECON_DEFAULT_MODE: str = os.getenv("RITE_NOW_RECON_DEFAULT_MODE", "volume")
    RECON_SURFACE_SMOOTHING: int = int(os.getenv("RITE_NOW_RECON_SURFACE_SMOOTHING", "500"))
    RECON_MIP_AXIS: int = int(os.getenv("RITE_NOW_RECON_MIP_AXIS", "2"))
    RECON_VOLUME_OPACITY_POINTS: str = os.getenv(
        "RITE_NOW_RECON_VOLUME_OPACITY_POINTS",
        "0:0.0,500:0.3,1000:0.6,2000:1.0"
    )
    RECON_EXPORT_COMPRESSION: bool = os.getenv("RITE_NOW_RECON_EXPORT_COMPRESSION", "true").lower() in ("true", "1", "yes")

    # GUI Settings
    GUI_THEME: str = os.getenv("RITE_NOW_GUI_THEME", "dark")
    GUI_DEFAULT_VIEWER: str = os.getenv("RITE_NOW_GUI_DEFAULT_VIEWER", "2d")
    GUI_SHOW_GPU_STATUS: bool = os.getenv("RITE_NOW_GUI_SHOW_GPU_STATUS", "true").lower() in ("true", "1", "yes")
    GUI_SIDEBAR_WIDTH: int = int(os.getenv("RITE_NOW_GUI_SIDEBAR_WIDTH", "240"))
    GUI_CONTROL_PANEL_WIDTH: int = int(os.getenv("RITE_NOW_GUI_CONTROL_PANEL_WIDTH", "320"))
    GUI_MAX_RECENT_FOLDERS: int = int(os.getenv("RITE_NOW_GUI_MAX_RECENT_FOLDERS", "10"))
    GUI_SLICE_SCROLL_SPEED: int = int(os.getenv("RITE_NOW_GUI_SLICE_SCROLL_SPEED", "1"))
    GUI_3D_ROTATION_SPEED: float = float(os.getenv("RITE_NOW_GUI_3D_ROTATION_SPEED", "1.0"))
    GUI_ANIMATION_ENABLED: bool = os.getenv("RITE_NOW_GUI_ANIMATION_ENABLED", "true").lower() in ("true", "1", "yes")

    # ML Monitoring Settings
    MONITOR_ENABLED: bool = os.getenv("RITE_NOW_MONITOR_ENABLED", "true").lower() in ("true", "1", "yes")
    MONITOR_LOG_INTERVAL_SECONDS: int = int(os.getenv("RITE_NOW_MONITOR_LOG_INTERVAL_SECONDS", "5"))
    MONITOR_GPU_POLLING_INTERVAL: int = int(os.getenv("RITE_NOW_MONITOR_GPU_POLLING_INTERVAL", "2"))
    MONITOR_MEMORY_WARNING_THRESHOLD_GB: float = float(os.getenv("RITE_NOW_MONITOR_MEMORY_WARNING_THRESHOLD_GB", "2.0"))
    MONITOR_SAVE_METRICS: bool = os.getenv("RITE_NOW_MONITOR_SAVE_METRICS", "true").lower() in ("true", "1", "yes")
    MONITOR_METRICS_DIR: Path = Path(os.getenv("RITE_NOW_MONITOR_METRICS_DIR", str(DATA_DIR / "metrics")))

    # Task Queue Settings
    TASK_MAX_CONCURRENT: int = int(os.getenv("RITE_NOW_TASK_MAX_CONCURRENT", "1"))
    TASK_TIMEOUT_SECONDS: int = int(os.getenv("RITE_NOW_TASK_TIMEOUT_SECONDS", "3600"))
    TASK_CLEANUP_INTERVAL_SECONDS: int = int(os.getenv("RITE_NOW_TASK_CLEANUP_INTERVAL_SECONDS", "300"))

    @classmethod
    def ensure_directories(cls) -> None:
        """
        Create all required data directories if they don't exist.

        This should be called during application startup to ensure
        the file system is properly initialized.
        """
        directories = [
            cls.DATA_DIR,
            cls.DATA_DIR / "studies",
            cls.DATA_DIR / "cache",
            cls.DATA_DIR / "cache" / "gpu_cache",
            cls.MODEL_DIR,
            cls.MODEL_DIR / "rife",
            cls.MODEL_DIR / "totalsegmentator",
            cls.MODEL_DIR / "kits21",
            cls.MONITOR_METRICS_DIR if cls.MONITOR_SAVE_METRICS else None,
        ]

        for directory in directories:
            if directory is not None:
                directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_database_path(cls) -> Path:
        """
        Get the path to the SQLite database file.

        Returns:
            Path to rite_now.db in the data directory.
        """
        return cls.DATA_DIR / "rite_now.db"

    @classmethod
    def validate(cls) -> List[str]:
        """
        Validate configuration settings.

        Returns:
            List of validation error messages. Empty list if valid.
        """
        errors = []

        if cls.GPU_MEMORY_FRACTION <= 0 or cls.GPU_MEMORY_FRACTION > 1:
            errors.append("GPU_MEMORY_FRACTION must be between 0 and 1")

        if cls.DEFAULT_SPACING <= 0:
            errors.append("DEFAULT_SPACING must be positive")

        if cls.TASK_MAX_CONCURRENT < 1:
            errors.append("TASK_MAX_CONCURRENT must be at least 1")

        if cls.TASK_TIMEOUT_SECONDS < 1:
            errors.append("TASK_TIMEOUT_SECONDS must be at least 1")

        return errors


# Singleton instance
config = Config()


def get_config() -> Config:
    """
    Get the global configuration instance.

    Returns:
        Config singleton instance.
    """
    return config
