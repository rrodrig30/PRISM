"""
Database package for RITE-NOW application.

This package provides data models and database management for the application:
- Data models: Enums and dataclasses for type-safe data representation
- Database manager: SQLite-based async metadata storage
"""

from rite_now.db.models import (
    Phase,
    PipelineStage,
    DICOMSeriesInfo,
    ROIFeatureVector,
    SegmentationResult,
    PatientStudy,
)
from rite_now.db.database import DatabaseManager

__all__ = [
    "Phase",
    "PipelineStage",
    "DICOMSeriesInfo",
    "ROIFeatureVector",
    "SegmentationResult",
    "PatientStudy",
    "DatabaseManager",
]
