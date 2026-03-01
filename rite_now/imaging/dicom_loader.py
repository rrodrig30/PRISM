"""
DICOM loader with automatic phase classification.

Handles recursive DICOM file discovery, series grouping, volume loading,
and automated contrast phase detection using multi-signal classification.
"""

import pydicom
import SimpleITK as sitk
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Callable
from collections import defaultdict

from rite_now.core.logging import get_logger
from rite_now.core.exceptions import DICOMLoadError
from rite_now.core.config import get_config
from rite_now.db.models import DICOMSeriesInfo, Phase
from rite_now.imaging.phase_classifier import PhaseClassifier

logger = get_logger(__name__)
config = get_config()


class DICOMLoader:
    """
    Loads DICOM studies from a directory, groups files into series,
    reads pixel data into numpy arrays, and classifies phases.

    The loader performs the following steps:
    1. Recursively discovers all DICOM files in the directory tree
    2. Groups files by SeriesInstanceUID
    3. For each series: loads 3D volume, extracts metadata, computes spacing
    4. Classifies each series into a contrast phase (NONCONTRAST, ARTERIAL, VENOUS)

    Only CT modality series are loaded; other modalities are skipped.

    Usage:
        loader = DICOMLoader()
        phase_map = await loader.load_study(Path('/data/patient_042'))

    Returns:
        Dict mapping Phase enum to DICOMSeriesInfo objects
    """

    def __init__(self):
        """Initialize DICOM loader with phase classifier."""
        self.phase_classifier = PhaseClassifier()

    async def load_study(
        self,
        directory: Path,
        progress_callback: Optional[Callable] = None
    ) -> Dict[Phase, DICOMSeriesInfo]:
        """
        Load and organize a DICOM study from a directory.

        Steps:
          1. Scan directory recursively for DICOM files
          2. Group files by SeriesInstanceUID
          3. For each series: read metadata, load pixel volume, compute spacing
          4. Classify each series into a phase
          5. Return dict mapping Phase to DICOMSeriesInfo

        Args:
            directory: Root directory containing DICOM files
            progress_callback: Optional async callable(stage, percent, message)

        Returns:
            Dict mapping Phase enum to DICOMSeriesInfo

        Raises:
            DICOMLoadError: If directory contains no valid DICOM files or no CT series
        """
        logger.info(f"Loading DICOM study from: {directory}")

        # Step 1: Discover all DICOM files
        dicom_files = self._discover_dicom_files(directory)
        if not dicom_files:
            raise DICOMLoadError(f"No DICOM files found in {directory}")

        logger.info(f"Found {len(dicom_files)} DICOM files")

        if progress_callback:
            await progress_callback(stage='load', percent=10, message='Scanning files...')

        # Step 2: Group by series
        series_groups = self._group_by_series(dicom_files)
        logger.info(f"Identified {len(series_groups)} distinct series")

        if progress_callback:
            await progress_callback(stage='load', percent=30, message='Grouping series...')

        # Step 3: Load each series
        series_list: List[DICOMSeriesInfo] = []
        for i, (series_uid, file_list) in enumerate(series_groups.items()):
            series_info = self._load_series(series_uid, file_list)
            if series_info is not None:
                series_list.append(series_info)

            if progress_callback:
                pct = 30 + int(50 * (i + 1) / len(series_groups))
                await progress_callback(
                    stage='load',
                    percent=pct,
                    message=f'Loading series {i+1}/{len(series_groups)}'
                )

        if not series_list:
            raise DICOMLoadError("No valid CT series found in study")

        logger.info(f"Successfully loaded {len(series_list)} CT series")

        # Step 4: Classify phases
        phase_map = self.phase_classifier.classify(series_list)

        if progress_callback:
            await progress_callback(stage='load', percent=100, message='Study loaded')

        return phase_map

    def _discover_dicom_files(self, directory: Path) -> List[Path]:
        """
        Recursively find all DICOM files in directory.

        Checks for DICOM files by extension (.dcm, .dicom) or by reading
        the DICM magic number at byte offset 128.

        Args:
            directory: Root directory to search

        Returns:
            Sorted list of DICOM file paths
        """
        dicom_files = []
        for path in directory.rglob('*'):
            if path.is_file() and self._is_dicom(path):
                dicom_files.append(path)

        return sorted(dicom_files)

    def _is_dicom(self, path: Path) -> bool:
        """
        Check if file is DICOM by reading magic bytes or extension.

        Standard DICOM files have 'DICM' at byte offset 128.

        Args:
            path: File path to check

        Returns:
            True if file is DICOM format
        """
        # Quick check by extension
        if path.suffix.lower() in ('.dcm', '.dicom'):
            return True

        # Check DICOM magic number at byte 128
        try:
            with open(path, 'rb') as f:
                f.seek(128)
                magic = f.read(4)
                return magic == b'DICM'
        except (OSError, IOError):
            return False

    def _group_by_series(self, files: List[Path]) -> Dict[str, List[Path]]:
        """
        Group DICOM files by SeriesInstanceUID.

        Reads only the metadata (stop_before_pixels=True) for efficiency.

        Args:
            files: List of DICOM file paths

        Returns:
            Dict mapping SeriesInstanceUID to list of file paths
        """
        groups = defaultdict(list)

        for path in files:
            try:
                ds = pydicom.dcmread(str(path), stop_before_pixels=True)
                series_uid = str(ds.get('SeriesInstanceUID', 'unknown'))
                groups[series_uid].append(path)
            except Exception as e:
                logger.debug(f"Failed to read DICOM metadata from {path}: {e}")
                continue

        return dict(groups)

    def _load_series(
        self,
        series_uid: str,
        file_list: List[Path]
    ) -> Optional[DICOMSeriesInfo]:
        """
        Load pixel data and metadata for one series.

        Uses SimpleITK for proper 3D volume reconstruction with correct
        spacing and orientation. Only CT modality series are loaded.

        Args:
            series_uid: Series instance UID
            file_list: List of DICOM files in this series

        Returns:
            DICOMSeriesInfo object, or None if series cannot be loaded or is not CT
        """
        try:
            # Sort files by position
            sorted_files = self._sort_files_by_position(file_list)

            # Read first file for metadata
            ds = pydicom.dcmread(str(sorted_files[0]))
            modality = str(ds.get('Modality', ''))

            if modality != 'CT':
                logger.debug(
                    f"Skipping non-CT series {series_uid[:12]}... "
                    f"(modality: {modality})"
                )
                return None

            # Use SimpleITK for proper 3D volume loading
            reader = sitk.ImageSeriesReader()
            reader.SetFileNames([str(f) for f in sorted_files])
            reader.MetaDataDictionaryArrayUpdateOn()
            reader.LoadPrivateTagsOn()

            sitk_image = reader.Execute()

            # Extract numpy array and metadata
            pixel_data = sitk.GetArrayFromImage(sitk_image)  # (Z, Y, X)

            # SimpleITK returns spacing as (X, Y, Z), we need (Z, Y, X)
            spacing_xyz = sitk_image.GetSpacing()
            spacing = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])

            origin_xyz = sitk_image.GetOrigin()
            origin = (origin_xyz[2], origin_xyz[1], origin_xyz[0])

            # Extract relevant metadata
            description = str(ds.get('SeriesDescription', ''))
            acquisition_time = self._parse_acquisition_time(ds)
            contrast_agent = str(ds.get('ContrastBolusAgent', ''))
            patient_name = str(ds.get('PatientName', ''))
            patient_id_tag = str(ds.get('PatientID', ''))

            logger.info(
                f"Loaded series {series_uid[:12]}...: "
                f"shape={pixel_data.shape}, spacing={spacing}, "
                f"desc='{description}'"
            )

            return DICOMSeriesInfo(
                series_uid=series_uid,
                phase=Phase.UNKNOWN,  # Will be classified later
                file_paths=[str(f) for f in sorted_files],
                pixel_data=pixel_data,
                spacing=spacing,
                origin=origin,
                description=description,
                acquisition_time=acquisition_time,
                contrast_agent=contrast_agent,
                slice_count=pixel_data.shape[0],
                patient_name=patient_name,
                patient_id_tag=patient_id_tag,
            )

        except Exception as e:
            logger.warning(f"Failed to load series {series_uid[:12]}...: {e}")
            return None

    def _sort_files_by_position(self, files: List[Path]) -> List[Path]:
        """
        Sort DICOM files by ImagePositionPatient Z-coordinate.

        Falls back to InstanceNumber if ImagePositionPatient is not available.

        Args:
            files: List of DICOM file paths

        Returns:
            Sorted list of file paths (inferior to superior for axial CT)
        """
        position_map = []

        for path in files:
            try:
                ds = pydicom.dcmread(str(path), stop_before_pixels=True)

                # Try to get Z position from ImagePositionPatient
                pos = ds.get('ImagePositionPatient', None)
                if pos and len(pos) >= 3:
                    z_pos = float(pos[2])
                else:
                    z_pos = 0.0

                # Fallback to InstanceNumber
                instance_num = int(ds.get('InstanceNumber', 0))

                position_map.append((path, z_pos, instance_num))

            except Exception:
                position_map.append((path, 0.0, 0))

        # Sort by Z position first, then instance number
        position_map.sort(key=lambda x: (x[1], x[2]))

        return [item[0] for item in position_map]

    def _parse_acquisition_time(self, ds: pydicom.Dataset) -> Optional[float]:
        """
        Extract acquisition time as seconds since midnight.

        DICOM AcquisitionTime is stored as HHMMSS.ffffff string.

        Args:
            ds: pydicom Dataset

        Returns:
            Time in seconds since midnight, or None if not available
        """
        acq_time = ds.get('AcquisitionTime', None)
        if acq_time is None:
            return None

        try:
            t = str(acq_time)
            hours = int(t[0:2])
            minutes = int(t[2:4])
            seconds = float(t[4:]) if len(t) > 4 else 0.0

            total_seconds = hours * 3600 + minutes * 60 + seconds
            return total_seconds

        except (ValueError, IndexError) as e:
            logger.debug(f"Failed to parse acquisition time '{acq_time}': {e}")
            return None
