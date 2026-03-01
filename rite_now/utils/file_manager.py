"""
File I/O and path management for RITE-NOW application.

Provides centralized file system operations including study directory
management, numpy volume I/O, temporary file handling, and export path
generation. All paths are derived from configuration settings.
"""

import logging
import shutil
import tempfile
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from rite_now.core.config import config

logger = logging.getLogger(__name__)


class FileManager:
    """
    File system manager for RITE-NOW application.

    Handles all file I/O operations with consistent path management,
    error handling, and logging. Ensures the directory structure follows
    SDD Section 5.2 specifications.

    Directory structure for each study:
    ```
    {DATA_DIR}/studies/{study_uid}/
    ├── raw_dicom/
    │   ├── noncontrast/
    │   ├── arterial/
    │   └── venous/
    ├── interpolated/
    │   ├── noncontrast_1mm.npy
    │   ├── arterial_1mm.npy
    │   └── venous_1mm.npy
    ├── segmentation/
    │   ├── auto_mask.npy
    │   └── edited_mask.npy
    ├── registration/
    │   ├── arterial_registered.npy
    │   └── venous_registered.npy
    ├── subtraction/
    │   ├── arterial_subtracted.npy
    │   └── venous_subtracted.npy
    └── exports/
        ├── *.nii.gz
        ├── *.vtk
        └── *.png
    ```
    """

    def __init__(self):
        """
        Initialize file manager.

        Ensures the base data directory exists.
        """
        self._temp_dir: Optional[Path] = None
        self._ensure_base_directories()

    def _ensure_base_directories(self) -> None:
        """
        Create base data directories if they don't exist.

        Creates the root data directory and standard subdirectories
        (studies, cache, models, metrics).
        """
        try:
            config.ensure_directories()
            logger.info(f"Base data directories verified at {config.DATA_DIR}")
        except Exception as e:
            logger.error(f"Failed to create base directories: {e}", exc_info=True)
            raise

    def ensure_study_directory(self, study_uid: str) -> Path:
        """
        Create the complete directory structure for a study.

        Creates all subdirectories required for the processing pipeline:
        raw_dicom (with phase subdirectories), interpolated, segmentation,
        registration, subtraction, and exports.

        Args:
            study_uid: Unique study identifier.

        Returns:
            Path to the study root directory.

        Example:
            study_dir = file_manager.ensure_study_directory("1.2.3.4.5")
            # Creates /mnt/rite_now_data/studies/1.2.3.4.5/ with full structure
        """
        study_dir = config.DATA_DIR / "studies" / study_uid

        # Create all required subdirectories
        subdirs = [
            study_dir,
            study_dir / "raw_dicom",
            study_dir / "raw_dicom" / "noncontrast",
            study_dir / "raw_dicom" / "arterial",
            study_dir / "raw_dicom" / "venous",
            study_dir / "interpolated",
            study_dir / "segmentation",
            study_dir / "registration",
            study_dir / "subtraction",
            study_dir / "exports",
        ]

        for subdir in subdirs:
            subdir.mkdir(parents=True, exist_ok=True)

        logger.info(f"Study directory structure created: {study_dir}")
        return study_dir

    def get_study_directory(self, study_uid: str) -> Path:
        """
        Get the path to a study directory without creating it.

        Args:
            study_uid: Unique study identifier.

        Returns:
            Path to the study root directory.
        """
        return config.DATA_DIR / "studies" / study_uid

    def save_numpy_volume(
        self,
        array: np.ndarray,
        path: Path,
        compress: bool = True
    ) -> Path:
        """
        Save a numpy array to disk.

        Uses numpy's compressed format (.npz) by default for space efficiency.
        For very large volumes, consider using memory-mapped arrays instead.

        Args:
            array: Numpy array to save.
            path: Destination file path (without extension).
            compress: If True, use compressed .npz format; otherwise .npy.

        Returns:
            Path to the saved file.

        Raises:
            IOError: If save operation fails.

        Example:
            volume = np.random.rand(200, 512, 512)
            path = file_manager.save_numpy_volume(
                volume,
                study_dir / "interpolated" / "arterial_1mm"
            )
            # Saves to arterial_1mm.npz
        """
        try:
            # Ensure parent directory exists
            path.parent.mkdir(parents=True, exist_ok=True)

            if compress:
                # Use compressed format
                save_path = path.with_suffix(".npz")
                np.savez_compressed(save_path, data=array)
            else:
                # Use uncompressed format
                save_path = path.with_suffix(".npy")
                np.save(save_path, array)

            file_size_mb = save_path.stat().st_size / 1024**2
            logger.info(
                f"Saved numpy volume: {save_path} "
                f"(shape: {array.shape}, size: {file_size_mb:.1f} MB)"
            )

            return save_path

        except Exception as e:
            logger.error(f"Failed to save numpy volume to {path}: {e}", exc_info=True)
            raise IOError(f"Failed to save numpy volume: {e}") from e

    def load_numpy_volume(self, path: Path) -> np.ndarray:
        """
        Load a numpy array from disk.

        Automatically handles both .npy and .npz formats.

        Args:
            path: Path to the numpy file (.npy or .npz).

        Returns:
            Loaded numpy array.

        Raises:
            FileNotFoundError: If file doesn't exist.
            IOError: If load operation fails.

        Example:
            volume = file_manager.load_numpy_volume(
                study_dir / "interpolated" / "arterial_1mm.npz"
            )
        """
        if not path.exists():
            raise FileNotFoundError(f"Numpy volume not found: {path}")

        try:
            if path.suffix == ".npz":
                # Load compressed format
                with np.load(path) as data:
                    array = data["data"]
            else:
                # Load uncompressed format
                array = np.load(path)

            logger.info(
                f"Loaded numpy volume: {path} "
                f"(shape: {array.shape}, dtype: {array.dtype})"
            )

            return array

        except Exception as e:
            logger.error(f"Failed to load numpy volume from {path}: {e}", exc_info=True)
            raise IOError(f"Failed to load numpy volume: {e}") from e

    def get_temp_dir(self) -> Path:
        """
        Get or create a temporary directory.

        The temporary directory is created once and reused for the lifetime
        of the FileManager instance. Call cleanup_temp() to remove it.

        Returns:
            Path to temporary directory.
        """
        if self._temp_dir is None or not self._temp_dir.exists():
            self._temp_dir = Path(tempfile.mkdtemp(prefix="rite_now_"))
            logger.info(f"Created temporary directory: {self._temp_dir}")

        return self._temp_dir

    def cleanup_temp(self) -> None:
        """
        Remove the temporary directory and all its contents.

        This should be called during cleanup or after temporary files
        are no longer needed.
        """
        if self._temp_dir is not None and self._temp_dir.exists():
            try:
                shutil.rmtree(self._temp_dir)
                logger.info(f"Removed temporary directory: {self._temp_dir}")
                self._temp_dir = None
            except Exception as e:
                logger.error(
                    f"Failed to remove temporary directory {self._temp_dir}: {e}",
                    exc_info=True
                )

    def get_export_path(
        self,
        study_uid: str,
        export_format: str,
        description: str = ""
    ) -> Path:
        """
        Generate a path for an export file.

        Creates a standardized filename in the study's exports directory.
        The filename includes a timestamp to prevent collisions.

        Args:
            study_uid: Unique study identifier.
            export_format: File format extension (e.g., 'nii.gz', 'vtk', 'png').
            description: Optional description to include in filename.

        Returns:
            Path to the export file.

        Example:
            path = file_manager.get_export_path(
                "1.2.3.4.5",
                "nii.gz",
                "arterial_registered"
            )
            # Returns: .../1.2.3.4.5/exports/arterial_registered_20260206_143022.nii.gz
        """
        from datetime import datetime

        study_dir = self.get_study_directory(study_uid)
        exports_dir = study_dir / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)

        # Generate timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        # Build filename
        if description:
            # Sanitize description (remove invalid filename characters)
            safe_description = "".join(
                c if c.isalnum() or c in ("-", "_") else "_"
                for c in description
            )
            filename = f"{safe_description}_{timestamp}.{export_format}"
        else:
            filename = f"export_{timestamp}.{export_format}"

        return exports_dir / filename

    def list_dicom_directories(
        self,
        root_path: Path,
        max_depth: int = 3
    ) -> List[Tuple[Path, int]]:
        """
        Recursively find directories containing DICOM files.

        Searches for directories containing files with .dcm extension
        or no extension (common for DICOM files). Returns directory paths
        with DICOM file counts.

        Args:
            root_path: Root directory to search.
            max_depth: Maximum recursion depth.

        Returns:
            List of (directory_path, dicom_count) tuples, sorted by path.

        Example:
            dicom_dirs = file_manager.list_dicom_directories(
                Path("/mnt/imaging_data")
            )
            for dir_path, count in dicom_dirs:
                print(f"{dir_path}: {count} DICOM files")
        """
        if not root_path.exists() or not root_path.is_dir():
            logger.warning(f"Invalid root path: {root_path}")
            return []

        dicom_directories = []

        def count_dicom_files(directory: Path) -> int:
            """Count potential DICOM files in a directory."""
            count = 0
            try:
                for file in directory.iterdir():
                    if file.is_file():
                        # Check for .dcm extension or no extension
                        if file.suffix.lower() in (".dcm", "") or file.suffix == "":
                            count += 1
            except PermissionError:
                pass
            return count

        def search_recursive(current_path: Path, depth: int):
            """Recursively search for DICOM directories."""
            if depth > max_depth:
                return

            try:
                # Check if current directory contains DICOM files
                dicom_count = count_dicom_files(current_path)
                if dicom_count > 0:
                    dicom_directories.append((current_path, dicom_count))

                # Recursively search subdirectories
                for item in current_path.iterdir():
                    if item.is_dir():
                        search_recursive(item, depth + 1)

            except PermissionError:
                logger.debug(f"Permission denied: {current_path}")
            except Exception as e:
                logger.debug(f"Error searching {current_path}: {e}")

        search_recursive(root_path, 0)

        # Sort by path
        dicom_directories.sort(key=lambda x: str(x[0]))

        logger.info(
            f"Found {len(dicom_directories)} DICOM directories under {root_path}"
        )
        return dicom_directories

    def calculate_directory_size(self, path: Path) -> int:
        """
        Calculate total size of a directory in bytes.

        Recursively sums the size of all files in the directory.

        Args:
            path: Directory path.

        Returns:
            Total size in bytes.

        Example:
            size_bytes = file_manager.calculate_directory_size(study_dir)
            size_gb = size_bytes / 1024**3
        """
        if not path.exists() or not path.is_dir():
            return 0

        total_size = 0
        try:
            for item in path.rglob("*"):
                if item.is_file():
                    try:
                        total_size += item.stat().st_size
                    except (PermissionError, OSError):
                        pass
        except Exception as e:
            logger.warning(f"Error calculating directory size for {path}: {e}")

        return total_size

    def get_available_disk_space(self, path: Optional[Path] = None) -> Tuple[int, int, int]:
        """
        Get disk space information for a path.

        Args:
            path: Path to check (defaults to DATA_DIR).

        Returns:
            Tuple of (total_bytes, used_bytes, free_bytes).
        """
        check_path = path or config.DATA_DIR

        try:
            stat = shutil.disk_usage(check_path)
            return (stat.total, stat.used, stat.free)
        except Exception as e:
            logger.error(f"Failed to get disk space for {check_path}: {e}")
            return (0, 0, 0)

    def delete_study_data(self, study_uid: str, keep_exports: bool = False) -> bool:
        """
        Delete all data for a study.

        Args:
            study_uid: Unique study identifier.
            keep_exports: If True, preserve the exports directory.

        Returns:
            True if deletion succeeded.
        """
        study_dir = self.get_study_directory(study_uid)

        if not study_dir.exists():
            logger.warning(f"Study directory not found: {study_dir}")
            return False

        try:
            if keep_exports:
                # Delete everything except exports
                for item in study_dir.iterdir():
                    if item.name != "exports":
                        if item.is_dir():
                            shutil.rmtree(item)
                        else:
                            item.unlink()
            else:
                # Delete entire directory
                shutil.rmtree(study_dir)

            logger.info(f"Deleted study data: {study_uid} (keep_exports={keep_exports})")
            return True

        except Exception as e:
            logger.error(
                f"Failed to delete study data for {study_uid}: {e}",
                exc_info=True
            )
            return False

    def symlink_dicom_files(
        self,
        source_files: List[Path],
        target_dir: Path
    ) -> List[Path]:
        """
        Create symlinks to DICOM files in a target directory.

        This is more space-efficient than copying files, especially for
        large DICOM datasets. Falls back to copying if symlinks are not
        supported on the filesystem.

        Args:
            source_files: List of source DICOM file paths.
            target_dir: Target directory for symlinks.

        Returns:
            List of symlink/copy paths created.
        """
        target_dir.mkdir(parents=True, exist_ok=True)
        created_links = []

        for source_file in source_files:
            target_file = target_dir / source_file.name

            try:
                # Try to create symlink
                target_file.symlink_to(source_file)
                created_links.append(target_file)
            except OSError:
                # Fall back to copying if symlinks not supported
                try:
                    shutil.copy2(source_file, target_file)
                    created_links.append(target_file)
                except Exception as e:
                    logger.error(f"Failed to link/copy {source_file}: {e}")

        logger.info(
            f"Created {len(created_links)} file references in {target_dir}"
        )
        return created_links

    def __del__(self):
        """Cleanup temporary directory on deletion."""
        self.cleanup_temp()


# Singleton instance
file_manager = FileManager()
