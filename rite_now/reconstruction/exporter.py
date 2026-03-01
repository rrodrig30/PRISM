"""
Multi-format export for 3D reconstruction outputs.

Implements export to NIfTI, VTK, STL, PNG, and DICOM Secondary Capture
with proper metadata handling and compression support.
"""

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import nibabel as nib
import numpy as np
import pydicom
import pyvista as pv
from PIL import Image
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import generate_uid

from rite_now.core.config import config
from rite_now.core.exceptions import ExportError
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class Exporter:
    """
    Multi-format exporter for 3D reconstruction outputs.

    Provides export capabilities for volumes (NIfTI), meshes (VTK, STL),
    images (PNG), and DICOM Secondary Capture with proper metadata.
    """

    def __init__(self) -> None:
        """Initialize exporter."""
        self.use_compression = config.RECON_EXPORT_COMPRESSION

        logger.info(
            f"Initialized Exporter with compression={'enabled' if self.use_compression else 'disabled'}"
        )

    def export_nifti(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        affine: Optional[np.ndarray],
        output_path: Path,
        description: str = "RITE-NOW Export",
        compress: Optional[bool] = None
    ) -> Path:
        """
        Export volume to NIfTI format.

        Args:
            volume: 3D volume array (Z, Y, X)
            spacing: Voxel spacing in mm as (Z, Y, X)
            affine: Optional 4x4 affine matrix (will be constructed if None)
            output_path: Output file path (should end in .nii or .nii.gz)
            description: Description metadata for NIfTI header
            compress: Whether to compress (uses config default if None)

        Returns:
            Path to exported NIfTI file

        Raises:
            ExportError: If export fails
        """
        try:
            if compress is None:
                compress = self.use_compression

            output_path = Path(output_path)

            # Ensure proper extension
            if compress and not str(output_path).endswith(".nii.gz"):
                output_path = output_path.with_suffix(".nii.gz")
            elif not compress and not str(output_path).endswith(".nii"):
                output_path = output_path.with_suffix(".nii")

            # Create parent directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(
                f"Exporting NIfTI: volume {volume.shape}, spacing {spacing}, "
                f"compress={compress} to {output_path}"
            )

            # Build affine matrix if not provided
            if affine is None:
                affine = self.build_affine(
                    spacing=spacing,
                    origin=(0.0, 0.0, 0.0),
                    direction=np.eye(3)
                )

            # Create NIfTI image
            nifti_img = nib.Nifti1Image(volume, affine)

            # Set header metadata
            nifti_img.header.set_xyzt_units("mm", "sec")
            nifti_img.header["descrip"] = description[:80]  # Max 80 chars

            # Save
            nib.save(nifti_img, str(output_path))

            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            logger.info(
                f"Exported NIfTI to {output_path} ({file_size_mb:.2f} MB)"
            )

            return output_path

        except Exception as e:
            logger.error(f"NIfTI export failed: {e}", exc_info=True)
            raise ExportError(
                f"Failed to export NIfTI to {output_path}",
                context={"error": str(e), "volume_shape": volume.shape}
            )

    def export_vtk(
        self,
        mesh: pv.PolyData,
        output_path: Path
    ) -> Path:
        """
        Export mesh to VTK format.

        Args:
            mesh: PyVista PolyData mesh
            output_path: Output file path (should end in .vtk)

        Returns:
            Path to exported VTK file

        Raises:
            ExportError: If export fails
        """
        try:
            output_path = Path(output_path)

            # Ensure proper extension
            if not str(output_path).endswith(".vtk"):
                output_path = output_path.with_suffix(".vtk")

            # Create parent directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(
                f"Exporting VTK: mesh with {mesh.n_points} vertices, "
                f"{mesh.n_faces} faces to {output_path}"
            )

            # Save mesh
            mesh.save(str(output_path))

            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            logger.info(
                f"Exported VTK to {output_path} ({file_size_mb:.2f} MB)"
            )

            return output_path

        except Exception as e:
            logger.error(f"VTK export failed: {e}", exc_info=True)
            raise ExportError(
                f"Failed to export VTK to {output_path}",
                context={"error": str(e)}
            )

    def export_stl(
        self,
        mesh: pv.PolyData,
        output_path: Path,
        binary: bool = True
    ) -> Path:
        """
        Export mesh to STL format (3D printable).

        Args:
            mesh: PyVista PolyData mesh
            output_path: Output file path (should end in .stl)
            binary: Whether to use binary STL format (more compact)

        Returns:
            Path to exported STL file

        Raises:
            ExportError: If export fails
        """
        try:
            output_path = Path(output_path)

            # Ensure proper extension
            if not str(output_path).endswith(".stl"):
                output_path = output_path.with_suffix(".stl")

            # Create parent directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(
                f"Exporting STL: mesh with {mesh.n_points} vertices, "
                f"{mesh.n_faces} faces to {output_path} (binary={binary})"
            )

            # Save mesh
            mesh.save(str(output_path), binary=binary)

            file_size_mb = output_path.stat().st_size / (1024 * 1024)
            logger.info(
                f"Exported STL to {output_path} ({file_size_mb:.2f} MB)"
            )

            return output_path

        except Exception as e:
            logger.error(f"STL export failed: {e}", exc_info=True)
            raise ExportError(
                f"Failed to export STL to {output_path}",
                context={"error": str(e)}
            )

    def export_png(
        self,
        image_array: np.ndarray,
        output_path: Path,
        dpi: int = 150
    ) -> Path:
        """
        Export image array to PNG file.

        Args:
            image_array: Image array (RGB or RGBA, uint8)
            output_path: Output file path (should end in .png)
            dpi: DPI for saved image

        Returns:
            Path to exported PNG file

        Raises:
            ExportError: If export fails
        """
        try:
            output_path = Path(output_path)

            # Ensure proper extension
            if not str(output_path).endswith(".png"):
                output_path = output_path.with_suffix(".png")

            # Create parent directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(
                f"Exporting PNG: image {image_array.shape} to {output_path} "
                f"(dpi={dpi})"
            )

            # Determine image mode
            if image_array.ndim == 2:
                mode = "L"  # Grayscale
            elif image_array.shape[-1] == 3:
                mode = "RGB"
            elif image_array.shape[-1] == 4:
                mode = "RGBA"
            else:
                raise ValueError(
                    f"Invalid image shape {image_array.shape}, "
                    f"expected (H, W), (H, W, 3), or (H, W, 4)"
                )

            # Create PIL Image
            pil_image = Image.fromarray(image_array, mode=mode)

            # Save with DPI metadata
            pil_image.save(
                output_path,
                format="PNG",
                dpi=(dpi, dpi),
                optimize=True
            )

            file_size_kb = output_path.stat().st_size / 1024
            logger.info(
                f"Exported PNG to {output_path} ({file_size_kb:.2f} KB)"
            )

            return output_path

        except Exception as e:
            logger.error(f"PNG export failed: {e}", exc_info=True)
            raise ExportError(
                f"Failed to export PNG to {output_path}",
                context={"error": str(e), "image_shape": image_array.shape}
            )

    def export_dicom_secondary_capture(
        self,
        image_array: np.ndarray,
        original_ds: Optional[Dataset],
        output_path: Path,
        series_description: str = "RITE-NOW 3D Reconstruction"
    ) -> Path:
        """
        Export rendered image as DICOM Secondary Capture.

        Creates a DICOM file from a rendered 3D visualization image,
        preserving patient metadata from original DICOM if provided.

        Args:
            image_array: RGB or RGBA image array (uint8)
            original_ds: Optional original DICOM dataset for patient metadata
            output_path: Output file path (should end in .dcm)
            series_description: Series description for the new DICOM

        Returns:
            Path to exported DICOM file

        Raises:
            ExportError: If export fails
        """
        try:
            output_path = Path(output_path)

            # Ensure proper extension
            if not str(output_path).endswith(".dcm"):
                output_path = output_path.with_suffix(".dcm")

            # Create parent directory if needed
            output_path.parent.mkdir(parents=True, exist_ok=True)

            logger.info(
                f"Exporting DICOM Secondary Capture: image {image_array.shape} "
                f"to {output_path}"
            )

            # Convert RGBA to RGB if needed
            if image_array.ndim == 3 and image_array.shape[-1] == 4:
                image_array = image_array[:, :, :3]

            # Convert RGB to grayscale if needed (DICOM SC typically grayscale)
            if image_array.ndim == 3 and image_array.shape[-1] == 3:
                # Convert to grayscale using standard weights
                gray = (
                    0.299 * image_array[:, :, 0] +
                    0.587 * image_array[:, :, 1] +
                    0.114 * image_array[:, :, 2]
                )
                image_array = gray.astype(np.uint8)

            # Create DICOM dataset
            ds = Dataset()

            # File Meta Information
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.7"  # Secondary Capture
            file_meta.MediaStorageSOPInstanceUID = generate_uid()
            file_meta.TransferSyntaxUID = "1.2.840.10008.1.2.1"  # Explicit VR Little Endian
            file_meta.ImplementationClassUID = generate_uid()
            file_meta.ImplementationVersionName = "RITE-NOW-1.0"
            ds.file_meta = file_meta

            # Patient Module - copy from original if available
            if original_ds is not None:
                ds.PatientName = getattr(original_ds, "PatientName", "ANONYMOUS")
                ds.PatientID = getattr(original_ds, "PatientID", "000000")
                ds.PatientBirthDate = getattr(original_ds, "PatientBirthDate", "")
                ds.PatientSex = getattr(original_ds, "PatientSex", "")
            else:
                ds.PatientName = "ANONYMOUS"
                ds.PatientID = "000000"
                ds.PatientBirthDate = ""
                ds.PatientSex = ""

            # Study Module - copy from original if available
            if original_ds is not None:
                ds.StudyInstanceUID = getattr(original_ds, "StudyInstanceUID", generate_uid())
                ds.StudyDate = getattr(original_ds, "StudyDate", datetime.now().strftime("%Y%m%d"))
                ds.StudyTime = getattr(original_ds, "StudyTime", datetime.now().strftime("%H%M%S"))
                ds.ReferringPhysicianName = getattr(original_ds, "ReferringPhysicianName", "")
                ds.StudyID = getattr(original_ds, "StudyID", "1")
                ds.AccessionNumber = getattr(original_ds, "AccessionNumber", "")
            else:
                ds.StudyInstanceUID = generate_uid()
                ds.StudyDate = datetime.now().strftime("%Y%m%d")
                ds.StudyTime = datetime.now().strftime("%H%M%S")
                ds.ReferringPhysicianName = ""
                ds.StudyID = "1"
                ds.AccessionNumber = ""

            # Series Module
            ds.SeriesInstanceUID = generate_uid()
            ds.SeriesNumber = 9999
            ds.SeriesDescription = series_description
            ds.Modality = "OT"  # Other

            # SC Equipment Module
            ds.ConversionType = "WSD"  # Workstation

            # General Image Module
            ds.InstanceNumber = 1
            ds.ContentDate = datetime.now().strftime("%Y%m%d")
            ds.ContentTime = datetime.now().strftime("%H%M%S")

            # Image Pixel Module
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.Rows = image_array.shape[0]
            ds.Columns = image_array.shape[1]
            ds.BitsAllocated = 8
            ds.BitsStored = 8
            ds.HighBit = 7
            ds.PixelRepresentation = 0
            ds.PixelData = image_array.tobytes()

            # SOP Common Module
            ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
            ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID

            # Save DICOM file
            ds.is_little_endian = True
            ds.is_implicit_VR = False
            ds.save_as(str(output_path), write_like_original=False)

            file_size_kb = output_path.stat().st_size / 1024
            logger.info(
                f"Exported DICOM Secondary Capture to {output_path} "
                f"({file_size_kb:.2f} KB)"
            )

            return output_path

        except Exception as e:
            logger.error(f"DICOM Secondary Capture export failed: {e}", exc_info=True)
            raise ExportError(
                f"Failed to export DICOM Secondary Capture to {output_path}",
                context={"error": str(e), "image_shape": image_array.shape}
            )

    def build_affine(
        self,
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float],
        direction: np.ndarray
    ) -> np.ndarray:
        """
        Build 4x4 affine transformation matrix for NIfTI.

        Args:
            spacing: Voxel spacing in mm as (Z, Y, X)
            origin: Physical origin in mm as (X, Y, Z)
            direction: 3x3 direction cosine matrix

        Returns:
            4x4 affine matrix
        """
        # Create scaling matrix
        scale = np.diag([spacing[2], spacing[1], spacing[0], 1.0])  # X, Y, Z order

        # Create rotation matrix (direction cosines)
        rotation = np.eye(4)
        rotation[:3, :3] = direction

        # Create translation matrix
        translation = np.eye(4)
        translation[:3, 3] = origin

        # Combine: affine = translation @ rotation @ scale
        affine = translation @ rotation @ scale

        return affine

    def validate_output_path(
        self,
        output_path: Path,
        expected_extension: str
    ) -> Path:
        """
        Validate and prepare output path.

        Args:
            output_path: Requested output path
            expected_extension: Expected file extension (e.g., ".nii.gz")

        Returns:
            Validated Path object with parent directories created

        Raises:
            ExportError: If path is invalid
        """
        try:
            output_path = Path(output_path)

            # Ensure proper extension
            if not str(output_path).endswith(expected_extension):
                output_path = output_path.with_suffix(expected_extension)

            # Create parent directory
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Check write permissions
            if output_path.exists() and not output_path.is_file():
                raise ValueError(f"Output path exists but is not a file: {output_path}")

            return output_path

        except Exception as e:
            logger.error(f"Output path validation failed: {e}", exc_info=True)
            raise ExportError(
                f"Invalid output path: {output_path}",
                context={"error": str(e)}
            )


__all__ = ["Exporter"]
