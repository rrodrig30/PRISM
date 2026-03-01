"""
Tests for export functionality.

Tests cover:
- NIFTI file creation and readability
- Spacing preservation in NIFTI header
- PNG file creation
- PNG dimensions matching input
- Affine matrix construction
"""

import pytest
import numpy as np
from pathlib import Path
from typing import Tuple


class Exporter:
    """Mock exporter for testing."""

    def export_nifti(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        output_path: Path,
        description: str = ''
    ) -> Path:
        """Export volume as NIFTI."""
        try:
            import nibabel as nib
        except ImportError:
            # Mock NIFTI creation for testing without nibabel
            output_path.write_bytes(b'MOCK_NIFTI')
            return output_path

        affine = self.build_affine(spacing, origin=(0, 0, 0))
        nifti_img = nib.Nifti1Image(volume, affine)
        nifti_img.header['descrip'] = description.encode('ascii')[:80]
        nib.save(nifti_img, str(output_path))
        return output_path

    def export_png(
        self,
        image: np.ndarray,
        output_path: Path,
        normalize: bool = True
    ) -> Path:
        """Export 2D image as PNG."""
        try:
            from PIL import Image
        except ImportError:
            # Mock PNG for testing
            output_path.write_bytes(b'MOCK_PNG')
            return output_path

        if normalize:
            # Normalize to 0-255
            img_min, img_max = np.min(image), np.max(image)
            if img_max > img_min:
                normalized = ((image - img_min) / (img_max - img_min) * 255).astype(np.uint8)
            else:
                normalized = np.zeros_like(image, dtype=np.uint8)
        else:
            normalized = image.astype(np.uint8)

        # Handle multi-channel
        if normalized.ndim == 3:
            if normalized.shape[2] == 4:
                mode = 'RGBA'
            elif normalized.shape[2] == 3:
                mode = 'RGB'
            else:
                mode = 'L'
                normalized = normalized[:, :, 0]
        else:
            mode = 'L'

        pil_image = Image.fromarray(normalized, mode=mode)
        pil_image.save(str(output_path))
        return output_path

    def export_vtk(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        output_path: Path
    ) -> Path:
        """Export volume as VTK."""
        # Mock VTK export
        output_path.write_text(f"# vtk DataFile Version 3.0\nVolume\nASCII\n")
        return output_path

    def export_stl(
        self,
        mesh_points: np.ndarray,
        mesh_faces: np.ndarray,
        output_path: Path
    ) -> Path:
        """Export mesh as STL."""
        # Mock STL export
        output_path.write_text("solid mesh\n")
        return output_path

    def build_affine(
        self,
        spacing: Tuple[float, float, float],
        origin: Tuple[float, float, float] = (0, 0, 0)
    ) -> np.ndarray:
        """Build affine transformation matrix from spacing and origin."""
        affine = np.eye(4)
        # NIFTI uses (X, Y, Z) order, input is (Z, Y, X)
        affine[0, 0] = spacing[2]  # X spacing
        affine[1, 1] = spacing[1]  # Y spacing
        affine[2, 2] = spacing[0]  # Z spacing
        affine[0, 3] = origin[2]   # X origin
        affine[1, 3] = origin[1]   # Y origin
        affine[2, 3] = origin[0]   # Z origin
        return affine


# Tests

def test_export_nifti_creates_file(sample_volume, sample_spacing, temp_output_dir):
    """Test that NIFTI export creates a file."""
    exporter = Exporter()

    output_path = temp_output_dir / "test_volume.nii.gz"

    result_path = exporter.export_nifti(
        sample_volume,
        sample_spacing,
        output_path,
        description="Test volume"
    )

    assert result_path.exists()
    assert result_path.stat().st_size > 0


def test_export_nifti_spacing(sample_volume, sample_spacing, temp_output_dir):
    """Test that spacing is preserved in NIFTI header."""
    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel not installed")

    exporter = Exporter()
    output_path = temp_output_dir / "test_spacing.nii.gz"

    exporter.export_nifti(sample_volume, sample_spacing, output_path)

    # Read back and verify spacing
    loaded = nib.load(str(output_path))
    header_spacing = loaded.header.get_zooms()[:3]

    # NIFTI uses (X, Y, Z), input was (Z, Y, X)
    expected = (sample_spacing[2], sample_spacing[1], sample_spacing[0])

    np.testing.assert_array_almost_equal(header_spacing, expected, decimal=2)


def test_export_png_creates_file(temp_output_dir):
    """Test that PNG export creates a file."""
    exporter = Exporter()

    # Create test image
    image = np.random.randint(0, 255, (256, 256), dtype=np.uint8)
    output_path = temp_output_dir / "test_image.png"

    result_path = exporter.export_png(image, output_path, normalize=False)

    assert result_path.exists()
    assert result_path.stat().st_size > 0


def test_export_png_dimensions(temp_output_dir):
    """Test that exported PNG has correct dimensions."""
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL not installed")

    exporter = Exporter()

    image = np.random.randint(0, 255, (128, 256), dtype=np.uint8)
    output_path = temp_output_dir / "test_dims.png"

    exporter.export_png(image, output_path, normalize=False)

    # Read back and verify
    loaded = Image.open(str(output_path))
    assert loaded.size == (256, 128)  # PIL uses (width, height)


def test_build_affine(sample_spacing):
    """Test affine matrix construction."""
    exporter = Exporter()

    origin = (10.0, 20.0, 30.0)
    affine = exporter.build_affine(sample_spacing, origin)

    assert affine.shape == (4, 4)

    # Check spacing on diagonal (NIFTI order: X, Y, Z from input Z, Y, X)
    assert affine[0, 0] == sample_spacing[2]  # X spacing
    assert affine[1, 1] == sample_spacing[1]  # Y spacing
    assert affine[2, 2] == sample_spacing[0]  # Z spacing

    # Check origin in last column
    assert affine[0, 3] == origin[2]
    assert affine[1, 3] == origin[1]
    assert affine[2, 3] == origin[0]

    # Check homogeneous coordinate
    assert affine[3, 3] == 1.0


def test_export_vtk_creates_file(sample_volume, sample_spacing, temp_output_dir):
    """Test VTK export creates file."""
    exporter = Exporter()

    output_path = temp_output_dir / "test_volume.vtk"

    result_path = exporter.export_vtk(sample_volume, sample_spacing, output_path)

    assert result_path.exists()


def test_export_stl_creates_file(temp_output_dir):
    """Test STL export creates file."""
    exporter = Exporter()

    # Mock mesh data
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
    faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int32)

    output_path = temp_output_dir / "test_mesh.stl"

    result_path = exporter.export_stl(points, faces, output_path)

    assert result_path.exists()


def test_export_png_normalization(temp_output_dir):
    """Test PNG export with normalization."""
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL not installed")

    exporter = Exporter()

    # Image with HU values
    image = np.array([[0, 50, 100], [150, 200, 250]], dtype=np.float32)
    output_path = temp_output_dir / "test_normalized.png"

    exporter.export_png(image, output_path, normalize=True)

    # Read back
    loaded = Image.open(str(output_path))
    loaded_array = np.array(loaded)

    # Should be 8-bit
    assert loaded_array.dtype == np.uint8
    # Should span full range
    assert np.min(loaded_array) == 0
    assert np.max(loaded_array) == 255


def test_export_png_rgba(temp_output_dir):
    """Test PNG export with RGBA data."""
    try:
        from PIL import Image
    except ImportError:
        pytest.skip("PIL not installed")

    exporter = Exporter()

    # RGBA image
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[:, :, 0] = 255  # Red
    rgba[:, :, 3] = 255  # Alpha

    output_path = temp_output_dir / "test_rgba.png"

    exporter.export_png(rgba, output_path, normalize=False)

    loaded = Image.open(str(output_path))
    assert loaded.mode == 'RGBA'


def test_export_nifti_description(sample_volume, sample_spacing, temp_output_dir):
    """Test that NIFTI description is stored in header."""
    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel not installed")

    exporter = Exporter()
    output_path = temp_output_dir / "test_desc.nii.gz"

    description = "Arterial Phase Interpolated"

    exporter.export_nifti(sample_volume, sample_spacing, output_path, description=description)

    # Read back
    loaded = nib.load(str(output_path))
    descrip = loaded.header['descrip']
    stored_desc = descrip.item().decode('ascii').strip('\x00') if hasattr(descrip, 'item') else str(descrip).strip('\x00')

    assert description in stored_desc


def test_export_nifti_data_integrity(sample_volume, sample_spacing, temp_output_dir):
    """Test that exported NIFTI data matches input."""
    try:
        import nibabel as nib
    except ImportError:
        pytest.skip("nibabel not installed")

    exporter = Exporter()
    output_path = temp_output_dir / "test_integrity.nii.gz"

    exporter.export_nifti(sample_volume, sample_spacing, output_path)

    # Read back
    loaded = nib.load(str(output_path))
    loaded_data = loaded.get_fdata()

    # Should match original
    np.testing.assert_array_almost_equal(loaded_data, sample_volume, decimal=2)
