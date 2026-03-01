"""
Tests for digital subtraction engine.

Tests cover:
- Subtraction output is non-negative (clipped)
- Identical volumes produce zero subtraction
- Contrast enhancement produces positive values
- Overlay slice shape is (H, W, 4) RGBA
- Color channel assignment (arterial=red, venous=blue)
- Window/level application
"""

import pytest
import numpy as np


class DigitalSubtractionEngine:
    """Mock digital subtraction engine for testing."""

    COLOR_MAP = {
        'arterial': np.array([255, 0, 0], dtype=np.uint8),
        'venous': np.array([0, 0, 255], dtype=np.uint8)
    }

    def compute_subtraction(
        self,
        noncontrast: np.ndarray,
        registered_contrast: np.ndarray
    ) -> np.ndarray:
        """Subtract noncontrast from contrast, clip to >= 0."""
        subtracted = registered_contrast.astype(np.float32) - noncontrast.astype(np.float32)
        return np.clip(subtracted, 0, None)

    def create_overlay_slice(
        self,
        noncontrast_slice: np.ndarray,
        arterial_sub: np.ndarray = None,
        venous_sub: np.ndarray = None,
        window_center: float = 40.0,
        window_width: float = 400.0,
        enhancement_window: float = 200.0,
        mode: str = 'dual'
    ) -> np.ndarray:
        """Create RGBA overlay for 2D slice."""
        h, w = noncontrast_slice.shape

        # Base grayscale
        gray = self._apply_window(noncontrast_slice, window_center, window_width)
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = gray
        rgba[:, :, 1] = gray
        rgba[:, :, 2] = gray
        rgba[:, :, 3] = 255

        # Arterial overlay (red)
        if arterial_sub is not None and mode in ('arterial_only', 'dual'):
            intensity = np.clip(arterial_sub / enhancement_window, 0, 1)
            rgba[:, :, 0] = np.clip(
                rgba[:, :, 0].astype(np.float32) + intensity * 255 * 0.6, 0, 255
            ).astype(np.uint8)

        # Venous overlay (blue)
        if venous_sub is not None and mode in ('venous_only', 'dual'):
            intensity = np.clip(venous_sub / enhancement_window, 0, 1)
            rgba[:, :, 2] = np.clip(
                rgba[:, :, 2].astype(np.float32) + intensity * 255 * 0.6, 0, 255
            ).astype(np.uint8)

        return rgba

    def _apply_window(
        self, image: np.ndarray, center: float, width: float
    ) -> np.ndarray:
        """Apply window/level to produce 8-bit grayscale."""
        lower = center - width / 2
        upper = center + width / 2
        windowed = np.clip((image - lower) / (upper - lower) * 255, 0, 255)
        return windowed.astype(np.uint8)


# Tests

def test_subtraction_nonnegative():
    """Test that subtraction output is always >= 0."""
    engine = DigitalSubtractionEngine()

    nc = np.random.randn(64, 128, 128).astype(np.float32) * 100 + 40
    contrast = np.random.randn(64, 128, 128).astype(np.float32) * 100 + 80

    subtracted = engine.compute_subtraction(nc, contrast)

    # All values should be >= 0
    assert np.all(subtracted >= 0)


def test_subtraction_zero_for_identical(sample_volume):
    """Test that identical volumes produce all-zero subtraction."""
    engine = DigitalSubtractionEngine()

    subtracted = engine.compute_subtraction(sample_volume, sample_volume)

    # Should be all zeros
    assert np.allclose(subtracted, 0)


def test_subtraction_positive_for_enhancement(sample_volume):
    """Test that enhanced regions produce positive subtraction values."""
    engine = DigitalSubtractionEngine()

    # Add enhancement to contrast volume
    contrast = sample_volume.copy()
    contrast[:, 60:70, 40:50] += 200  # Enhanced region

    subtracted = engine.compute_subtraction(sample_volume, contrast)

    # Enhanced region should have positive values
    enhanced_region = subtracted[:, 60:70, 40:50]
    assert np.mean(enhanced_region) > 100


def test_overlay_slice_shape():
    """Test that overlay output is (H, W, 4) RGBA."""
    engine = DigitalSubtractionEngine()

    nc_slice = np.ones((128, 128), dtype=np.float32) * 40
    art_sub = np.zeros((128, 128), dtype=np.float32)
    art_sub[50:70, 40:60] = 150

    overlay = engine.create_overlay_slice(nc_slice, arterial_sub=art_sub, mode='arterial_only')

    assert overlay.shape == (128, 128, 4)
    assert overlay.dtype == np.uint8


def test_overlay_arterial_only():
    """Test arterial-only mode enhances red channel."""
    engine = DigitalSubtractionEngine()

    nc_slice = np.ones((128, 128), dtype=np.float32) * 40
    art_sub = np.zeros((128, 128), dtype=np.float32)
    art_sub[50:70, 40:60] = 150  # Arterial enhancement

    overlay = engine.create_overlay_slice(
        nc_slice,
        arterial_sub=art_sub,
        venous_sub=None,
        mode='arterial_only'
    )

    # Enhanced region should have elevated red channel
    red_channel = overlay[60, 50, 0]
    blue_channel = overlay[60, 50, 2]

    assert red_channel > blue_channel  # Red should dominate


def test_overlay_venous_only():
    """Test venous-only mode enhances blue channel."""
    engine = DigitalSubtractionEngine()

    nc_slice = np.ones((128, 128), dtype=np.float32) * 40
    ven_sub = np.zeros((128, 128), dtype=np.float32)
    ven_sub[50:70, 40:60] = 120  # Venous enhancement

    overlay = engine.create_overlay_slice(
        nc_slice,
        arterial_sub=None,
        venous_sub=ven_sub,
        mode='venous_only'
    )

    # Enhanced region should have elevated blue channel
    red_channel = overlay[60, 50, 0]
    blue_channel = overlay[60, 50, 2]

    assert blue_channel > red_channel  # Blue should dominate


def test_overlay_dual():
    """Test dual mode with both arterial and venous enhancement."""
    engine = DigitalSubtractionEngine()

    nc_slice = np.ones((128, 128), dtype=np.float32) * 40

    # Arterial enhancement in one region
    art_sub = np.zeros((128, 128), dtype=np.float32)
    art_sub[30:50, 40:60] = 180

    # Venous enhancement in another region
    ven_sub = np.zeros((128, 128), dtype=np.float32)
    ven_sub[70:90, 40:60] = 140

    overlay = engine.create_overlay_slice(
        nc_slice,
        arterial_sub=art_sub,
        venous_sub=ven_sub,
        mode='dual'
    )

    # Arterial region: red should dominate
    assert overlay[40, 50, 0] > overlay[40, 50, 2]

    # Venous region: blue should dominate
    assert overlay[80, 50, 2] > overlay[80, 50, 0]


def test_apply_window():
    """Test window/level produces correct 8-bit output."""
    engine = DigitalSubtractionEngine()

    # Create test image with known HU values
    image = np.array([[-200, 0, 40, 100, 200, 400]], dtype=np.float32)

    windowed = engine._apply_window(image, center=40, width=400)

    # Window: -160 to 240
    # -200 → 0 (below window)
    # 0 → ~102
    # 40 → 127 (center)
    # 100 → ~165
    # 200 → ~230
    # 400 → 255 (above window)

    assert windowed.dtype == np.uint8
    assert windowed[0, 0] == 0  # Below window
    assert 120 <= windowed[0, 2] <= 135  # Center
    assert windowed[0, 5] == 255  # Above window


def test_overlay_alpha_channel():
    """Test that alpha channel is set to 255 (opaque)."""
    engine = DigitalSubtractionEngine()

    nc_slice = np.ones((64, 64), dtype=np.float32) * 40

    overlay = engine.create_overlay_slice(nc_slice)

    # All alpha values should be 255
    assert np.all(overlay[:, :, 3] == 255)


def test_subtraction_preserves_shape(sample_volume):
    """Test that subtraction preserves input shape."""
    engine = DigitalSubtractionEngine()

    contrast = sample_volume + 80

    subtracted = engine.compute_subtraction(sample_volume, contrast)

    assert subtracted.shape == sample_volume.shape


def test_overlay_mixed_enhancement():
    """Test overlay with overlapping arterial and venous enhancement (purple)."""
    engine = DigitalSubtractionEngine()

    nc_slice = np.ones((128, 128), dtype=np.float32) * 40

    # Both arterial and venous in same region
    art_sub = np.zeros((128, 128), dtype=np.float32)
    art_sub[50:70, 40:60] = 160

    ven_sub = np.zeros((128, 128), dtype=np.float32)
    ven_sub[50:70, 40:60] = 130

    overlay = engine.create_overlay_slice(
        nc_slice,
        arterial_sub=art_sub,
        venous_sub=ven_sub,
        mode='dual'
    )

    # Overlapping region should have both red and blue elevated (purple)
    red = overlay[60, 50, 0]
    green = overlay[60, 50, 1]
    blue = overlay[60, 50, 2]

    # Both red and blue should be elevated above green
    assert red > green
    assert blue > green
