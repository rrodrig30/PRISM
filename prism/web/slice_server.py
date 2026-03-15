"""
2D slice image serving for web viewer.

Renders CT slices as PNG images with window/level adjustment, optional
segmentation overlay, and digital subtraction color coding.
"""

import io
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from prism.core.config import config
from prism.core.logging import get_logger
from prism.db.models import PatientStudy, Phase
from prism.imaging.preprocessing import apply_window_level
from prism.imaging.subtraction import DigitalSubtractionEngine

logger = get_logger(__name__)


class SliceServer:
    """
    Serves 2D slice images for browser-based viewer.

    Renders slices with:
    - Window/level adjustment for optimal contrast
    - Optional segmentation mask overlay with colored transparency
    - Optional digital subtraction color overlay (arterial=red, venous=blue)
    - PNG encoding for efficient transfer

    Implements LRU caching for frequently accessed slices to improve
    scrolling performance.
    """

    def __init__(self, cache_size: int = 50):
        """
        Initialize slice server.

        Args:
            cache_size: Number of recent slices to cache (per study).
        """
        self.cache_size = cache_size
        self._cache = {}
        self._cache_order = []
        self.subtraction_engine = DigitalSubtractionEngine()

    def get_slice(
        self,
        study: PatientStudy,
        phase: Phase,
        slice_index: int,
        window_center: float = 40.0,
        window_width: float = 400.0,
        overlay_mode: Optional[str] = None,
    ) -> bytes:
        """
        Render and return a 2D slice as PNG bytes.

        Args:
            study: PatientStudy object containing volume data.
            phase: Phase to render.
            slice_index: Z-axis slice index.
            window_center: Window center in HU (default 40 for soft tissue).
            window_width: Window width in HU (default 400).
            overlay_mode: Optional overlay mode:
                - 'segmentation': Show segmentation mask overlay
                - 'subtraction_arterial': Show arterial subtraction
                - 'subtraction_venous': Show venous subtraction
                - 'subtraction_dual': Show both phases (arterial=red, venous=blue)
                - None: No overlay

        Returns:
            PNG image bytes.

        Raises:
            ValueError: If phase not available or slice index out of range.
        """
        # Check cache
        cache_key = (
            phase.value,
            slice_index,
            window_center,
            window_width,
            overlay_mode,
        )

        if cache_key in self._cache:
            logger.debug(f"Cache hit for slice {slice_index} phase {phase.value}")
            return self._cache[cache_key]

        # Get volume data (prefer interpolated)
        volume = study.get_phase_volume(phase, use_interpolated=True)
        if volume is None:
            volume = study.get_phase_volume(phase, use_interpolated=False)

        if volume is None:
            raise ValueError(f"Phase not available: {phase.value}")

        # Validate slice index
        if not 0 <= slice_index < volume.shape[0]:
            raise ValueError(
                f"Slice index {slice_index} out of range [0, {volume.shape[0]})"
            )

        # Extract slice
        slice_2d = volume[slice_index, :, :]

        # Render based on overlay mode
        if overlay_mode is None:
            # Simple grayscale
            image_array = self._render_grayscale(slice_2d, window_center, window_width)

        elif overlay_mode == "segmentation":
            # Grayscale + segmentation overlay
            image_array = self._render_with_segmentation(
                study, slice_2d, slice_index, window_center, window_width
            )

        elif overlay_mode in (
            "subtraction_arterial",
            "subtraction_venous",
            "subtraction_dual",
        ):
            # Grayscale + digital subtraction color overlay
            image_array = self._render_with_subtraction(
                study, phase, slice_index, window_center, window_width, overlay_mode
            )

        else:
            raise ValueError(f"Unknown overlay mode: {overlay_mode}")

        # Encode as PNG
        png_bytes = self._encode_png(image_array)

        # Update cache
        self._update_cache(cache_key, png_bytes)

        return png_bytes

    def _render_grayscale(
        self, slice_2d: np.ndarray, window_center: float, window_width: float
    ) -> np.ndarray:
        """
        Render grayscale slice with window/level.

        Args:
            slice_2d: 2D numpy array in HU.
            window_center: Window center.
            window_width: Window width.

        Returns:
            RGB array (H, W, 3) as uint8.
        """
        # Apply window/level
        windowed = apply_window_level(slice_2d, window_center, window_width)

        # Convert to RGB (grayscale in all channels)
        rgb = np.stack([windowed] * 3, axis=-1)

        return rgb

    def _render_with_segmentation(
        self,
        study: PatientStudy,
        slice_2d: np.ndarray,
        slice_index: int,
        window_center: float,
        window_width: float,
    ) -> np.ndarray:
        """
        Render slice with segmentation mask overlay.

        Args:
            study: PatientStudy containing segmentation mask.
            slice_2d: 2D numpy array in HU.
            slice_index: Z-axis slice index.
            window_center: Window center.
            window_width: Window width.

        Returns:
            RGBA array (H, W, 4) as uint8.
        """
        # Base grayscale
        windowed = apply_window_level(slice_2d, window_center, window_width)

        # Get mask slice (use edited mask if available)
        mask_volume = study.edited_mask if study.edited_mask is not None else (
            study.segmentation.mask if study.segmentation else None
        )

        if mask_volume is None or slice_index >= mask_volume.shape[0]:
            # No mask available - return grayscale RGB
            return np.stack([windowed] * 3, axis=-1)

        mask_slice = mask_volume[slice_index, :, :]

        # Create RGBA output
        h, w = windowed.shape
        rgba = np.zeros((h, w, 4), dtype=np.uint8)

        # Base grayscale in RGB channels
        rgba[:, :, 0] = windowed
        rgba[:, :, 1] = windowed
        rgba[:, :, 2] = windowed
        rgba[:, :, 3] = 255

        # Define label colors (from config or defaults)
        label_colors = {
            1: (255, 0, 0),      # Kidney left - red
            2: (0, 255, 0),      # Kidney right - green
            10: (255, 255, 0),   # Tumor - yellow (from config.MASK_TUMOR_LABEL)
        }

        # Apply colored overlay for each label
        for label, color in label_colors.items():
            label_mask = mask_slice == label
            if np.any(label_mask):
                # Blend color with alpha transparency
                alpha = 0.4
                rgba[label_mask, 0] = np.clip(
                    rgba[label_mask, 0] * (1 - alpha) + color[0] * alpha, 0, 255
                ).astype(np.uint8)
                rgba[label_mask, 1] = np.clip(
                    rgba[label_mask, 1] * (1 - alpha) + color[1] * alpha, 0, 255
                ).astype(np.uint8)
                rgba[label_mask, 2] = np.clip(
                    rgba[label_mask, 2] * (1 - alpha) + color[2] * alpha, 0, 255
                ).astype(np.uint8)

        return rgba[:, :, :3]  # Return RGB (drop alpha)

    def _render_with_subtraction(
        self,
        study: PatientStudy,
        phase: Phase,
        slice_index: int,
        window_center: float,
        window_width: float,
        mode: str,
    ) -> np.ndarray:
        """
        Render pure digital subtraction image.

        Black background with only contrast enhancement visible.
        Arterial enhancement in red, venous in blue, overlap in purple.
        This is standard DSA display — no anatomy base layer.

        Args:
            study: PatientStudy containing subtraction maps.
            phase: Current phase being viewed.
            slice_index: Z-axis slice index.
            window_center: Window center (unused for pure subtraction).
            window_width: Window width (unused for pure subtraction).
            mode: Subtraction mode ('subtraction_arterial',
                  'subtraction_venous', 'subtraction_dual').

        Returns:
            RGB array (H, W, 3) as uint8.
        """
        # Get subtraction slices
        arterial_sub = None
        venous_sub = None

        if mode in ("subtraction_arterial", "subtraction_dual"):
            if Phase.ARTERIAL in study.subtraction_maps:
                art_volume = study.subtraction_maps[Phase.ARTERIAL]
                if slice_index < art_volume.shape[0]:
                    arterial_sub = art_volume[slice_index, :, :]

        if mode in ("subtraction_venous", "subtraction_dual"):
            if Phase.VENOUS in study.subtraction_maps:
                ven_volume = study.subtraction_maps[Phase.VENOUS]
                if slice_index < ven_volume.shape[0]:
                    venous_sub = ven_volume[slice_index, :, :]

        if arterial_sub is None and venous_sub is None:
            raise ValueError("No subtraction maps available for rendering")

        # Get noncontrast slice for body mask derivation
        nc_slice = None
        if Phase.NONCONTRAST in study.interpolated_phases:
            nc_volume = study.interpolated_phases[Phase.NONCONTRAST]
            if slice_index < nc_volume.shape[0]:
                nc_slice = nc_volume[slice_index, :, :]

        # Map overlay mode names to engine mode names
        engine_mode_map = {
            "subtraction_arterial": "arterial_only",
            "subtraction_venous": "venous_only",
            "subtraction_dual": "dual",
        }

        # Pure DSA rendering — black background, enhancement only
        rgb = self.subtraction_engine.create_subtraction_slice(
            arterial_sub=arterial_sub,
            venous_sub=venous_sub,
            noncontrast_slice=nc_slice,
            enhancement_window=config.SUB_ENHANCEMENT_WINDOW,
            mode=engine_mode_map.get(mode, "dual"),
        )

        return rgb

    def _encode_png(self, image_array: np.ndarray) -> bytes:
        """
        Encode numpy array as PNG bytes.

        Args:
            image_array: RGB or RGBA array as uint8.

        Returns:
            PNG image bytes.
        """
        # Convert to PIL Image
        if image_array.shape[-1] == 3:
            mode = "RGB"
        elif image_array.shape[-1] == 4:
            mode = "RGBA"
        else:
            raise ValueError(f"Invalid array shape: {image_array.shape}")

        image = Image.fromarray(image_array, mode=mode)

        # Encode to PNG in memory
        buffer = io.BytesIO()
        image.save(buffer, format="PNG", optimize=True)
        buffer.seek(0)

        return buffer.getvalue()

    def _update_cache(self, cache_key: Tuple, png_bytes: bytes) -> None:
        """
        Update LRU cache with new slice.

        Args:
            cache_key: Cache key tuple.
            png_bytes: PNG image bytes to cache.
        """
        # Add to cache
        self._cache[cache_key] = png_bytes
        self._cache_order.append(cache_key)

        # Evict oldest if over limit
        if len(self._cache_order) > self.cache_size:
            oldest_key = self._cache_order.pop(0)
            if oldest_key in self._cache:
                del self._cache[oldest_key]

    def clear_cache(self) -> None:
        """Clear the slice cache."""
        self._cache.clear()
        self._cache_order.clear()


# Export main class
__all__ = ["SliceServer"]
