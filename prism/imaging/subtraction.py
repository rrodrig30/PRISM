"""
PRISM Digital Subtraction Engine

Compute digital subtraction maps and color-coded overlays.
Subtracts noncontrast baseline from registered contrast phases.
"""

from typing import Optional, Tuple

import numpy as np

from prism.core.config import config
from prism.core.logging import get_logger
from prism.core.exceptions import SubtractionError
from prism.db.models import Phase

logger = get_logger(__name__)


class DigitalSubtractionEngine:
    """
    Compute digital subtraction maps and color-coded overlays.

    Subtracts the noncontrast volume from each registered contrast phase
    to isolate the contrast enhancement signal. Results are encoded into
    color channels:
      - Arterial enhancement → Red
      - Venous enhancement   → Blue
      - Noncontrast anatomy  → Grayscale base layer

    Modes:
      - 'arterial_only': grayscale + red overlay
      - 'venous_only':   grayscale + blue overlay
      - 'dual':          grayscale + red + blue (mixed enhancement → purple/magenta)

    All windowing and opacity parameters are loaded from .env configuration.
    """

    COLOR_MAP = {
        Phase.ARTERIAL: np.array([255, 0, 0], dtype=np.uint8),    # Red
        Phase.VENOUS:   np.array([0, 0, 255], dtype=np.uint8),    # Blue
    }

    def __init__(self):
        """Initialize digital subtraction engine with configuration."""
        self.window_center = config.SUB_WINDOW_CENTER
        self.window_width = config.SUB_WINDOW_WIDTH
        self.enhancement_window = config.SUB_ENHANCEMENT_WINDOW
        self.noise_threshold = config.SUB_NOISE_THRESHOLD
        self.overlay_opacity = config.SUB_OVERLAY_OPACITY
        self.default_mode = config.SUB_DEFAULT_MODE

        logger.info(
            f"DigitalSubtractionEngine initialized: "
            f"window={self.window_center}±{self.window_width/2}, "
            f"enhancement_window={self.enhancement_window}, "
            f"noise_threshold={self.noise_threshold}, "
            f"opacity={self.overlay_opacity}"
        )

    def compute_subtraction(
        self,
        noncontrast: np.ndarray,
        registered_contrast: np.ndarray
    ) -> np.ndarray:
        """
        Subtract noncontrast from registered contrast phase.

        Args:
            noncontrast: Noncontrast baseline volume (Z, Y, X) in HU
            registered_contrast: Registered contrast phase volume (Z, Y, X) in HU

        Returns:
            Enhancement array (clipped >= 0) with same shape

        Raises:
            SubtractionError: If shapes don't match
        """
        if noncontrast.shape != registered_contrast.shape:
            raise SubtractionError(
                f"Volume shape mismatch: noncontrast {noncontrast.shape} "
                f"vs contrast {registered_contrast.shape}"
            )

        logger.debug(
            f"Computing subtraction for volumes of shape {noncontrast.shape}"
        )

        # Compute enhancement (contrast - baseline)
        subtracted = (
            registered_contrast.astype(np.float32) -
            noncontrast.astype(np.float32)
        )

        # Clip negative values (tissue attenuation should only increase with contrast)
        enhancement = np.clip(subtracted, 0, None)

        mean_enhancement = np.mean(enhancement[enhancement > 0])
        max_enhancement = np.max(enhancement)

        logger.info(
            f"Enhancement statistics: mean={mean_enhancement:.1f} HU, "
            f"max={max_enhancement:.1f} HU"
        )

        return enhancement

    def create_subtraction_slice(
        self,
        arterial_sub: Optional[np.ndarray] = None,
        venous_sub: Optional[np.ndarray] = None,
        noncontrast_slice: Optional[np.ndarray] = None,
        enhancement_window: Optional[float] = None,
        noise_threshold: Optional[float] = None,
        mode: Optional[str] = None
    ) -> np.ndarray:
        """
        Create pure digital subtraction image for a single 2D slice.

        Renders only the contrast enhancement on a black background.
        No anatomy base layer. This is the standard DSA display:
          - Arterial enhancement → Red channel brightness
          - Venous enhancement  → Blue channel brightness
          - Both present        → Purple/magenta (red + blue)

        A noise threshold suppresses low-level misregistration artifacts.
        An eroded body mask (derived from the noncontrast slice) removes
        skin-edge and tissue-boundary artifacts from density transitions.

        Args:
            arterial_sub: Arterial subtraction slice (H, W) in HU, may be None
            venous_sub: Venous subtraction slice (H, W) in HU, may be None
            noncontrast_slice: Noncontrast anatomy slice (H, W) in HU for
                body mask derivation. If None, no body mask is applied.
            enhancement_window: Max enhancement HU for brightness scaling.
                If None, uses config.
            noise_threshold: Minimum enhancement HU to display. Values below
                this are suppressed to black. If None, uses config.
            mode: 'arterial_only', 'venous_only', or 'dual'. If None, uses config.

        Returns:
            RGB array (H, W, 3) as uint8, black background with colored enhancement

        Raises:
            SubtractionError: If inputs are invalid or both slices are None
        """
        from scipy.ndimage import binary_erosion

        if enhancement_window is None:
            enhancement_window = self.enhancement_window
        if noise_threshold is None:
            noise_threshold = self.noise_threshold
        if mode is None:
            mode = self.default_mode

        if mode not in ('arterial_only', 'venous_only', 'dual'):
            raise SubtractionError(
                f"Invalid subtraction mode: {mode}. "
                f"Must be 'arterial_only', 'venous_only', or 'dual'."
            )

        # Determine shape from available input
        ref = arterial_sub if arterial_sub is not None else venous_sub
        if ref is None:
            raise SubtractionError(
                "At least one subtraction slice must be provided"
            )
        h, w = ref.shape

        # Build body mask: erode to remove skin-edge artifacts
        # Body = HU > -200 (soft tissue); erode by 5 pixels to clear
        # the skin boundary where misregistration creates large artifacts
        body_mask = None
        if noncontrast_slice is not None:
            body_mask = noncontrast_slice > -200
            body_mask = binary_erosion(body_mask, iterations=5)

        # Start with black background — only enhancement produces brightness
        rgb = np.zeros((h, w, 3), dtype=np.uint8)

        # Arterial enhancement → red channel
        if arterial_sub is not None and mode in ('arterial_only', 'dual'):
            if arterial_sub.shape != (h, w):
                raise SubtractionError(
                    f"Arterial subtraction shape {arterial_sub.shape} "
                    f"does not match expected shape {(h, w)}"
                )
            thresholded = arterial_sub.astype(np.float32)
            thresholded[thresholded < noise_threshold] = 0
            if body_mask is not None:
                thresholded[~body_mask] = 0
            intensity = np.clip(
                (thresholded - noise_threshold) /
                (enhancement_window - noise_threshold),
                0, 1
            )
            rgb[:, :, 0] = (intensity * 255).astype(np.uint8)

        # Venous enhancement → blue channel
        if venous_sub is not None and mode in ('venous_only', 'dual'):
            if venous_sub.shape != (h, w):
                raise SubtractionError(
                    f"Venous subtraction shape {venous_sub.shape} "
                    f"does not match expected shape {(h, w)}"
                )
            thresholded = venous_sub.astype(np.float32)
            thresholded[thresholded < noise_threshold] = 0
            if body_mask is not None:
                thresholded[~body_mask] = 0
            intensity = np.clip(
                (thresholded - noise_threshold) /
                (enhancement_window - noise_threshold),
                0, 1
            )
            rgb[:, :, 2] = (intensity * 255).astype(np.uint8)

        return rgb

    def create_overlay_slice(
        self,
        noncontrast_slice: np.ndarray,
        arterial_sub: Optional[np.ndarray] = None,
        venous_sub: Optional[np.ndarray] = None,
        window_center: Optional[float] = None,
        window_width: Optional[float] = None,
        enhancement_window: Optional[float] = None,
        mode: Optional[str] = None
    ) -> np.ndarray:
        """
        Create RGBA overlay image for a single 2D slice.

        Renders the noncontrast anatomy as a grayscale base with
        color-coded enhancement overlaid. Use create_subtraction_slice()
        for pure DSA (black background, enhancement only).

        Args:
            noncontrast_slice: Base anatomy slice (H, W) in HU
            arterial_sub: Arterial subtraction slice (H, W), may be None
            venous_sub: Venous subtraction slice (H, W), may be None
            window_center: Window center for base grayscale. If None, uses config.
            window_width: Window width for base grayscale. If None, uses config.
            enhancement_window: Max enhancement value for color scaling. If None, uses config.
            mode: 'arterial_only', 'venous_only', or 'dual'. If None, uses config.

        Returns:
            RGBA array (H, W, 4) as uint8

        Raises:
            SubtractionError: If inputs are invalid
        """
        if window_center is None:
            window_center = self.window_center
        if window_width is None:
            window_width = self.window_width
        if enhancement_window is None:
            enhancement_window = self.enhancement_window
        if mode is None:
            mode = self.default_mode

        if mode not in ('arterial_only', 'venous_only', 'dual'):
            raise SubtractionError(
                f"Invalid overlay mode: {mode}. "
                f"Must be 'arterial_only', 'venous_only', or 'dual'."
            )

        h, w = noncontrast_slice.shape

        # Base grayscale layer from windowed noncontrast
        gray = self._apply_window(noncontrast_slice, window_center, window_width)

        # Initialize RGBA with grayscale and full opacity
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[:, :, 0] = gray  # R channel
        rgba[:, :, 1] = gray  # G channel
        rgba[:, :, 2] = gray  # B channel
        rgba[:, :, 3] = 255   # Alpha channel (fully opaque)

        # Arterial overlay (add to red channel)
        if arterial_sub is not None and mode in ('arterial_only', 'dual'):
            if arterial_sub.shape != (h, w):
                raise SubtractionError(
                    f"Arterial subtraction shape {arterial_sub.shape} "
                    f"does not match noncontrast shape {(h, w)}"
                )

            # Normalize enhancement to [0, 1]
            intensity = np.clip(arterial_sub / enhancement_window, 0, 1)

            # Add arterial enhancement to red channel with opacity
            rgba[:, :, 0] = np.clip(
                rgba[:, :, 0].astype(np.float32) +
                intensity * 255 * self.overlay_opacity,
                0, 255
            ).astype(np.uint8)

        # Venous overlay (add to blue channel)
        if venous_sub is not None and mode in ('venous_only', 'dual'):
            if venous_sub.shape != (h, w):
                raise SubtractionError(
                    f"Venous subtraction shape {venous_sub.shape} "
                    f"does not match noncontrast shape {(h, w)}"
                )

            # Normalize enhancement to [0, 1]
            intensity = np.clip(venous_sub / enhancement_window, 0, 1)

            # Add venous enhancement to blue channel with opacity
            rgba[:, :, 2] = np.clip(
                rgba[:, :, 2].astype(np.float32) +
                intensity * 255 * self.overlay_opacity,
                0, 255
            ).astype(np.uint8)

        return rgba

    def create_overlay_volume(
        self,
        noncontrast: np.ndarray,
        arterial_sub: Optional[np.ndarray] = None,
        venous_sub: Optional[np.ndarray] = None,
        mode: Optional[str] = None
    ) -> np.ndarray:
        """
        Create RGBA overlay for full 3D volume.

        Applies create_overlay_slice to each slice in the volume.

        Args:
            noncontrast: Noncontrast volume (Z, Y, X) in HU
            arterial_sub: Arterial subtraction volume (Z, Y, X), may be None
            venous_sub: Venous subtraction volume (Z, Y, X), may be None
            mode: Overlay mode. If None, uses config.

        Returns:
            RGBA volume (Z, Y, X, 4) as uint8

        Raises:
            SubtractionError: If shapes don't match
        """
        if mode is None:
            mode = self.default_mode

        z, y, x = noncontrast.shape

        # Validate input shapes
        if arterial_sub is not None and arterial_sub.shape != (z, y, x):
            raise SubtractionError(
                f"Arterial subtraction shape {arterial_sub.shape} "
                f"does not match noncontrast shape {(z, y, x)}"
            )
        if venous_sub is not None and venous_sub.shape != (z, y, x):
            raise SubtractionError(
                f"Venous subtraction shape {venous_sub.shape} "
                f"does not match noncontrast shape {(z, y, x)}"
            )

        logger.info(
            f"Creating {mode} overlay volume of shape {(z, y, x)}"
        )

        # Initialize output volume
        overlay_volume = np.zeros((z, y, x, 4), dtype=np.uint8)

        # Process each slice
        for slice_idx in range(z):
            nc_slice = noncontrast[slice_idx]
            art_slice = arterial_sub[slice_idx] if arterial_sub is not None else None
            ven_slice = venous_sub[slice_idx] if venous_sub is not None else None

            overlay_volume[slice_idx] = self.create_overlay_slice(
                nc_slice,
                art_slice,
                ven_slice,
                mode=mode
            )

        logger.debug(f"Overlay volume created with shape {overlay_volume.shape}")
        return overlay_volume

    def _apply_window(
        self,
        image: np.ndarray,
        center: float,
        width: float
    ) -> np.ndarray:
        """
        Apply window/level to produce 8-bit grayscale.

        Window/level is the standard medical imaging technique for mapping
        HU values to display intensities.

        Args:
            image: Input image in HU
            center: Window center (middle of display range) in HU
            width: Window width (total display range) in HU

        Returns:
            Windowed image as uint8 [0, 255]
        """
        lower = center - width / 2.0
        upper = center + width / 2.0

        # Map [lower, upper] to [0, 255]
        windowed = (image - lower) / (upper - lower) * 255.0
        windowed = np.clip(windowed, 0, 255)

        return windowed.astype(np.uint8)

    def get_enhancement_statistics(
        self,
        enhancement: np.ndarray,
        roi_mask: Optional[np.ndarray] = None
    ) -> dict:
        """
        Compute statistics on enhancement values.

        Useful for quantitative analysis and quality control.

        Args:
            enhancement: Enhancement volume from compute_subtraction()
            roi_mask: Optional binary mask to restrict statistics to ROI

        Returns:
            Dictionary with mean, std, median, max, and percentiles
        """
        if roi_mask is not None:
            if roi_mask.shape != enhancement.shape:
                raise SubtractionError(
                    f"ROI mask shape {roi_mask.shape} "
                    f"does not match enhancement shape {enhancement.shape}"
                )
            values = enhancement[roi_mask > 0]
        else:
            values = enhancement.flatten()

        # Only consider positive enhancement
        positive_values = values[values > 0]

        if len(positive_values) == 0:
            logger.warning("No positive enhancement values found")
            return {
                'mean': 0.0,
                'std': 0.0,
                'median': 0.0,
                'max': 0.0,
                'p25': 0.0,
                'p75': 0.0,
                'p95': 0.0
            }

        stats = {
            'mean': float(np.mean(positive_values)),
            'std': float(np.std(positive_values)),
            'median': float(np.median(positive_values)),
            'max': float(np.max(positive_values)),
            'p25': float(np.percentile(positive_values, 25)),
            'p75': float(np.percentile(positive_values, 75)),
            'p95': float(np.percentile(positive_values, 95))
        }

        logger.debug(f"Enhancement statistics: {stats}")
        return stats
