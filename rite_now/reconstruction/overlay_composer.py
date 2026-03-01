"""
Phase superimposition compositing for multi-phase visualization.

Implements color overlay blending for arterial/venous phase visualization,
mask compositing, and legend generation for anatomical structures.
"""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rite_now.core.config import config
from rite_now.core.exceptions import RiteNowError
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class OverlayComposer:
    """
    Phase superimposition compositor for multi-phase visualization.

    Provides color overlay blending for contrast enhancement visualization
    and segmentation mask compositing with configurable colors and opacity.
    """

    # Default color palette for anatomical structures
    DEFAULT_LABEL_COLORS = {
        "kidney_left": (1.0, 0.0, 0.0),      # Red
        "kidney_right": (0.0, 0.0, 1.0),     # Blue
        "liver": (0.8, 0.4, 0.0),            # Orange
        "spleen": (0.6, 0.0, 0.6),           # Purple
        "aorta": (1.0, 0.0, 0.0),            # Red
        "inferior_vena_cava": (0.0, 0.0, 1.0),  # Blue
        "tumor": (1.0, 1.0, 0.0),            # Yellow
        "renal_vein_left": (0.0, 0.5, 1.0),  # Light blue
        "renal_vein_right": (0.0, 0.5, 1.0), # Light blue
        "renal_artery_left": (1.0, 0.5, 0.5),  # Pink
        "renal_artery_right": (1.0, 0.5, 0.5), # Pink
    }

    def __init__(self) -> None:
        """Initialize overlay composer."""
        self.default_opacity = config.SUB_OVERLAY_OPACITY

        logger.info(
            f"Initialized OverlayComposer with default opacity {self.default_opacity}"
        )

    def compose_single_phase(
        self,
        base_volume: np.ndarray,
        overlay_volume: np.ndarray,
        color: Tuple[float, float, float],
        opacity: Optional[float] = None,
        window_center: float = 40.0,
        window_width: float = 400.0
    ) -> np.ndarray:
        """
        Compose single phase overlay on base anatomy.

        Args:
            base_volume: 3D base volume (typically unenhanced) with HU values
            overlay_volume: 3D overlay volume (contrast phase) with HU values
            color: RGB color tuple for overlay (values in [0, 1])
            opacity: Overlay opacity (uses config default if None)
            window_center: Window center for base volume display
            window_width: Window width for base volume display

        Returns:
            4D RGBA volume with shape (Z, Y, X, 4) and dtype uint8

        Raises:
            RiteNowError: If composition fails
        """
        try:
            if opacity is None:
                opacity = self.default_opacity

            logger.info(
                f"Composing single phase overlay: base {base_volume.shape}, "
                f"overlay {overlay_volume.shape}, color {color}, opacity {opacity}"
            )

            if base_volume.shape != overlay_volume.shape:
                raise ValueError(
                    f"Volume shapes must match: base {base_volume.shape} vs "
                    f"overlay {overlay_volume.shape}"
                )

            # Window base volume to grayscale
            window_min = window_center - window_width / 2.0
            window_max = window_center + window_width / 2.0
            base_windowed = np.clip(base_volume, window_min, window_max)

            # Normalize to [0, 255]
            base_norm = (
                (base_windowed - window_min) / (window_max - window_min) * 255
            ).astype(np.uint8)

            # Convert base to RGB (grayscale)
            base_rgb = np.stack([base_norm, base_norm, base_norm], axis=-1)

            # Create colored overlay from overlay volume
            # Use positive values as intensity (enhancement)
            overlay_intensity = np.clip(overlay_volume, 0, None)
            overlay_norm = overlay_intensity / (np.max(overlay_intensity) + 1e-6)
            overlay_norm = np.clip(overlay_norm * 255, 0, 255).astype(np.uint8)

            # Apply color
            overlay_rgb = np.zeros((*overlay_volume.shape, 3), dtype=np.uint8)
            overlay_rgb[:, :, :, 0] = (overlay_norm * color[0]).astype(np.uint8)
            overlay_rgb[:, :, :, 1] = (overlay_norm * color[1]).astype(np.uint8)
            overlay_rgb[:, :, :, 2] = (overlay_norm * color[2]).astype(np.uint8)

            # Blend base and overlay
            blended_rgb = self.blend_rgba(
                base_rgb,
                overlay_rgb,
                opacity * (overlay_norm / 255.0)  # Modulate opacity by intensity
            )

            # Add alpha channel
            alpha = np.ones((*base_volume.shape, 1), dtype=np.uint8) * 255
            rgba = np.concatenate([blended_rgb, alpha], axis=-1)

            logger.info(f"Composed single phase overlay to RGBA volume {rgba.shape}")
            return rgba

        except Exception as e:
            logger.error(f"Single phase composition failed: {e}", exc_info=True)
            raise RiteNowError(
                "Single phase overlay composition failed",
                context={
                    "error": str(e),
                    "base_shape": base_volume.shape,
                    "overlay_shape": overlay_volume.shape
                }
            )

    def compose_dual_phase(
        self,
        base_volume: np.ndarray,
        arterial_overlay: np.ndarray,
        venous_overlay: np.ndarray,
        arterial_color: Tuple[float, float, float] = (1.0, 0.0, 0.0),
        venous_color: Tuple[float, float, float] = (0.0, 0.0, 1.0),
        opacity: Optional[float] = None,
        window_center: float = 40.0,
        window_width: float = 400.0
    ) -> np.ndarray:
        """
        Compose dual-phase overlay (arterial and venous) on base anatomy.

        Arterial enhancement shown in red, venous in blue.
        Overlap regions become purple/magenta.

        Args:
            base_volume: 3D base volume (typically unenhanced) with HU values
            arterial_overlay: 3D arterial phase overlay with HU values
            venous_overlay: 3D venous phase overlay with HU values
            arterial_color: RGB color for arterial overlay (default red)
            venous_color: RGB color for venous overlay (default blue)
            opacity: Overlay opacity (uses config default if None)
            window_center: Window center for base volume display
            window_width: Window width for base volume display

        Returns:
            4D RGBA volume with shape (Z, Y, X, 4) and dtype uint8

        Raises:
            RiteNowError: If composition fails
        """
        try:
            if opacity is None:
                opacity = self.default_opacity

            logger.info(
                f"Composing dual phase overlay: base {base_volume.shape}, "
                f"arterial {arterial_overlay.shape}, venous {venous_overlay.shape}"
            )

            if not (
                base_volume.shape == arterial_overlay.shape == venous_overlay.shape
            ):
                raise ValueError(
                    f"Volume shapes must match: base {base_volume.shape}, "
                    f"arterial {arterial_overlay.shape}, venous {venous_overlay.shape}"
                )

            # Window base volume to grayscale
            window_min = window_center - window_width / 2.0
            window_max = window_center + window_width / 2.0
            base_windowed = np.clip(base_volume, window_min, window_max)

            # Normalize to [0, 255]
            base_norm = (
                (base_windowed - window_min) / (window_max - window_min) * 255
            ).astype(np.uint8)

            # Convert base to RGB (grayscale)
            base_rgb = np.stack([base_norm, base_norm, base_norm], axis=-1)

            # Create arterial overlay
            arterial_intensity = np.clip(arterial_overlay, 0, None)
            arterial_norm = arterial_intensity / (np.max(arterial_intensity) + 1e-6)
            arterial_norm = np.clip(arterial_norm * 255, 0, 255).astype(np.uint8)

            arterial_rgb = np.zeros((*arterial_overlay.shape, 3), dtype=np.uint8)
            arterial_rgb[:, :, :, 0] = (arterial_norm * arterial_color[0]).astype(np.uint8)
            arterial_rgb[:, :, :, 1] = (arterial_norm * arterial_color[1]).astype(np.uint8)
            arterial_rgb[:, :, :, 2] = (arterial_norm * arterial_color[2]).astype(np.uint8)

            # Create venous overlay
            venous_intensity = np.clip(venous_overlay, 0, None)
            venous_norm = venous_intensity / (np.max(venous_intensity) + 1e-6)
            venous_norm = np.clip(venous_norm * 255, 0, 255).astype(np.uint8)

            venous_rgb = np.zeros((*venous_overlay.shape, 3), dtype=np.uint8)
            venous_rgb[:, :, :, 0] = (venous_norm * venous_color[0]).astype(np.uint8)
            venous_rgb[:, :, :, 1] = (venous_norm * venous_color[1]).astype(np.uint8)
            venous_rgb[:, :, :, 2] = (venous_norm * venous_color[2]).astype(np.uint8)

            # Blend arterial with base
            arterial_alpha = opacity * (arterial_norm / 255.0)
            blended_rgb = self.blend_rgba(base_rgb, arterial_rgb, arterial_alpha)

            # Blend venous with result (additive for overlap)
            venous_alpha = opacity * (venous_norm / 255.0)
            final_rgb = self.blend_rgba(blended_rgb, venous_rgb, venous_alpha)

            # Add alpha channel
            alpha = np.ones((*base_volume.shape, 1), dtype=np.uint8) * 255
            rgba = np.concatenate([final_rgb, alpha], axis=-1)

            logger.info(f"Composed dual phase overlay to RGBA volume {rgba.shape}")
            return rgba

        except Exception as e:
            logger.error(f"Dual phase composition failed: {e}", exc_info=True)
            raise RiteNowError(
                "Dual phase overlay composition failed",
                context={"error": str(e), "base_shape": base_volume.shape}
            )

    def compose_mask_overlay(
        self,
        base_slice: np.ndarray,
        mask_slice: np.ndarray,
        labels: Dict[int, str],
        colors: Dict[int, Tuple[float, float, float]],
        opacity: Optional[float] = None
    ) -> np.ndarray:
        """
        Compose segmentation mask overlay on 2D slice.

        Args:
            base_slice: 2D base image (grayscale uint8 or HU values)
            mask_slice: 2D label mask with integer labels
            labels: Mapping from label ID to structure name
            colors: Mapping from label ID to RGB color tuple (values in [0, 1])
            opacity: Mask opacity (uses config default if None)

        Returns:
            RGBA image array with shape (height, width, 4) and dtype uint8

        Raises:
            RiteNowError: If composition fails
        """
        try:
            if opacity is None:
                opacity = self.default_opacity

            logger.info(
                f"Composing mask overlay on slice: base {base_slice.shape}, "
                f"mask {mask_slice.shape}, {len(labels)} labels"
            )

            if base_slice.shape != mask_slice.shape:
                raise ValueError(
                    f"Slice shapes must match: base {base_slice.shape} vs "
                    f"mask {mask_slice.shape}"
                )

            # Ensure base is uint8
            if base_slice.dtype != np.uint8:
                # Assume HU values, normalize to [0, 255]
                base_norm = np.clip(base_slice, -1024, 3071)
                base_norm = ((base_norm + 1024) / 4095 * 255).astype(np.uint8)
            else:
                base_norm = base_slice

            # Convert base to RGB
            base_rgb = np.stack([base_norm, base_norm, base_norm], axis=-1)

            # Create colored mask overlay
            mask_rgb = np.zeros((*mask_slice.shape, 3), dtype=np.uint8)

            for label_id in labels.keys():
                if label_id == 0:
                    continue  # Skip background

                # Get mask for this label
                label_mask = (mask_slice == label_id)

                if not np.any(label_mask):
                    continue  # Skip empty labels

                # Get color for this label
                color = colors.get(label_id, (1.0, 0.0, 0.0))

                # Apply color to mask
                mask_rgb[label_mask, 0] = int(color[0] * 255)
                mask_rgb[label_mask, 1] = int(color[1] * 255)
                mask_rgb[label_mask, 2] = int(color[2] * 255)

            # Create alpha mask (opacity where mask exists)
            mask_alpha = (mask_slice > 0).astype(np.float32) * opacity

            # Blend
            blended_rgb = self.blend_rgba(base_rgb, mask_rgb, mask_alpha)

            # Add alpha channel
            alpha = np.ones((*base_slice.shape, 1), dtype=np.uint8) * 255
            rgba = np.concatenate([blended_rgb, alpha], axis=-1)

            logger.info(f"Composed mask overlay to RGBA image {rgba.shape}")
            return rgba

        except Exception as e:
            logger.error(f"Mask overlay composition failed: {e}", exc_info=True)
            raise RiteNowError(
                "Mask overlay composition failed",
                context={
                    "error": str(e),
                    "base_shape": base_slice.shape,
                    "mask_shape": mask_slice.shape
                }
            )

    def blend_rgba(
        self,
        base: np.ndarray,
        overlay: np.ndarray,
        alpha: Union[float, np.ndarray]
    ) -> np.ndarray:
        """
        Blend overlay onto base using alpha compositing.

        Args:
            base: Base RGB image array
            overlay: Overlay RGB image array
            alpha: Alpha value(s) for blending (scalar or array matching base shape)

        Returns:
            Blended RGB image array
        """
        # Ensure alpha is broadcastable
        if isinstance(alpha, (int, float)):
            alpha = np.full(base.shape[:2], alpha, dtype=np.float32)
        else:
            alpha = alpha.astype(np.float32)

        # Add channel dimension if needed
        if alpha.ndim == 2:
            alpha = alpha[:, :, np.newaxis]

        # Alpha compositing: result = overlay * alpha + base * (1 - alpha)
        blended = (
            overlay.astype(np.float32) * alpha +
            base.astype(np.float32) * (1.0 - alpha)
        )

        return np.clip(blended, 0, 255).astype(np.uint8)

    def generate_colorbar(
        self,
        labels: Dict[int, str],
        colors: Dict[int, Tuple[float, float, float]],
        width: int = 200,
        height: int = 400
    ) -> np.ndarray:
        """
        Generate colorbar legend image for labeled structures.

        Args:
            labels: Mapping from label ID to structure name
            colors: Mapping from label ID to RGB color tuple (values in [0, 1])
            width: Width of colorbar image in pixels
            height: Height of colorbar image in pixels

        Returns:
            RGBA image array with colorbar legend

        Raises:
            RiteNowError: If generation fails
        """
        try:
            logger.info(f"Generating colorbar for {len(labels)} labels")

            # Create white background
            image = Image.new("RGBA", (width, height), (255, 255, 255, 255))
            draw = ImageDraw.Draw(image)

            # Load font from configured path or standard system locations
            font = None
            font_paths = [
                str(config.FONT_PATH) if hasattr(config, 'FONT_PATH') and config.FONT_PATH else None,
                "/usr/share/fonts/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/TTF/DejaVuSans.ttf",
                "/System/Library/Fonts/Helvetica.ttc",
            ]
            for font_path in font_paths:
                if font_path is None:
                    continue
                try:
                    font = ImageFont.truetype(font_path, 14)
                    break
                except Exception:
                    continue
            if font is None:
                logger.warning("No TrueType font found, using PIL bitmap default")
                font = ImageFont.load_default()

            # Calculate positions
            num_labels = len([lid for lid in labels.keys() if lid > 0])
            if num_labels == 0:
                return np.array(image)

            item_height = height // num_labels
            box_size = min(20, item_height - 5)

            y_offset = 10
            for label_id, label_name in sorted(labels.items()):
                if label_id == 0:
                    continue  # Skip background

                # Get color
                color = colors.get(label_id, (1.0, 0.0, 0.0))
                color_255 = tuple(int(c * 255) for c in color)

                # Draw color box
                box_x1 = 10
                box_y1 = y_offset
                box_x2 = 10 + box_size
                box_y2 = y_offset + box_size

                draw.rectangle(
                    [(box_x1, box_y1), (box_x2, box_y2)],
                    fill=color_255,
                    outline=(0, 0, 0)
                )

                # Draw label text
                text_x = box_x2 + 10
                text_y = y_offset + box_size // 4

                draw.text(
                    (text_x, text_y),
                    label_name,
                    fill=(0, 0, 0),
                    font=font
                )

                y_offset += item_height

            # Convert to numpy array
            colorbar_array = np.array(image)

            logger.info(f"Generated colorbar with shape {colorbar_array.shape}")
            return colorbar_array

        except Exception as e:
            logger.error(f"Colorbar generation failed: {e}", exc_info=True)
            raise RiteNowError(
                "Colorbar generation failed",
                context={"error": str(e), "num_labels": len(labels)}
            )

    def get_default_colors(self, label_names: List[str]) -> Dict[int, Tuple[float, float, float]]:
        """
        Get default colors for a list of label names.

        Args:
            label_names: List of structure names

        Returns:
            Dictionary mapping label index to RGB color tuple
        """
        colors = {}

        for idx, name in enumerate(label_names):
            label_id = idx + 1  # Skip 0 (background)

            # Try to find in default colors
            name_lower = name.lower().replace(" ", "_")
            if name_lower in self.DEFAULT_LABEL_COLORS:
                colors[label_id] = self.DEFAULT_LABEL_COLORS[name_lower]
            else:
                # Generate color from HSV space
                hue = (idx * 137.5) % 360  # Golden angle for good distribution
                rgb = self._hsv_to_rgb(hue / 360.0, 0.7, 0.9)
                colors[label_id] = rgb

        return colors

    def _hsv_to_rgb(
        self,
        h: float,
        s: float,
        v: float
    ) -> Tuple[float, float, float]:
        """
        Convert HSV color to RGB.

        Args:
            h: Hue in [0, 1]
            s: Saturation in [0, 1]
            v: Value in [0, 1]

        Returns:
            RGB tuple with values in [0, 1]
        """
        if s == 0.0:
            return (v, v, v)

        h = h * 6.0
        i = int(h)
        f = h - i
        p = v * (1.0 - s)
        q = v * (1.0 - s * f)
        t = v * (1.0 - s * (1.0 - f))

        i = i % 6

        if i == 0:
            return (v, t, p)
        elif i == 1:
            return (q, v, p)
        elif i == 2:
            return (p, v, t)
        elif i == 3:
            return (p, q, v)
        elif i == 4:
            return (t, p, v)
        else:
            return (v, p, q)


__all__ = ["OverlayComposer"]
