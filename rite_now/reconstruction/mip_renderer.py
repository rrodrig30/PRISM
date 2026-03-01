"""
Maximum/Minimum Intensity Projection rendering for medical imaging.

Implements MIP, MinIP, and Average IP projections with slab support
and rotating animation generation capabilities.
"""

from typing import List, Optional, Tuple

import numpy as np
from PIL import Image
from scipy import ndimage

from rite_now.core.config import config
from rite_now.core.exceptions import RiteNowError
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class MIPRenderer:
    """
    Maximum/Minimum Intensity Projection renderer.

    Provides full-volume and slab-based intensity projections
    for quick visualization of 3D medical imaging data.
    """

    def __init__(self) -> None:
        """Initialize MIP renderer."""
        self.default_axis = config.RECON_MIP_AXIS

        logger.info(f"Initialized MIPRenderer with default axis {self.default_axis}")

    def render_mip(
        self,
        volume: np.ndarray,
        axis: Optional[int] = None,
        thickness_slices: Optional[int] = None
    ) -> np.ndarray:
        """
        Render Maximum Intensity Projection.

        Args:
            volume: 3D volume array (Z, Y, X) with HU values
            axis: Projection axis (0=Z, 1=Y, 2=X), uses default if None
            thickness_slices: Optional slab thickness in slices for sliding slab MIP

        Returns:
            2D MIP image array with same dtype as input volume

        Raises:
            RiteNowError: If projection fails
        """
        try:
            if axis is None:
                axis = self.default_axis

            if axis not in [0, 1, 2]:
                raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

            logger.info(
                f"Rendering MIP of volume {volume.shape} along axis {axis}, "
                f"thickness={thickness_slices}"
            )

            if thickness_slices is None:
                # Full-volume MIP
                mip = np.max(volume, axis=axis)
            else:
                # Slab MIP (take max over thickness, then max over remaining dimension)
                num_slices = volume.shape[axis]

                if thickness_slices >= num_slices:
                    # Thickness >= volume, just do full MIP
                    mip = np.max(volume, axis=axis)
                else:
                    # Create sliding window and take max
                    # This gives a "maximum of maximum" slab MIP
                    slices_list = []

                    for start_idx in range(0, num_slices - thickness_slices + 1):
                        end_idx = start_idx + thickness_slices

                        if axis == 0:
                            slab = volume[start_idx:end_idx, :, :]
                        elif axis == 1:
                            slab = volume[:, start_idx:end_idx, :]
                        else:  # axis == 2
                            slab = volume[:, :, start_idx:end_idx]

                        slab_max = np.max(slab, axis=axis)
                        slices_list.append(slab_max)

                    # Stack and take max across slabs
                    mip = np.max(np.stack(slices_list, axis=0), axis=0)

            logger.info(f"Generated MIP with shape {mip.shape}")
            return mip

        except Exception as e:
            logger.error(f"MIP rendering failed: {e}", exc_info=True)
            raise RiteNowError(
                "MIP rendering failed",
                context={
                    "error": str(e),
                    "volume_shape": volume.shape,
                    "axis": axis
                }
            )

    def render_minip(
        self,
        volume: np.ndarray,
        axis: Optional[int] = None
    ) -> np.ndarray:
        """
        Render Minimum Intensity Projection.

        Args:
            volume: 3D volume array (Z, Y, X) with HU values
            axis: Projection axis (0=Z, 1=Y, 2=X), uses default if None

        Returns:
            2D MinIP image array with same dtype as input volume

        Raises:
            RiteNowError: If projection fails
        """
        try:
            if axis is None:
                axis = self.default_axis

            if axis not in [0, 1, 2]:
                raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

            logger.info(f"Rendering MinIP of volume {volume.shape} along axis {axis}")

            minip = np.min(volume, axis=axis)

            logger.info(f"Generated MinIP with shape {minip.shape}")
            return minip

        except Exception as e:
            logger.error(f"MinIP rendering failed: {e}", exc_info=True)
            raise RiteNowError(
                "MinIP rendering failed",
                context={
                    "error": str(e),
                    "volume_shape": volume.shape,
                    "axis": axis
                }
            )

    def render_average_ip(
        self,
        volume: np.ndarray,
        axis: Optional[int] = None
    ) -> np.ndarray:
        """
        Render Average Intensity Projection.

        Args:
            volume: 3D volume array (Z, Y, X) with HU values
            axis: Projection axis (0=Z, 1=Y, 2=X), uses default if None

        Returns:
            2D AIP image array with float dtype

        Raises:
            RiteNowError: If projection fails
        """
        try:
            if axis is None:
                axis = self.default_axis

            if axis not in [0, 1, 2]:
                raise ValueError(f"axis must be 0, 1, or 2, got {axis}")

            logger.info(f"Rendering AIP of volume {volume.shape} along axis {axis}")

            aip = np.mean(volume, axis=axis)

            logger.info(f"Generated AIP with shape {aip.shape}")
            return aip

        except Exception as e:
            logger.error(f"AIP rendering failed: {e}", exc_info=True)
            raise RiteNowError(
                "AIP rendering failed",
                context={
                    "error": str(e),
                    "volume_shape": volume.shape,
                    "axis": axis
                }
            )

    def apply_colormap(
        self,
        mip_image: np.ndarray,
        colormap_name: str = "gray",
        window_center: Optional[float] = None,
        window_width: Optional[float] = None
    ) -> np.ndarray:
        """
        Apply colormap to MIP image and convert to RGBA.

        Args:
            mip_image: 2D projection image
            colormap_name: Colormap name ("gray", "hot", "viridis", "jet")
            window_center: Optional window center for windowing (HU)
            window_width: Optional window width for windowing (HU)

        Returns:
            RGBA image array with shape (height, width, 4) and dtype uint8

        Raises:
            RiteNowError: If colormap application fails
        """
        try:
            logger.info(
                f"Applying colormap '{colormap_name}' to MIP image {mip_image.shape}"
            )

            # Apply windowing if specified
            if window_center is not None and window_width is not None:
                window_min = window_center - window_width / 2.0
                window_max = window_center + window_width / 2.0
                mip_windowed = np.clip(mip_image, window_min, window_max)
            else:
                mip_windowed = mip_image.copy()

            # Normalize to [0, 255]
            min_val = np.min(mip_windowed)
            max_val = np.max(mip_windowed)

            if max_val > min_val:
                normalized = ((mip_windowed - min_val) / (max_val - min_val) * 255)
            else:
                normalized = np.zeros_like(mip_windowed)

            normalized = normalized.astype(np.uint8)

            # Apply colormap
            if colormap_name == "gray":
                # Grayscale - just replicate across RGB
                rgb = np.stack([normalized, normalized, normalized], axis=-1)
            elif colormap_name == "hot":
                # Hot colormap (black -> red -> yellow -> white)
                r = np.clip(normalized * 3, 0, 255).astype(np.uint8)
                g = np.clip((normalized - 85) * 3, 0, 255).astype(np.uint8)
                b = np.clip((normalized - 170) * 3, 0, 255).astype(np.uint8)
                rgb = np.stack([r, g, b], axis=-1)
            elif colormap_name == "viridis":
                # Use PIL or matplotlib colormap
                from matplotlib import cm
                cmap = cm.get_cmap("viridis")
                rgba = cmap(normalized / 255.0)
                rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
            elif colormap_name == "jet":
                # Use PIL or matplotlib colormap
                from matplotlib import cm
                cmap = cm.get_cmap("jet")
                rgba = cmap(normalized / 255.0)
                rgb = (rgba[:, :, :3] * 255).astype(np.uint8)
            else:
                logger.warning(
                    f"Unknown colormap '{colormap_name}', using grayscale"
                )
                rgb = np.stack([normalized, normalized, normalized], axis=-1)

            # Add alpha channel
            alpha = np.ones((*mip_image.shape, 1), dtype=np.uint8) * 255
            rgba = np.concatenate([rgb, alpha], axis=-1)

            logger.info(f"Applied colormap to create RGBA image {rgba.shape}")
            return rgba

        except Exception as e:
            logger.error(f"Colormap application failed: {e}", exc_info=True)
            raise RiteNowError(
                "Colormap application failed",
                context={"error": str(e), "colormap": colormap_name}
            )

    def render_rotating_mip(
        self,
        volume: np.ndarray,
        num_frames: int = 36,
        axis: int = 1
    ) -> List[np.ndarray]:
        """
        Generate rotating MIP animation frames.

        Rotates volume around vertical axis and generates MIP for each angle.
        Useful for creating animated visualizations.

        Args:
            volume: 3D volume array (Z, Y, X) with HU values
            num_frames: Number of rotation frames (360 / num_frames = degrees per frame)
            axis: Rotation axis (0=Z, 1=Y, 2=X), typically Y for vertical rotation

        Returns:
            List of 2D MIP images (one per rotation angle)

        Raises:
            RiteNowError: If rotation or projection fails
        """
        try:
            logger.info(
                f"Generating rotating MIP with {num_frames} frames "
                f"for volume {volume.shape}, rotation axis {axis}"
            )

            frames = []
            angles = np.linspace(0, 360, num_frames, endpoint=False)

            for angle in angles:
                # Rotate volume
                # Define rotation plane based on axis
                if axis == 0:
                    # Rotate in YX plane (around Z)
                    axes = (1, 2)
                elif axis == 1:
                    # Rotate in ZX plane (around Y)
                    axes = (0, 2)
                else:  # axis == 2
                    # Rotate in ZY plane (around X)
                    axes = (0, 1)

                rotated = ndimage.rotate(
                    volume,
                    angle=angle,
                    axes=axes,
                    reshape=False,
                    order=1,  # Bilinear interpolation
                    mode="constant",
                    cval=volume.min()
                )

                # Generate MIP along the rotation axis
                mip = self.render_mip(rotated, axis=axis)
                frames.append(mip)

                logger.debug(f"Generated MIP frame at angle {angle:.1f}°")

            logger.info(f"Generated {len(frames)} rotating MIP frames")
            return frames

        except Exception as e:
            logger.error(f"Rotating MIP generation failed: {e}", exc_info=True)
            raise RiteNowError(
                "Rotating MIP generation failed",
                context={
                    "error": str(e),
                    "volume_shape": volume.shape,
                    "num_frames": num_frames
                }
            )

    def export_mip_frames(
        self,
        frames: List[np.ndarray],
        output_pattern: str,
        colormap_name: str = "gray"
    ) -> List[str]:
        """
        Export MIP frames to PNG files.

        Args:
            frames: List of 2D MIP images
            output_pattern: Output path pattern with {} for frame number (e.g., "/path/frame_{:03d}.png")
            colormap_name: Colormap to apply

        Returns:
            List of output file paths

        Raises:
            RiteNowError: If export fails
        """
        try:
            logger.info(f"Exporting {len(frames)} MIP frames to {output_pattern}")

            output_paths = []

            for i, frame in enumerate(frames):
                # Apply colormap
                rgba = self.apply_colormap(frame, colormap_name=colormap_name)

                # Convert to PIL Image
                pil_image = Image.fromarray(rgba, mode="RGBA")

                # Generate output path
                output_path = output_pattern.format(i)

                # Save
                pil_image.save(output_path, format="PNG", optimize=True)
                output_paths.append(output_path)

                logger.debug(f"Exported frame {i} to {output_path}")

            logger.info(f"Exported {len(output_paths)} MIP frames")
            return output_paths

        except Exception as e:
            logger.error(f"MIP frame export failed: {e}", exc_info=True)
            raise RiteNowError(
                "MIP frame export failed",
                context={"error": str(e), "num_frames": len(frames)}
            )


__all__ = ["MIPRenderer"]
