"""
Volume rendering via ray casting for 3D medical imaging visualization.

Implements direct volume rendering using PyVista with configurable transfer functions,
camera positions, and multi-label overlay capabilities.
"""

from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyvista as pv
from PIL import Image

from rite_now.core.config import config
from rite_now.core.exceptions import ExportError, RiteNowError
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class VolumeRenderer:
    """
    Server-side volume renderer using PyVista for ray casting visualization.

    Provides direct volume rendering with configurable transfer functions,
    camera presets, and mask overlay compositing for multi-label segmentations.
    """

    def __init__(
        self,
        offscreen: bool = True,
        window_size: Tuple[int, int] = (1024, 768)
    ) -> None:
        """
        Initialize volume renderer.

        Args:
            offscreen: Whether to render offscreen (required for server operation)
            window_size: Rendering window size as (width, height)
        """
        self.offscreen = offscreen
        self.window_size = window_size
        self.plotter: Optional[pv.Plotter] = None
        self.current_colormap = "bone"

        # Parse opacity transfer function from config
        self.opacity_points = self._parse_opacity_points(
            config.RECON_VOLUME_OPACITY_POINTS
        )

        logger.info(
            f"Initialized VolumeRenderer with window size {window_size}, "
            f"opacity points: {self.opacity_points}"
        )

    def _parse_opacity_points(self, points_str: str) -> List[Tuple[float, float]]:
        """
        Parse opacity transfer function from config string.

        Args:
            points_str: String format "hu:opacity,hu:opacity,..." (e.g., "0:0.0,500:0.3,1000:0.6")

        Returns:
            List of (HU value, opacity) tuples sorted by HU

        Raises:
            RiteNowError: If parsing fails
        """
        try:
            points = []
            for pair in points_str.split(","):
                hu_str, opacity_str = pair.strip().split(":")
                hu = float(hu_str)
                opacity = float(opacity_str)

                if not 0.0 <= opacity <= 1.0:
                    raise ValueError(f"Opacity must be in [0, 1], got {opacity}")

                points.append((hu, opacity))

            # Sort by HU value
            points.sort(key=lambda x: x[0])

            if len(points) < 2:
                raise ValueError("Need at least 2 opacity points")

            return points

        except Exception as e:
            logger.error(f"Failed to parse opacity points '{points_str}': {e}")
            raise RiteNowError(
                f"Invalid opacity transfer function: {points_str}",
                context={"error": str(e)}
            )

    def _build_transfer_function(
        self,
        opacity_points: Optional[List[Tuple[float, float]]] = None
    ) -> pv.pyvista_ndarray:
        """
        Build PyVista opacity transfer function array.

        Args:
            opacity_points: Optional list of (HU, opacity) tuples, uses default if None

        Returns:
            Opacity array for PyVista volume rendering
        """
        if opacity_points is None:
            opacity_points = self.opacity_points

        # Build opacity array
        # PyVista expects opacity values for the full scalar range
        hu_values = [pt[0] for pt in opacity_points]
        opacity_values = [pt[1] for pt in opacity_points]

        # Create dense opacity array by interpolation
        min_hu = hu_values[0]
        max_hu = hu_values[-1]
        num_samples = int(max_hu - min_hu) + 1

        dense_hu = np.linspace(min_hu, max_hu, num_samples)
        dense_opacity = np.interp(dense_hu, hu_values, opacity_values)

        return dense_opacity

    def _setup_plotter(
        self,
        background: str = "black"
    ) -> pv.Plotter:
        """
        Create and configure PyVista plotter.

        Args:
            background: Background color for rendering

        Returns:
            Configured PyVista Plotter instance
        """
        plotter = pv.Plotter(
            off_screen=self.offscreen,
            window_size=self.window_size,
            lighting="three lights"
        )
        plotter.set_background(background)
        return plotter

    def render(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        transfer_function: Optional[List[Tuple[float, float]]] = None,
        camera_position: Optional[str] = None,
        colormap: Optional[str] = None
    ) -> np.ndarray:
        """
        Render volume using ray casting.

        Args:
            volume: 3D volume array (Z, Y, X) with HU values
            spacing: Voxel spacing in mm as (Z, Y, X)
            transfer_function: Optional opacity transfer function as [(HU, opacity), ...]
            camera_position: Optional preset camera view name (e.g., "anterior", "lateral_left")
            colormap: Optional colormap name (defaults to current colormap)

        Returns:
            RGBA image array with shape (height, width, 4) and dtype uint8

        Raises:
            RiteNowError: If rendering fails
        """
        try:
            logger.info(
                f"Rendering volume with shape {volume.shape}, "
                f"spacing {spacing}, camera '{camera_position}'"
            )

            # Create PyVista ImageData
            grid = pv.ImageData()
            grid.dimensions = np.array(volume.shape) + 1  # Dimensions are node counts
            grid.spacing = spacing
            grid.origin = (0.0, 0.0, 0.0)

            # Add scalar data
            grid.point_data["values"] = volume.flatten(order="F")

            # Setup plotter
            self.plotter = self._setup_plotter()

            # Get colormap
            cmap = colormap if colormap is not None else self.current_colormap

            # Build opacity transfer function
            opacity = self._build_transfer_function(transfer_function)

            # Add volume to plotter
            self.plotter.add_volume(
                grid,
                scalars="values",
                cmap=cmap,
                opacity=opacity,
                shade=True,
                specular=0.5,
                specular_power=15
            )

            # Set camera position
            if camera_position:
                self._set_camera_preset(camera_position)
            else:
                self.plotter.camera.azimuth = 45
                self.plotter.camera.elevation = 30

            # Render to image
            self.plotter.show(auto_close=False)
            image = self.plotter.screenshot(
                transparent_background=False,
                return_img=True
            )

            # Close plotter
            self.plotter.close()
            self.plotter = None

            # Convert to RGBA uint8
            if image.shape[-1] == 3:
                # Add alpha channel
                alpha = np.ones((*image.shape[:2], 1), dtype=np.uint8) * 255
                image = np.concatenate([image, alpha], axis=-1)

            logger.info(f"Rendered volume to image with shape {image.shape}")
            return image.astype(np.uint8)

        except Exception as e:
            logger.error(f"Volume rendering failed: {e}", exc_info=True)
            if self.plotter is not None:
                self.plotter.close()
                self.plotter = None
            raise RiteNowError(
                "Volume rendering failed",
                context={"error": str(e), "volume_shape": volume.shape}
            )

    def render_with_mask_overlay(
        self,
        volume: np.ndarray,
        mask: np.ndarray,
        spacing: Tuple[float, float, float],
        labels: Dict[int, str],
        colors: Dict[int, Tuple[float, float, float]],
        opacity: float = 0.6
    ) -> np.ndarray:
        """
        Render volume with segmentation mask overlay.

        Args:
            volume: 3D volume array (Z, Y, X) with HU values
            mask: 3D label mask array (Z, Y, X) with integer labels
            spacing: Voxel spacing in mm as (Z, Y, X)
            labels: Mapping from label ID to structure name
            colors: Mapping from label ID to RGB color tuple (values in [0, 1])
            opacity: Opacity for mask overlay (0 = transparent, 1 = opaque)

        Returns:
            RGBA image array with shape (height, width, 4) and dtype uint8

        Raises:
            RiteNowError: If rendering fails
        """
        try:
            logger.info(
                f"Rendering volume with mask overlay, "
                f"{len(labels)} labels, opacity {opacity}"
            )

            # Create PyVista ImageData for volume
            grid = pv.ImageData()
            grid.dimensions = np.array(volume.shape) + 1
            grid.spacing = spacing
            grid.origin = (0.0, 0.0, 0.0)
            grid.point_data["values"] = volume.flatten(order="F")

            # Setup plotter
            self.plotter = self._setup_plotter()

            # Add base volume
            base_opacity = self._build_transfer_function()
            self.plotter.add_volume(
                grid,
                scalars="values",
                cmap=self.current_colormap,
                opacity=base_opacity,
                shade=True
            )

            # Add mask overlay for each label
            for label_id, label_name in labels.items():
                if label_id == 0:
                    continue  # Skip background

                # Extract label mask
                label_mask = (mask == label_id).astype(np.uint8)

                if np.sum(label_mask) == 0:
                    continue  # Skip empty labels

                # Create ImageData for this label
                mask_grid = pv.ImageData()
                mask_grid.dimensions = np.array(label_mask.shape) + 1
                mask_grid.spacing = spacing
                mask_grid.origin = (0.0, 0.0, 0.0)
                mask_grid.point_data["mask"] = label_mask.flatten(order="F")

                # Get color for this label
                color = colors.get(label_id, (1.0, 0.0, 0.0))  # Default to red

                # Add label as semi-transparent volume
                self.plotter.add_volume(
                    mask_grid,
                    scalars="mask",
                    cmap=[color, color],  # Single color
                    opacity=[0.0, opacity],  # Transparent background, opaque mask
                    shade=False
                )

            # Set camera
            self.plotter.camera.azimuth = 45
            self.plotter.camera.elevation = 30

            # Render
            self.plotter.show(auto_close=False)
            image = self.plotter.screenshot(
                transparent_background=False,
                return_img=True
            )

            # Close plotter
            self.plotter.close()
            self.plotter = None

            # Ensure RGBA
            if image.shape[-1] == 3:
                alpha = np.ones((*image.shape[:2], 1), dtype=np.uint8) * 255
                image = np.concatenate([image, alpha], axis=-1)

            logger.info(f"Rendered volume with mask overlay to image {image.shape}")
            return image.astype(np.uint8)

        except Exception as e:
            logger.error(f"Volume rendering with mask overlay failed: {e}", exc_info=True)
            if self.plotter is not None:
                self.plotter.close()
                self.plotter = None
            raise RiteNowError(
                "Volume rendering with mask overlay failed",
                context={"error": str(e), "num_labels": len(labels)}
            )

    def get_camera_views(self) -> Dict[str, Dict[str, float]]:
        """
        Get preset camera view configurations.

        Returns:
            Dictionary mapping view name to camera parameters
            (azimuth, elevation, distance_factor)
        """
        return {
            "anterior": {"azimuth": 0, "elevation": 0, "distance_factor": 1.5},
            "posterior": {"azimuth": 180, "elevation": 0, "distance_factor": 1.5},
            "lateral_left": {"azimuth": 90, "elevation": 0, "distance_factor": 1.5},
            "lateral_right": {"azimuth": -90, "elevation": 0, "distance_factor": 1.5},
            "superior": {"azimuth": 0, "elevation": 90, "distance_factor": 1.5},
            "inferior": {"azimuth": 0, "elevation": -90, "distance_factor": 1.5},
            "oblique_anterior": {"azimuth": 45, "elevation": 30, "distance_factor": 1.5},
            "oblique_posterior": {"azimuth": 135, "elevation": 30, "distance_factor": 1.5},
        }

    def _set_camera_preset(self, view_name: str) -> None:
        """
        Set camera to a preset view.

        Args:
            view_name: Name of preset view (e.g., "anterior", "lateral_left")

        Raises:
            RiteNowError: If view name is invalid
        """
        views = self.get_camera_views()

        if view_name not in views:
            raise RiteNowError(
                f"Invalid camera view '{view_name}'",
                context={"available_views": list(views.keys())}
            )

        params = views[view_name]
        self.plotter.camera.azimuth = params["azimuth"]
        self.plotter.camera.elevation = params["elevation"]
        self.plotter.camera.zoom(params["distance_factor"])

        logger.debug(f"Set camera to preset view '{view_name}'")

    def set_colormap(self, name: str) -> None:
        """
        Set colormap for volume rendering.

        Args:
            name: Colormap name (e.g., "bone", "viridis", "hot", "gray")
        """
        self.current_colormap = name
        logger.debug(f"Set colormap to '{name}'")

    def export_rendered_view(
        self,
        image: np.ndarray,
        output_path: Path,
        dpi: int = 150
    ) -> Path:
        """
        Export rendered image to PNG file.

        Args:
            image: RGBA image array from render() or render_with_mask_overlay()
            output_path: Output file path (should end in .png)
            dpi: DPI for saved image

        Returns:
            Path to saved PNG file

        Raises:
            ExportError: If export fails
        """
        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Convert to PIL Image
            pil_image = Image.fromarray(image, mode="RGBA")

            # Save with DPI metadata
            pil_image.save(
                output_path,
                format="PNG",
                dpi=(dpi, dpi),
                optimize=True
            )

            logger.info(f"Exported rendered view to {output_path}")
            return output_path

        except Exception as e:
            logger.error(f"Failed to export rendered view: {e}", exc_info=True)
            raise ExportError(
                f"Failed to export rendered view to {output_path}",
                context={"error": str(e)}
            )

    def export_rendered_view_bytes(
        self,
        image: np.ndarray,
        format: str = "PNG"
    ) -> bytes:
        """
        Export rendered image to bytes (for web transmission).

        Args:
            image: RGBA image array from render() or render_with_mask_overlay()
            format: Image format (PNG, JPEG)

        Returns:
            Image bytes

        Raises:
            ExportError: If export fails
        """
        try:
            pil_image = Image.fromarray(image, mode="RGBA")

            buffer = BytesIO()
            pil_image.save(buffer, format=format, optimize=True)
            buffer.seek(0)

            image_bytes = buffer.read()
            logger.debug(f"Exported rendered view to {len(image_bytes)} bytes")
            return image_bytes

        except Exception as e:
            logger.error(f"Failed to export rendered view bytes: {e}", exc_info=True)
            raise ExportError(
                "Failed to export rendered view to bytes",
                context={"error": str(e)}
            )


__all__ = ["VolumeRenderer"]
