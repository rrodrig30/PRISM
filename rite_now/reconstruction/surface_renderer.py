"""
Surface rendering using marching cubes isosurface extraction.

Implements 3D surface extraction and rendering for anatomical structures
with smoothing, decimation, and multi-label visualization capabilities.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import pyvista as pv
from PIL import Image
from skimage import measure

from rite_now.core.config import config
from rite_now.core.exceptions import RiteNowError
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class SurfaceRenderer:
    """
    Surface renderer using marching cubes for isosurface extraction.

    Provides 3D surface extraction from volumes and label masks,
    with smoothing, decimation, and rendering capabilities.
    """

    def __init__(
        self,
        offscreen: bool = True,
        window_size: Tuple[int, int] = (1024, 768)
    ) -> None:
        """
        Initialize surface renderer.

        Args:
            offscreen: Whether to render offscreen (required for server operation)
            window_size: Rendering window size as (width, height)
        """
        self.offscreen = offscreen
        self.window_size = window_size
        self.plotter: Optional[pv.Plotter] = None
        self.smoothing_iterations = config.RECON_SURFACE_SMOOTHING

        logger.info(
            f"Initialized SurfaceRenderer with window size {window_size}, "
            f"smoothing iterations: {self.smoothing_iterations}"
        )

    def extract_surface(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        threshold: float,
        label_value: Optional[int] = None
    ) -> pv.PolyData:
        """
        Extract isosurface from volume using marching cubes.

        Args:
            volume: 3D volume array (Z, Y, X)
            spacing: Voxel spacing in mm as (Z, Y, X)
            threshold: Threshold value for isosurface extraction
            label_value: If provided, extract surface for this specific label value

        Returns:
            PyVista PolyData mesh

        Raises:
            RiteNowError: If surface extraction fails
        """
        try:
            logger.info(
                f"Extracting surface from volume {volume.shape} "
                f"at threshold {threshold}"
            )

            # If label value specified, create binary mask
            if label_value is not None:
                binary_volume = (volume == label_value).astype(np.uint8)
                threshold = 0.5
            else:
                binary_volume = volume

            # Apply marching cubes
            verts, faces, normals, values = measure.marching_cubes(
                binary_volume,
                level=threshold,
                spacing=spacing,
                allow_degenerate=False
            )

            # Create PyVista mesh
            # faces need to be in format [n_points, i, j, k]
            faces_pv = np.hstack([
                np.full((faces.shape[0], 1), 3),
                faces
            ]).flatten()

            mesh = pv.PolyData(verts, faces_pv)

            # Compute normals for proper shading
            mesh.compute_normals(inplace=True)

            logger.info(
                f"Extracted surface with {mesh.n_points} vertices, "
                f"{mesh.n_faces} faces"
            )

            return mesh

        except Exception as e:
            logger.error(f"Surface extraction failed: {e}", exc_info=True)
            raise RiteNowError(
                "Surface extraction failed",
                context={
                    "error": str(e),
                    "threshold": threshold,
                    "volume_shape": volume.shape
                }
            )

    def smooth_surface(
        self,
        mesh: pv.PolyData,
        iterations: Optional[int] = None
    ) -> pv.PolyData:
        """
        Smooth surface mesh using Laplacian smoothing.

        Args:
            mesh: Input PyVista PolyData mesh
            iterations: Number of smoothing iterations (uses config default if None)

        Returns:
            Smoothed PyVista PolyData mesh
        """
        if iterations is None:
            iterations = self.smoothing_iterations

        logger.info(f"Smoothing surface with {iterations} iterations")

        smoothed = mesh.smooth(
            n_iter=iterations,
            relaxation_factor=0.1,
            feature_angle=120.0,
            boundary_smoothing=True,
            feature_smoothing=False
        )

        logger.info(
            f"Smoothed surface: {smoothed.n_points} vertices, "
            f"{smoothed.n_faces} faces"
        )

        return smoothed

    def decimate_mesh(
        self,
        mesh: pv.PolyData,
        target_reduction: float = 0.5
    ) -> pv.PolyData:
        """
        Reduce mesh complexity using quadric decimation.

        Args:
            mesh: Input PyVista PolyData mesh
            target_reduction: Target reduction ratio (0.5 = reduce by 50%)

        Returns:
            Decimated PyVista PolyData mesh

        Raises:
            RiteNowError: If decimation fails
        """
        try:
            if not 0.0 < target_reduction < 1.0:
                raise ValueError(f"target_reduction must be in (0, 1), got {target_reduction}")

            logger.info(f"Decimating mesh with target reduction {target_reduction}")

            decimated = mesh.decimate(
                target_reduction=target_reduction,
                volume_preservation=True,
                attribute_error=False,
                boundary_vertex_deletion=False
            )

            logger.info(
                f"Decimated mesh: {decimated.n_points} vertices "
                f"(from {mesh.n_points}), "
                f"{decimated.n_faces} faces (from {mesh.n_faces})"
            )

            return decimated

        except Exception as e:
            logger.error(f"Mesh decimation failed: {e}", exc_info=True)
            raise RiteNowError(
                "Mesh decimation failed",
                context={"error": str(e), "target_reduction": target_reduction}
            )

    def render_surface(
        self,
        mesh: pv.PolyData,
        color: Tuple[float, float, float] = (0.8, 0.8, 0.8),
        opacity: float = 1.0,
        background: str = "black"
    ) -> np.ndarray:
        """
        Render surface mesh to image.

        Args:
            mesh: PyVista PolyData mesh to render
            color: RGB color tuple (values in [0, 1])
            opacity: Opacity (0 = transparent, 1 = opaque)
            background: Background color

        Returns:
            RGBA image array with shape (height, width, 4) and dtype uint8

        Raises:
            RiteNowError: If rendering fails
        """
        try:
            logger.info(f"Rendering surface with {mesh.n_faces} faces")

            # Setup plotter
            self.plotter = pv.Plotter(
                off_screen=self.offscreen,
                window_size=self.window_size,
                lighting="three lights"
            )
            self.plotter.set_background(background)

            # Add mesh
            self.plotter.add_mesh(
                mesh,
                color=color,
                opacity=opacity,
                smooth_shading=True,
                specular=0.5,
                specular_power=15,
                ambient=0.2,
                diffuse=0.8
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

            logger.info(f"Rendered surface to image {image.shape}")
            return image.astype(np.uint8)

        except Exception as e:
            logger.error(f"Surface rendering failed: {e}", exc_info=True)
            if self.plotter is not None:
                self.plotter.close()
                self.plotter = None
            raise RiteNowError(
                "Surface rendering failed",
                context={"error": str(e)}
            )

    def render_multi_label(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        labels_dict: Dict[int, str],
        colors_dict: Dict[int, Tuple[float, float, float]],
        opacity: float = 1.0,
        smooth: bool = True,
        decimate: bool = False,
        background: str = "black"
    ) -> np.ndarray:
        """
        Render multiple labeled structures as colored surfaces.

        Args:
            volume: 3D label mask array (Z, Y, X) with integer labels
            spacing: Voxel spacing in mm as (Z, Y, X)
            labels_dict: Mapping from label ID to structure name
            colors_dict: Mapping from label ID to RGB color tuple (values in [0, 1])
            opacity: Opacity for all surfaces
            smooth: Whether to apply smoothing
            decimate: Whether to decimate meshes for performance
            background: Background color

        Returns:
            RGBA image array with shape (height, width, 4) and dtype uint8

        Raises:
            RiteNowError: If rendering fails
        """
        try:
            logger.info(
                f"Rendering {len(labels_dict)} labeled structures "
                f"from volume {volume.shape}"
            )

            # Setup plotter
            self.plotter = pv.Plotter(
                off_screen=self.offscreen,
                window_size=self.window_size,
                lighting="three lights"
            )
            self.plotter.set_background(background)

            # Extract and render each label
            for label_id, label_name in labels_dict.items():
                if label_id == 0:
                    continue  # Skip background

                # Extract surface for this label
                try:
                    mesh = self.extract_surface(
                        volume=volume,
                        spacing=spacing,
                        threshold=0.5,
                        label_value=label_id
                    )

                    # Apply smoothing if requested
                    if smooth:
                        mesh = self.smooth_surface(mesh)

                    # Apply decimation if requested
                    if decimate:
                        mesh = self.decimate_mesh(mesh, target_reduction=0.5)

                    # Get color for this label
                    color = colors_dict.get(label_id, (1.0, 0.0, 0.0))

                    # Add to plotter
                    self.plotter.add_mesh(
                        mesh,
                        color=color,
                        opacity=opacity,
                        smooth_shading=True,
                        specular=0.5,
                        specular_power=15,
                        label=label_name
                    )

                    logger.debug(
                        f"Added label {label_id} ({label_name}) with color {color}"
                    )

                except Exception as e:
                    logger.warning(
                        f"Failed to extract surface for label {label_id} "
                        f"({label_name}): {e}"
                    )
                    continue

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

            logger.info(f"Rendered multi-label surface to image {image.shape}")
            return image.astype(np.uint8)

        except Exception as e:
            logger.error(f"Multi-label surface rendering failed: {e}", exc_info=True)
            if self.plotter is not None:
                self.plotter.close()
                self.plotter = None
            raise RiteNowError(
                "Multi-label surface rendering failed",
                context={"error": str(e), "num_labels": len(labels_dict)}
            )

    def compute_mesh_statistics(
        self,
        mesh: pv.PolyData,
        spacing: Tuple[float, float, float]
    ) -> Dict[str, float]:
        """
        Compute geometric statistics for a mesh.

        Args:
            mesh: PyVista PolyData mesh
            spacing: Voxel spacing in mm as (Z, Y, X) for volume calculation

        Returns:
            Dictionary with volume_ml, surface_area_mm2, vertex_count, face_count
        """
        try:
            # Compute volume (convert mm³ to mL)
            volume_mm3 = mesh.volume
            volume_ml = volume_mm3 / 1000.0

            # Compute surface area
            surface_area_mm2 = mesh.area

            stats = {
                "volume_ml": float(volume_ml),
                "surface_area_mm2": float(surface_area_mm2),
                "vertex_count": int(mesh.n_points),
                "face_count": int(mesh.n_faces),
            }

            logger.info(
                f"Mesh statistics: {stats['volume_ml']:.2f} mL, "
                f"{stats['surface_area_mm2']:.2f} mm², "
                f"{stats['vertex_count']} vertices, "
                f"{stats['face_count']} faces"
            )

            return stats

        except Exception as e:
            logger.error(f"Failed to compute mesh statistics: {e}", exc_info=True)
            return {
                "volume_ml": 0.0,
                "surface_area_mm2": 0.0,
                "vertex_count": mesh.n_points,
                "face_count": mesh.n_faces,
            }

    def set_camera_position(
        self,
        azimuth: float,
        elevation: float,
        distance_factor: float = 1.5
    ) -> None:
        """
        Set camera position for next render.

        Args:
            azimuth: Azimuth angle in degrees
            elevation: Elevation angle in degrees
            distance_factor: Distance multiplier from default
        """
        if self.plotter is not None:
            self.plotter.camera.azimuth = azimuth
            self.plotter.camera.elevation = elevation
            self.plotter.camera.zoom(distance_factor)
            logger.debug(
                f"Set camera: azimuth={azimuth}, elevation={elevation}, "
                f"distance={distance_factor}"
            )


__all__ = ["SurfaceRenderer"]
