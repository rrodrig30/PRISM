"""
3D scene data serving for VTK.js viewer.

Generates mesh and volume data from segmentation masks and volumes
for client-side 3D rendering.
"""

import base64
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.ndimage import zoom as scipy_zoom

from rite_now.core.config import config
from rite_now.core.logging import get_logger
from rite_now.db.models import PatientStudy
from rite_now.reconstruction.surface_renderer import SurfaceRenderer
from rite_now.reconstruction.volume_renderer import VolumeRenderer
from rite_now.reconstruction.mip_renderer import MIPRenderer

logger = get_logger(__name__)


class SceneServer:
    """
    Serves 3D scene data for browser-based VTK.js viewer.

    Generates mesh data (for surface rendering) or volume data (for volume
    rendering) from segmentation masks and CT volumes. Data is serialized
    to JSON-compatible format for transmission to browser.

    Rendering modes:
    - 'surface': Marching cubes isosurface meshes (vertices + faces)
    - 'volume': Downsampled volume with transfer function parameters
    - 'mip': Maximum intensity projection (2D image)
    """

    def __init__(self):
        """Initialize scene server with renderers."""
        self.surface_renderer = SurfaceRenderer()
        self.volume_renderer = VolumeRenderer()
        self.mip_renderer = MIPRenderer()

    def get_scene_data(
        self,
        study: PatientStudy,
        mode: str,
        structures: List[int],
        overlay: bool = False,
    ) -> Dict[str, Any]:
        """
        Generate 3D scene data for study.

        Args:
            study: PatientStudy with segmentation and volume data.
            mode: Rendering mode ('surface', 'volume', or 'mip').
            structures: List of structure label IDs to include.
            overlay: Whether to include subtraction overlay colors.

        Returns:
            Dictionary with scene data ready for JSON serialization.

        Raises:
            ValueError: If required data not available or invalid mode.
        """
        if mode == "surface":
            return self._generate_surface_scene(study, structures, overlay)
        elif mode == "volume":
            return self._generate_volume_scene(study, structures, overlay)
        elif mode == "mip":
            return self._generate_mip_scene(study, structures)
        else:
            raise ValueError(f"Unknown rendering mode: {mode}")

    def _generate_surface_scene(
        self, study: PatientStudy, structures: List[int], overlay: bool
    ) -> Dict[str, Any]:
        """
        Generate surface mesh scene data.

        Args:
            study: PatientStudy object.
            structures: Structure labels to render.
            overlay: Include subtraction overlay.

        Returns:
            Dictionary with mesh data for each structure.
        """
        if study.segmentation is None:
            raise ValueError("No segmentation available for surface rendering")

        # Use edited mask if available
        mask = study.edited_mask if study.edited_mask is not None else study.segmentation.mask
        spacing = study.interpolated_spacing

        if spacing is None:
            raise ValueError("No spacing information available")

        # If no structures specified, use all available labels
        if not structures:
            structures = study.segmentation.get_all_labels()

        meshes = []

        for label in structures:
            # Extract mesh for this label using marching cubes
            try:
                mesh = self.surface_renderer.extract_surface(
                    volume=mask,
                    spacing=spacing,
                    threshold=0.5,
                    label_value=label,
                )
                mesh = self.surface_renderer.smooth_surface(mesh)
            except Exception as e:
                logger.warning(f"Failed to extract mesh for label {label}: {e}")
                continue

            # Get label name and color
            label_name = study.segmentation.get_label_name(label)
            color = self._get_label_color(label)

            # Extract vertex/face arrays from PyVista mesh
            vertices = np.array(mesh.points, dtype=np.float32)
            faces = mesh.faces.reshape(-1, 4)[:, 1:].astype(np.int32)
            normals = np.array(mesh.point_normals, dtype=np.float32) if mesh.point_normals is not None else np.zeros_like(vertices)

            meshes.append({
                "label": label,
                "name": label_name,
                "vertices": self._array_to_base64(vertices),
                "faces": self._array_to_base64(faces),
                "normals": self._array_to_base64(normals),
                "vertex_count": len(vertices),
                "face_count": len(faces),
                "color": color,
                "opacity": 0.9 if label != config.MASK_TUMOR_LABEL else 0.7,
            })

        return {
            "mode": "surface",
            "meshes": meshes,
            "spacing": spacing,
            "overlay": overlay,
        }

    def _generate_volume_scene(
        self, study: PatientStudy, structures: List[int], overlay: bool
    ) -> Dict[str, Any]:
        """
        Generate volume rendering scene data.

        Args:
            study: PatientStudy object.
            structures: Structure labels (used for masking if specified).
            overlay: Include subtraction overlay.

        Returns:
            Dictionary with downsampled volume data and transfer function.
        """
        # Get volume data (prefer interpolated)
        volume = None
        for phase_key in ["arterial", "venous", "noncontrast"]:
            from rite_now.db.models import Phase
            try:
                phase = Phase.from_string(phase_key)
                if phase in study.interpolated_phases:
                    volume = study.interpolated_phases[phase]
                    break
            except ValueError:
                continue

        if volume is None:
            raise ValueError("No volume data available for volume rendering")

        spacing = study.interpolated_spacing
        if spacing is None:
            raise ValueError("No spacing information available")

        # Downsample for efficient transmission (max 256^3)
        downsampled, downsample_factor = self._downsample_volume(volume, max_dimension=256)

        # If structures specified, create mask
        mask_data = None
        if structures and study.segmentation is not None:
            mask = study.edited_mask if study.edited_mask is not None else study.segmentation.mask

            # Create binary mask for selected structures
            combined_mask = np.zeros_like(mask, dtype=np.uint8)
            for label in structures:
                combined_mask[mask == label] = 1

            # Downsample mask
            downsampled_mask, _ = self._downsample_volume(combined_mask, max_dimension=256)
            mask_data = self._array_to_base64(downsampled_mask.astype(np.uint8))

        # Parse transfer function from config
        tf_points = self._parse_transfer_function(config.RECON_VOLUME_OPACITY_POINTS)

        return {
            "mode": "volume",
            "volume_data": self._array_to_base64(downsampled.astype(np.float32)),
            "mask_data": mask_data,
            "shape": list(downsampled.shape),
            "spacing": [s * downsample_factor for s in spacing],
            "downsample_factor": downsample_factor,
            "transfer_function": tf_points,
            "overlay": overlay,
        }

    def _generate_mip_scene(
        self, study: PatientStudy, structures: List[int]
    ) -> Dict[str, Any]:
        """
        Generate maximum intensity projection scene data.

        Args:
            study: PatientStudy object.
            structures: Structure labels (for reference, not used in MIP).

        Returns:
            Dictionary with MIP projection image.
        """
        # Get volume data
        volume = None
        for phase_key in ["arterial", "venous", "noncontrast"]:
            from rite_now.db.models import Phase
            try:
                phase = Phase.from_string(phase_key)
                if phase in study.interpolated_phases:
                    volume = study.interpolated_phases[phase]
                    break
            except ValueError:
                continue

        if volume is None:
            raise ValueError("No volume data available for MIP rendering")

        # Generate MIP along specified axis
        axis = config.RECON_MIP_AXIS
        mip_image = self.mip_renderer.render_mip(volume, axis=axis)

        # Apply window/level for display
        from rite_now.imaging.preprocessing import apply_window_level
        windowed = apply_window_level(mip_image, center=40.0, width=400.0)

        return {
            "mode": "mip",
            "image_data": self._array_to_base64(windowed),
            "shape": list(mip_image.shape),
            "axis": axis,
        }

    def _get_label_color(self, label: int) -> List[int]:
        """
        Get RGB color for a structure label.

        Args:
            label: Structure label ID.

        Returns:
            RGB color as [R, G, B] in range [0, 255].
        """
        # Default color mapping
        color_map = {
            1: [255, 100, 100],   # Kidney left - light red
            2: [100, 255, 100],   # Kidney right - light green
            3: [255, 0, 0],       # Renal artery left - red
            4: [255, 100, 0],     # Renal artery right - orange-red
            5: [0, 0, 255],       # Renal vein left - blue
            6: [100, 100, 255],   # Renal vein right - light blue
            7: [255, 0, 0],       # Aorta - red
            8: [0, 0, 255],       # IVC - blue
            10: [255, 255, 0],    # Tumor - yellow (from config)
        }

        return color_map.get(label, [200, 200, 200])  # Default gray

    def _parse_transfer_function(self, tf_string: str) -> List[Dict[str, float]]:
        """
        Parse transfer function string from config.

        Args:
            tf_string: String like "0:0.0,500:0.3,1000:0.6,2000:1.0"

        Returns:
            List of {value, opacity} dictionaries.
        """
        points = []

        for pair in tf_string.split(","):
            try:
                value_str, opacity_str = pair.split(":")
                points.append({
                    "value": float(value_str),
                    "opacity": float(opacity_str),
                })
            except (ValueError, IndexError):
                logger.warning(f"Invalid transfer function point: {pair}")
                continue

        if not points:
            # Default fallback
            points = [
                {"value": 0, "opacity": 0.0},
                {"value": 500, "opacity": 0.3},
                {"value": 1000, "opacity": 0.6},
                {"value": 2000, "opacity": 1.0},
            ]

        return points

    def _downsample_volume(
        self, volume: np.ndarray, max_dimension: int = 256
    ) -> tuple:
        """
        Downsample volume for efficient web transmission.

        Args:
            volume: 3D numpy array.
            max_dimension: Maximum allowed dimension size.

        Returns:
            Tuple of (downsampled_volume, downsample_factor).
        """
        max_dim = max(volume.shape)
        if max_dim <= max_dimension:
            return volume, 1.0

        downsample_factor = max_dimension / max_dim
        zoom_factors = [downsample_factor] * 3
        downsampled = scipy_zoom(volume, zoom_factors, order=1)
        return downsampled, 1.0 / downsample_factor

    def _array_to_base64(self, array: np.ndarray) -> str:
        """
        Convert numpy array to base64-encoded string.

        Args:
            array: Numpy array to encode.

        Returns:
            Base64-encoded string of array bytes.
        """
        # Ensure contiguous memory layout
        if not array.flags["C_CONTIGUOUS"]:
            array = np.ascontiguousarray(array)

        # Convert to bytes and encode
        array_bytes = array.tobytes()
        encoded = base64.b64encode(array_bytes).decode("ascii")

        return encoded


# Export main class
__all__ = ["SceneServer"]
