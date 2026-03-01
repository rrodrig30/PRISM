"""
3D Reconstruction package for RITE-NOW application.

Provides comprehensive 3D visualization capabilities:
- Volume rendering via ray casting with configurable transfer functions
- Surface rendering using marching cubes isosurface extraction
- Maximum/Minimum Intensity Projection (MIP/MinIP)
- Phase superimposition compositing for multi-phase visualization
- Multi-format export (NIfTI, VTK, STL, PNG, DICOM Secondary Capture)

All rendering is performed server-side for web delivery.
"""

from rite_now.reconstruction.volume_renderer import VolumeRenderer
from rite_now.reconstruction.surface_renderer import SurfaceRenderer
from rite_now.reconstruction.mip_renderer import MIPRenderer
from rite_now.reconstruction.overlay_composer import OverlayComposer
from rite_now.reconstruction.exporter import Exporter

__all__ = [
    "VolumeRenderer",
    "SurfaceRenderer",
    "MIPRenderer",
    "OverlayComposer",
    "Exporter",
]
