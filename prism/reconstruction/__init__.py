"""
3D Reconstruction package for PRISM application.

Provides comprehensive 3D visualization capabilities:
- Volume rendering via ray casting with configurable transfer functions
- Surface rendering using marching cubes isosurface extraction
- Maximum/Minimum Intensity Projection (MIP/MinIP)
- Phase superimposition compositing for multi-phase visualization
- Multi-format export (NIfTI, VTK, STL, PNG, DICOM Secondary Capture)

All rendering is performed server-side for web delivery.
"""

from prism.reconstruction.volume_renderer import VolumeRenderer
from prism.reconstruction.surface_renderer import SurfaceRenderer
from prism.reconstruction.mip_renderer import MIPRenderer
from prism.reconstruction.overlay_composer import OverlayComposer
from prism.reconstruction.exporter import Exporter

__all__ = [
    "VolumeRenderer",
    "SurfaceRenderer",
    "MIPRenderer",
    "OverlayComposer",
    "Exporter",
]
