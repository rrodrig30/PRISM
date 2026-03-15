"""
RIFE-based isotropic volume interpolation.

Uses Real-Time Intermediate Flow Estimation (RIFE) to generate intermediate
CT slices with anatomically plausible interpolation, superior to linear or
spline methods for complex structures like renal vasculature.
"""

import torch
import numpy as np
from pathlib import Path
from typing import Tuple, Optional, Callable
from scipy.ndimage import zoom as scipy_zoom

from prism.core.logging import get_logger
from prism.core.exceptions import InterpolationError
from prism.core.config import config
from prism.utils.gpu_manager import GPUManager

logger = get_logger(__name__)


class RIFEInterpolationEngine:
    """
    Isotropic volume reconstruction via RIFE slice interpolation.

    RIFE (Real-Time Intermediate Flow Estimation) treats pairs of adjacent
    CT slices as consecutive video frames and generates intermediate slices
    using learned bidirectional optical flow. This produces more anatomically
    plausible interpolated slices than linear or spline interpolation,
    particularly for structures with complex geometry (renal vasculature,
    tumor boundaries).

    Processing strategy per axis:
      - Spacing ratio <= MAX_RIFE_RATIO: direct RIFE interpolation
      - Spacing ratio > LANCZOS_FALLBACK_RATIO: Lanczos pre-upscale to 2x,
        then RIFE refinement

    Default target: 1.0 mm isotropic. User-configurable via parameter.

    Example:
        engine = RIFEInterpolationEngine(model_path=Path('models/rife/model.pth'))
        interpolated, new_spacing = await engine.interpolate_volume(
            volume, current_spacing=(3.0, 0.5, 0.5), target_spacing=1.0
        )
    """

    def __init__(
        self,
        model_path: Path,
        device: Optional[str] = None,
        gpu_manager: Optional[GPUManager] = None
    ):
        """
        Initialize RIFE interpolation engine.

        Args:
            model_path: Path to pretrained RIFE model weights
            device: Device string ('cuda:0', 'cpu', etc.) or None for auto-detect
            gpu_manager: Optional GPUManager instance for memory management
        """
        self.model_path = model_path
        self.gpu_manager = gpu_manager or GPUManager()

        # Determine device
        if device is None:
            if config.FORCE_CPU:
                self.device = torch.device('cpu')
            else:
                self.device = self.gpu_manager.get_device()
        else:
            self.device = torch.device(device)

        # Load hyperparameters from config
        self.max_rife_ratio = config.RIFE_MAX_RATIO
        self.lanczos_fallback_ratio = config.RIFE_LANCZOS_FALLBACK_RATIO
        self.spacing_tolerance = config.SPACING_TOLERANCE

        # Load model
        self.model = self._load_model()

        logger.info(f"RIFE interpolation engine initialized on {self.device}")

    def _load_model(self) -> torch.nn.Module:
        """
        Load pretrained RIFE v4.25 HDv3 model weights.

        Expects flownet.pkl checkpoint containing IFNet state dict.
        Supports both raw state_dict and wrapped checkpoint formats.

        Returns:
            Loaded RIFE model in evaluation mode

        Raises:
            InterpolationError: If model file not found
        """
        if not self.model_path.exists():
            raise InterpolationError(
                f"RIFE model not found at {self.model_path}. "
                f"Run 'python scripts/download_models.py --rife' to download."
            )

        try:
            from prism.imaging._rife_arch import IFNet

            model = IFNet().to(self.device)

            # Load checkpoint
            checkpoint = torch.load(
                self.model_path, map_location=self.device,
                weights_only=False
            )

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint

            # Strip 'module.' prefix from DDP-trained checkpoints
            cleaned = {}
            for k, v in state_dict.items():
                cleaned[k.replace("module.", "")] = v

            model.load_state_dict(cleaned, strict=False)
            model.eval()

            logger.info(f"Loaded RIFE v4.25 HDv3 from {self.model_path}")
            return model

        except Exception as e:
            raise InterpolationError(f"Failed to load RIFE model: {e}")

    async def interpolate_volume(
        self,
        volume: np.ndarray,
        current_spacing: Tuple[float, float, float],
        target_spacing: Optional[float] = None,
        progress_callback: Optional[Callable] = None
    ) -> Tuple[np.ndarray, Tuple[float, float, float]]:
        """
        Interpolate volume to isotropic target spacing.

        Processes Z-axis first (typically the largest gap), then Y and X
        if their spacing exceeds the target.

        Args:
            volume: Input (Z, Y, X) array in HU
            current_spacing: Current voxel spacing (Z, Y, X) in mm
            target_spacing: Target isotropic spacing in mm (default from config)
            progress_callback: Optional async callable(stage, percent, message)

        Returns:
            Tuple of (interpolated_volume, new_spacing)

        Raises:
            InterpolationError: If interpolation fails
        """
        if target_spacing is None:
            target_spacing = config.DEFAULT_SPACING

        logger.info(
            f"Starting volume interpolation: "
            f"shape={volume.shape}, "
            f"current_spacing={current_spacing}, "
            f"target_spacing={target_spacing}"
        )

        result = volume.copy()
        new_spacing = list(current_spacing)

        # Determine which axes need interpolation
        axes_to_process = []
        for axis in range(3):
            if current_spacing[axis] > target_spacing * (1.0 + self.spacing_tolerance):
                ratio = current_spacing[axis] / target_spacing
                axes_to_process.append((axis, ratio))

        if not axes_to_process:
            logger.info("Volume already near target spacing, no interpolation needed")
            if progress_callback:
                await progress_callback(
                    stage='interpolate',
                    percent=100,
                    message='No interpolation needed'
                )
            return result, tuple(new_spacing)

        total_work = sum(r for _, r in axes_to_process)
        progress_done = 0.0

        # Process each axis
        for axis, ratio in axes_to_process:
            axis_name = ['Z (slice)', 'Y (coronal)', 'X (sagittal)'][axis]

            logger.info(
                f"Interpolating {axis_name}: "
                f"{current_spacing[axis]:.2f} mm -> {target_spacing:.2f} mm "
                f"(ratio: {ratio:.1f}x)"
            )

            if progress_callback:
                pct = int(progress_done / total_work * 100) if total_work > 0 else 0
                await progress_callback(
                    stage='interpolate',
                    percent=pct,
                    message=f'Processing {axis_name}...'
                )

            result = self._interpolate_axis(result, ratio, axis)
            new_spacing[axis] = target_spacing
            progress_done += ratio

        if progress_callback:
            await progress_callback(
                stage='interpolate',
                percent=100,
                message='Interpolation complete'
            )

        logger.info(
            f"Interpolation complete: "
            f"new_shape={result.shape}, new_spacing={tuple(new_spacing)}"
        )

        return result, tuple(new_spacing)

    def _interpolate_axis(
        self,
        volume: np.ndarray,
        ratio: float,
        axis: int
    ) -> np.ndarray:
        """
        Interpolate along a single axis.

        Moves the target axis to position 0, processes slice pairs,
        then moves it back.

        Args:
            volume: Input volume
            ratio: Interpolation ratio (output_spacing / input_spacing)
            axis: Axis index to interpolate (0=Z, 1=Y, 2=X)

        Returns:
            Interpolated volume
        """
        # Move target axis to front
        volume = np.moveaxis(volume, axis, 0)
        n_slices = volume.shape[0]
        n_output = int(np.round(n_slices * ratio))

        logger.debug(
            f"Interpolating axis {axis}: "
            f"{n_slices} slices -> {n_output} slices (ratio={ratio:.2f})"
        )

        # If ratio is very large, use Lanczos pre-upscaling
        if ratio > self.lanczos_fallback_ratio:
            logger.info(
                f"Ratio {ratio:.1f} exceeds threshold {self.lanczos_fallback_ratio}, "
                f"using Lanczos pre-upscale"
            )
            pre_ratio = ratio / 2.0
            volume = self._lanczos_upscale(volume, pre_ratio, axis=0)
            ratio = 2.0
            n_slices = volume.shape[0]
            n_output = int(np.round(n_slices * ratio))

        # Compute intermediate slice positions
        output_slices = []
        for i in range(n_output):
            # Map output index to continuous input position
            if n_output > 1:
                src_pos = i * (n_slices - 1) / (n_output - 1)
            else:
                src_pos = 0

            src_idx = int(np.floor(src_pos))
            t = src_pos - src_idx

            if t < 0.01 or src_idx >= n_slices - 1:
                # Close enough to an original slice, use it directly
                slice_idx = min(src_idx, n_slices - 1)
                output_slices.append(volume[slice_idx])
            else:
                # Generate intermediate via RIFE
                slice_a = volume[src_idx]
                slice_b = volume[src_idx + 1]
                intermediate = self._rife_interpolate_pair(slice_a, slice_b, t)
                output_slices.append(intermediate)

        result = np.stack(output_slices, axis=0)

        # Move axis back to original position
        result = np.moveaxis(result, 0, axis)

        return result

    @torch.no_grad()
    def _rife_interpolate_pair(
        self,
        slice_a: np.ndarray,
        slice_b: np.ndarray,
        t: float
    ) -> np.ndarray:
        """
        Generate intermediate slice between slice_a and slice_b at time t.

        Converts 2D grayscale slices to 3-channel pseudo-RGB for RIFE input,
        runs inference, and extracts single-channel result.

        Args:
            slice_a: First slice (H, W)
            slice_b: Second slice (H, W)
            t: Interpolation time (0.0 = slice_a, 1.0 = slice_b)

        Returns:
            Intermediate slice (H, W)
        """
        h, w = slice_a.shape

        # Normalize to [0, 1]
        a_norm = self._normalize_slice(slice_a)
        b_norm = self._normalize_slice(slice_b)

        # Stack to 3-channel and add batch dimension: (1, 3, H, W)
        a_tensor = torch.from_numpy(
            np.stack([a_norm] * 3, axis=0)[np.newaxis]
        ).float().to(self.device)

        b_tensor = torch.from_numpy(
            np.stack([b_norm] * 3, axis=0)[np.newaxis]
        ).float().to(self.device)

        # Pad to multiple of 128 to ensure clean divisions through all
        # 5 IFNet scale levels (16, 8, 4, 2, 1). Padding to 32 causes
        # internal feature map size mismatches at certain input dimensions.
        _pad_mult = 128
        ph = ((h - 1) // _pad_mult + 1) * _pad_mult
        pw = ((w - 1) // _pad_mult + 1) * _pad_mult

        pad_h = ph - h
        pad_w = pw - w

        a_padded = torch.nn.functional.pad(a_tensor, [0, pad_w, 0, pad_h], mode='replicate')
        b_padded = torch.nn.functional.pad(b_tensor, [0, pad_w, 0, pad_h], mode='replicate')

        # RIFE v4.25 HDv3 forward pass: concatenate inputs along channel dim
        x = torch.cat((a_padded, b_padded), 1)
        scale_list = [16, 8, 4, 2, 1]
        flow_list, mask, merged = self.model(x, timestep=t, scale_list=scale_list)

        # merged[-1] is the final interpolated frame (B, C, H, W)
        output = merged[-1]

        # Extract result and remove padding
        result = output[0, 0, :h, :w].cpu().numpy()  # Take first channel

        # Denormalize back to HU range
        return self._denormalize_slice(result, slice_a, slice_b)

    def _normalize_slice(self, s: np.ndarray) -> np.ndarray:
        """
        Normalize HU slice to [0, 1].

        Uses standard soft tissue window: -1000 to 2000 HU.

        Args:
            s: Slice in HU

        Returns:
            Normalized slice in [0, 1]
        """
        s_clipped = np.clip(s, -1000, 2000)
        normalized = (s_clipped + 1000.0) / 3000.0
        return normalized.astype(np.float32)

    def _denormalize_slice(
        self,
        normalized: np.ndarray,
        ref_a: np.ndarray,
        ref_b: np.ndarray
    ) -> np.ndarray:
        """
        Denormalize from [0, 1] back to HU range.

        Args:
            normalized: Normalized slice in [0, 1]
            ref_a: Reference slice A (for range validation)
            ref_b: Reference slice B (for range validation)

        Returns:
            Slice in HU
        """
        denormalized = normalized * 3000.0 - 1000.0
        return denormalized.astype(np.float32)

    def _lanczos_upscale(
        self,
        volume: np.ndarray,
        ratio: float,
        axis: int
    ) -> np.ndarray:
        """
        Lanczos interpolation fallback for large spacing ratios.

        Uses scipy zoom with order=4 (approximates Lanczos).

        Args:
            volume: Input volume
            ratio: Upscaling ratio
            axis: Axis to upscale

        Returns:
            Upscaled volume
        """
        zoom_factors = [1.0] * volume.ndim
        zoom_factors[axis] = ratio

        logger.debug(f"Lanczos upscale: zoom_factors={zoom_factors}")

        upscaled = scipy_zoom(volume, zoom_factors, order=4)

        return upscaled.astype(volume.dtype)

    def clear_cache(self):
        """Clear GPU cache to free memory."""
        if self.gpu_manager:
            self.gpu_manager.clear_cache()
