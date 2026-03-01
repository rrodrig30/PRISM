"""
Image preprocessing utilities for CT volumes.

Provides functions for HU normalization, windowing, padding, resampling,
and other fundamental image processing operations used throughout the pipeline.
"""

import numpy as np
from typing import Tuple
from scipy.ndimage import zoom

from rite_now.core.config import get_config
from rite_now.core.logging import get_logger

logger = get_logger(__name__)
config = get_config()


def normalize_hu(
    volume: np.ndarray,
    min_hu: float = -1000.0,
    max_hu: float = 2000.0
) -> np.ndarray:
    """
    Normalize HU volume to [0, 1] range.

    Args:
        volume: Input volume in Hounsfield Units
        min_hu: Minimum HU value for clipping (soft tissue window)
        max_hu: Maximum HU value for clipping

    Returns:
        Normalized volume in [0, 1] range

    Example:
        >>> volume_hu = np.array([[-1000, 0, 1000, 2000]])
        >>> normalized = normalize_hu(volume_hu)
        >>> np.allclose(normalized, [[0.0, 0.333, 0.666, 1.0]], atol=0.01)
        True
    """
    clipped = np.clip(volume, min_hu, max_hu)
    normalized = (clipped - min_hu) / (max_hu - min_hu)
    return normalized.astype(np.float32)


def denormalize_hu(
    normalized: np.ndarray,
    min_hu: float = -1000.0,
    max_hu: float = 2000.0
) -> np.ndarray:
    """
    Denormalize from [0, 1] back to HU range.

    Args:
        normalized: Normalized volume in [0, 1]
        min_hu: Minimum HU value used during normalization
        max_hu: Maximum HU value used during normalization

    Returns:
        Volume in original HU scale

    Example:
        >>> normalized = np.array([[0.0, 0.5, 1.0]])
        >>> hu = denormalize_hu(normalized)
        >>> np.allclose(hu, [[-1000, 500, 2000]])
        True
    """
    denormalized = normalized * (max_hu - min_hu) + min_hu
    return denormalized.astype(np.float32)


def apply_window_level(
    image: np.ndarray,
    center: float,
    width: float
) -> np.ndarray:
    """
    Apply window/level transformation to produce 8-bit grayscale image.

    Converts HU values to display intensities using the standard DICOM
    windowing formula. Values outside the window are clipped.

    Args:
        image: Input image in HU
        center: Window center (level) in HU
        width: Window width in HU

    Returns:
        8-bit grayscale image (0-255)

    Example:
        >>> # Soft tissue window: center=40, width=400
        >>> image_hu = np.array([[-200, 40, 240, 500]])
        >>> windowed = apply_window_level(image_hu, center=40, width=400)
        >>> # -200 -> 0, 40 -> 128, 240 -> 255, 500 -> 255 (clipped)
    """
    lower = center - width / 2.0
    upper = center + width / 2.0

    windowed = (image - lower) / (upper - lower) * 255.0
    windowed = np.clip(windowed, 0, 255)

    return windowed.astype(np.uint8)


def clip_and_rescale(
    volume: np.ndarray,
    percentile_low: float = 0.5,
    percentile_high: float = 99.5
) -> np.ndarray:
    """
    Clip volume to percentile range and rescale to [0, 1].

    Useful for removing outliers and improving contrast for visualization.

    Args:
        volume: Input volume (any range)
        percentile_low: Lower percentile for clipping (0-100)
        percentile_high: Upper percentile for clipping (0-100)

    Returns:
        Rescaled volume in [0, 1] range

    Example:
        >>> volume = np.random.randn(10, 10, 10) * 100 + 50
        >>> rescaled = clip_and_rescale(volume)
        >>> assert 0.0 <= rescaled.min() and rescaled.max() <= 1.0
    """
    if volume.size == 0:
        return volume

    p_low = np.percentile(volume, percentile_low)
    p_high = np.percentile(volume, percentile_high)

    clipped = np.clip(volume, p_low, p_high)

    value_range = p_high - p_low
    if value_range > 0:
        rescaled = (clipped - p_low) / value_range
    else:
        rescaled = np.zeros_like(clipped)

    return rescaled.astype(np.float32)


def pad_to_multiple(
    array: np.ndarray,
    multiple: int = 32
) -> Tuple[np.ndarray, Tuple[int, ...]]:
    """
    Pad array dimensions to be multiples of specified value.

    Required for neural networks with specific input size constraints
    (e.g., RIFE requires dimensions divisible by 32).

    Args:
        array: Input array of any dimension
        multiple: Target multiple for all dimensions

    Returns:
        Tuple of (padded_array, original_shape)

    Example:
        >>> array = np.ones((50, 60, 70))
        >>> padded, orig_shape = pad_to_multiple(array, multiple=32)
        >>> assert all(d % 32 == 0 for d in padded.shape)
        >>> assert orig_shape == (50, 60, 70)
    """
    original_shape = array.shape

    # Calculate padding needed for each dimension
    pad_widths = []
    for dim in original_shape:
        remainder = dim % multiple
        if remainder == 0:
            pad_widths.append((0, 0))
        else:
            pad_needed = multiple - remainder
            pad_widths.append((0, pad_needed))

    padded = np.pad(array, pad_widths, mode='edge')

    return padded, original_shape


def unpad(
    array: np.ndarray,
    original_shape: Tuple[int, ...]
) -> np.ndarray:
    """
    Remove padding to restore original shape.

    Reverses the operation performed by pad_to_multiple().

    Args:
        array: Padded array
        original_shape: Target shape to crop to

    Returns:
        Cropped array with original dimensions

    Example:
        >>> padded = np.ones((64, 64, 96))
        >>> original = unpad(padded, original_shape=(50, 60, 70))
        >>> assert original.shape == (50, 60, 70)
    """
    slices = tuple(slice(0, dim) for dim in original_shape)
    return array[slices]


def resample_volume(
    volume: np.ndarray,
    current_spacing: Tuple[float, float, float],
    target_spacing: Tuple[float, float, float],
    order: int = 3
) -> np.ndarray:
    """
    Resample volume to target spacing using scipy zoom.

    Uses spline interpolation for smooth resampling. This is a fallback
    method; RIFE interpolation is preferred for anisotropic data.

    Args:
        volume: Input volume (Z, Y, X)
        current_spacing: Current voxel spacing (Z, Y, X) in mm
        target_spacing: Target voxel spacing (Z, Y, X) in mm
        order: Spline interpolation order (0=nearest, 1=linear, 3=cubic)

    Returns:
        Resampled volume with target spacing

    Example:
        >>> volume = np.random.rand(50, 256, 256)
        >>> # Resample from 3mm x 0.5mm x 0.5mm to 1mm isotropic
        >>> resampled = resample_volume(
        ...     volume,
        ...     current_spacing=(3.0, 0.5, 0.5),
        ...     target_spacing=(1.0, 1.0, 1.0),
        ...     order=3
        ... )
        >>> # Expected output shape: (150, 128, 128)
    """
    zoom_factors = [
        current_spacing[i] / target_spacing[i]
        for i in range(3)
    ]

    logger.info(
        f"Resampling volume with scipy (order={order}): "
        f"zoom factors = {zoom_factors}"
    )

    resampled = zoom(volume, zoom_factors, order=order, mode='nearest')

    return resampled.astype(volume.dtype)


def extract_central_region(
    volume: np.ndarray,
    fraction: float = 0.3
) -> np.ndarray:
    """
    Extract central region of volume for analysis.

    Useful for computing statistics on the anatomical region of interest
    (e.g., central abdomen for renal imaging) while excluding peripheral
    artifacts and patient table.

    Args:
        volume: Input volume (Z, Y, X)
        fraction: Fraction of each dimension to extract (centered)

    Returns:
        Central crop of volume

    Example:
        >>> volume = np.random.rand(100, 512, 512)
        >>> central = extract_central_region(volume, fraction=0.3)
        >>> # Output shape: (30, 154, 154)
        >>> assert central.shape[0] == int(100 * 0.3)
    """
    if not 0 < fraction <= 1.0:
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    z, y, x = volume.shape

    # Calculate crop bounds
    z_size = int(z * fraction)
    y_size = int(y * fraction)
    x_size = int(x * fraction)

    z_start = (z - z_size) // 2
    y_start = (y - y_size) // 2
    x_start = (x - x_size) // 2

    z_end = z_start + z_size
    y_end = y_start + y_size
    x_end = x_start + x_size

    central = volume[z_start:z_end, y_start:y_end, x_start:x_end]

    logger.debug(
        f"Extracted central region: {volume.shape} -> {central.shape} "
        f"(fraction={fraction})"
    )

    return central
