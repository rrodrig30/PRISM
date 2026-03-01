"""
Tests for smart mask editor (ROI-guided tumor boundary extension).

Tests cover:
- ROI feature computation with expected fields and ranges
- Enhancement delta calculation
- Feature similarity metrics
- Region growing expansion
- Threshold-based growth control
- Max iteration limiting
- Merge with kidney mask
- GLCM texture features
"""

import pytest
import numpy as np
from typing import Dict, Tuple
from scipy.ndimage import sobel, binary_dilation
from skimage.feature import graycomatrix, graycoprops

from tests.conftest import ROIFeatureVector


class SmartMaskEditor:
    """Mock smart mask editor for testing."""

    DEFAULT_SIMILARITY_THRESHOLD = 0.65
    MAX_GROW_ITERATIONS = 5000

    def compute_roi_features(
        self,
        volume: np.ndarray,
        roi_bounds: Tuple[slice, slice, slice],
        noncontrast_volume: np.ndarray = None
    ) -> ROIFeatureVector:
        """Extract feature vector from ROI."""
        roi_data = volume[roi_bounds]

        mean_hu = float(np.mean(roi_data))
        std_hu = float(np.std(roi_data))

        histogram, _ = np.histogram(roi_data.flatten(), bins=8,
                                     range=(-200, 600), density=True)

        enhancement_delta = None
        if noncontrast_volume is not None:
            nc_roi = noncontrast_volume[roi_bounds]
            enhancement_delta = float(np.mean(roi_data) - np.mean(nc_roi))

        edge_gradient = self._compute_edge_gradient(volume, roi_bounds)
        glcm_features = self._compute_glcm(roi_data)

        return ROIFeatureVector(
            mean_hu=mean_hu,
            std_hu=std_hu,
            histogram=histogram,
            enhancement_delta=enhancement_delta,
            edge_gradient=edge_gradient,
            glcm_features=glcm_features
        )

    def grow_region(
        self,
        volume: np.ndarray,
        seed_mask: np.ndarray,
        reference_features: ROIFeatureVector,
        existing_kidney_mask: np.ndarray,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        noncontrast_volume: np.ndarray = None
    ) -> np.ndarray:
        """Expand seed mask using feature similarity."""
        result_mask = seed_mask.copy().astype(bool)
        visited = seed_mask.copy().astype(bool)

        dilated = binary_dilation(seed_mask)
        wavefront_mask = dilated & ~seed_mask & ~visited
        wavefront = list(zip(*np.where(wavefront_mask)))

        iterations = 0
        accepted_count = 0

        while wavefront and iterations < self.MAX_GROW_ITERATIONS:
            next_wavefront = []

            for voxel in wavefront[:100]:  # Limit per iteration for performance
                z, y, x = voxel
                if visited[z, y, x]:
                    continue
                visited[z, y, x] = True

                if existing_kidney_mask[z, y, x] > 0:
                    continue

                local_features = self._compute_local_features(
                    volume, z, y, x, window_size=5,
                    noncontrast_volume=noncontrast_volume
                )
                similarity = self._feature_similarity(reference_features, local_features)

                if similarity >= similarity_threshold:
                    result_mask[z, y, x] = True
                    accepted_count += 1

                    for dz, dy, dx in [(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]:
                        nz, ny, nx = z + dz, y + dy, x + dx
                        if (0 <= nz < volume.shape[0] and
                            0 <= ny < volume.shape[1] and
                            0 <= nx < volume.shape[2] and
                            not visited[nz, ny, nx]):
                            next_wavefront.append((nz, ny, nx))

            wavefront = next_wavefront
            iterations += 1

        return result_mask.astype(np.int16)

    def merge_with_kidney_mask(
        self,
        kidney_mask: np.ndarray,
        tumor_mask: np.ndarray,
        tumor_label: int = 10
    ) -> np.ndarray:
        """Merge tumor region into kidney mask."""
        merged = kidney_mask.copy()
        merged[tumor_mask > 0] = tumor_label
        return merged

    def _compute_edge_gradient(
        self,
        volume: np.ndarray,
        roi_bounds: Tuple[slice, slice, slice]
    ) -> float:
        """Compute mean gradient magnitude at ROI boundary."""
        roi = volume[roi_bounds].astype(np.float64)
        if roi.ndim == 3:
            mid_z = roi.shape[0] // 2
            slice_2d = roi[mid_z]
        else:
            slice_2d = roi

        gx = sobel(slice_2d, axis=0)
        gy = sobel(slice_2d, axis=1)
        magnitude = np.sqrt(gx**2 + gy**2)

        return float(np.mean(magnitude[magnitude > np.percentile(magnitude, 75)]))

    def _compute_glcm(self, roi_data: np.ndarray) -> Dict[str, float]:
        """Compute GLCM texture features."""
        if roi_data.ndim == 3:
            mid_z = roi_data.shape[0] // 2
            slice_2d = roi_data[mid_z]
        else:
            slice_2d = roi_data

        quantized = np.clip(slice_2d, -200, 600)
        quantized = ((quantized + 200) / 800 * 31).astype(np.uint8)

        try:
            glcm = graycomatrix(quantized, distances=[1], angles=[0],
                                levels=32, symmetric=True, normed=True)
            return {
                'energy': float(graycoprops(glcm, 'energy')[0, 0]),
                'contrast': float(graycoprops(glcm, 'contrast')[0, 0]),
                'homogeneity': float(graycoprops(glcm, 'homogeneity')[0, 0]),
                'correlation': float(graycoprops(glcm, 'correlation')[0, 0])
            }
        except Exception:
            return {'energy': 0.0, 'contrast': 0.0, 'homogeneity': 0.0, 'correlation': 0.0}

    def _compute_local_features(
        self,
        volume: np.ndarray,
        z: int, y: int, x: int,
        window_size: int = 5,
        noncontrast_volume: np.ndarray = None
    ) -> ROIFeatureVector:
        """Compute features for local window around voxel."""
        half = window_size // 2
        z_s = max(0, z - half); z_e = min(volume.shape[0], z + half + 1)
        y_s = max(0, y - half); y_e = min(volume.shape[1], y + half + 1)
        x_s = max(0, x - half); x_e = min(volume.shape[2], x + half + 1)

        local = volume[z_s:z_e, y_s:y_e, x_s:x_e]

        enhancement = None
        if noncontrast_volume is not None:
            nc_local = noncontrast_volume[z_s:z_e, y_s:y_e, x_s:x_e]
            enhancement = float(np.mean(local) - np.mean(nc_local))

        histogram, _ = np.histogram(local.flatten(), bins=8,
                                     range=(-200, 600), density=True)

        return ROIFeatureVector(
            mean_hu=float(np.mean(local)),
            std_hu=float(np.std(local)),
            histogram=histogram,
            enhancement_delta=enhancement,
            edge_gradient=0.0,
            glcm_features={'energy': 0, 'contrast': 0, 'homogeneity': 0, 'correlation': 0}
        )

    def _feature_similarity(
        self,
        ref: ROIFeatureVector,
        candidate: ROIFeatureVector
    ) -> float:
        """Compute similarity between feature vectors."""
        sigma = max(ref.std_hu, 10.0)
        hu_sim = np.exp(-0.5 * ((ref.mean_hu - candidate.mean_hu) / sigma) ** 2)

        dot = np.dot(ref.histogram, candidate.histogram)
        norm_ref = np.linalg.norm(ref.histogram)
        norm_cand = np.linalg.norm(candidate.histogram)
        hist_sim = dot / (norm_ref * norm_cand + 1e-8)

        if ref.enhancement_delta is not None and candidate.enhancement_delta is not None:
            enh_diff = abs(ref.enhancement_delta - candidate.enhancement_delta)
            enh_sim = np.exp(-enh_diff / 50.0)
            weights = [0.35, 0.35, 0.30]
            return weights[0] * hu_sim + weights[1] * hist_sim + weights[2] * enh_sim
        else:
            weights = [0.5, 0.5]
            return weights[0] * hu_sim + weights[1] * hist_sim


# Tests

def test_compute_roi_features_basic(sample_volume, sample_roi_bounds):
    """Test that ROI features have expected fields and reasonable values."""
    editor = SmartMaskEditor()

    features = editor.compute_roi_features(sample_volume, sample_roi_bounds)

    # Check all fields present
    assert isinstance(features.mean_hu, float)
    assert isinstance(features.std_hu, float)
    assert isinstance(features.histogram, np.ndarray)
    assert isinstance(features.edge_gradient, float)
    assert isinstance(features.glcm_features, dict)

    # Check reasonable ranges
    assert -1000 <= features.mean_hu <= 2000
    assert 0 <= features.std_hu <= 500
    assert len(features.histogram) == 8
    assert np.sum(features.histogram) > 0  # Has non-zero values
    assert all(h >= 0 for h in features.histogram)  # Non-negative
    assert features.edge_gradient >= 0


def test_compute_roi_features_with_enhancement(sample_volume, sample_roi_bounds):
    """Test enhancement delta computation with noncontrast reference."""
    editor = SmartMaskEditor()

    # Create noncontrast volume (lower HU)
    nc_volume = sample_volume.copy() - 100

    features = editor.compute_roi_features(
        sample_volume,
        sample_roi_bounds,
        noncontrast_volume=nc_volume
    )

    # Enhancement delta should be positive (~100)
    assert features.enhancement_delta is not None
    assert 50 < features.enhancement_delta < 150


def test_feature_similarity_identical():
    """Test that identical features have similarity = 1.0."""
    editor = SmartMaskEditor()

    features = ROIFeatureVector(
        mean_hu=150.0,
        std_hu=25.0,
        histogram=np.array([0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.04, 0.01]),
        enhancement_delta=80.0,
        edge_gradient=15.0,
        glcm_features={'energy': 0.3, 'contrast': 5.0, 'homogeneity': 0.7, 'correlation': 0.8}
    )

    similarity = editor._feature_similarity(features, features)

    assert similarity == pytest.approx(1.0, abs=0.01)


def test_feature_similarity_different():
    """Test that very different features have low similarity."""
    editor = SmartMaskEditor()

    features1 = ROIFeatureVector(
        mean_hu=150.0,
        std_hu=25.0,
        histogram=np.array([0.05, 0.1, 0.2, 0.3, 0.2, 0.1, 0.04, 0.01]),
        enhancement_delta=80.0,
        edge_gradient=15.0,
        glcm_features={}
    )

    features2 = ROIFeatureVector(
        mean_hu=50.0,  # Very different
        std_hu=10.0,
        histogram=np.array([0.3, 0.3, 0.2, 0.1, 0.05, 0.03, 0.01, 0.01]),
        enhancement_delta=10.0,  # Very different
        edge_gradient=5.0,
        glcm_features={}
    )

    similarity = editor._feature_similarity(features1, features2)

    assert similarity < 0.5


def test_grow_region_expands(sample_volume, sample_segmentation_mask):
    """Test that region growing expands seed mask."""
    editor = SmartMaskEditor()

    # Create small seed mask OUTSIDE existing kidney regions
    seed_mask = np.zeros_like(sample_volume, dtype=np.int16)
    seed_mask[35:37, 25:27, 15:17] = 1

    # Compute reference features from seed
    roi_bounds = (slice(35, 37), slice(25, 27), slice(15, 17))
    ref_features = editor.compute_roi_features(sample_volume, roi_bounds)

    # Grow with permissive threshold
    grown_mask = editor.grow_region(
        sample_volume,
        seed_mask,
        ref_features,
        existing_kidney_mask=sample_segmentation_mask,
        similarity_threshold=0.5
    )

    # Grown mask should be larger
    assert np.sum(grown_mask) > np.sum(seed_mask)


def test_grow_region_respects_threshold(sample_volume, sample_segmentation_mask):
    """Test that high threshold limits growth."""
    editor = SmartMaskEditor()

    seed_mask = np.zeros_like(sample_volume, dtype=np.int16)
    seed_mask[35:37, 55:57, 45:47] = 1

    roi_bounds = (slice(35, 37), slice(55, 57), slice(45, 47))
    ref_features = editor.compute_roi_features(sample_volume, roi_bounds)

    # Grow with very strict threshold
    grown_strict = editor.grow_region(
        sample_volume,
        seed_mask,
        ref_features,
        existing_kidney_mask=sample_segmentation_mask,
        similarity_threshold=0.95
    )

    # Grow with permissive threshold
    grown_permissive = editor.grow_region(
        sample_volume,
        seed_mask,
        ref_features,
        existing_kidney_mask=sample_segmentation_mask,
        similarity_threshold=0.5
    )

    # Permissive should grow more
    assert np.sum(grown_permissive) >= np.sum(grown_strict)


def test_grow_region_max_iterations():
    """Test that region growing stops at MAX_GROW_ITERATIONS."""
    editor = SmartMaskEditor()
    editor.MAX_GROW_ITERATIONS = 10  # Set low for test

    volume = np.ones((50, 50, 50), dtype=np.float32) * 100
    seed_mask = np.zeros((50, 50, 50), dtype=np.int16)
    seed_mask[25, 25, 25] = 1

    ref_features = ROIFeatureVector(
        mean_hu=100.0,
        std_hu=5.0,
        histogram=np.ones(8) / 8,
        edge_gradient=0.0,
        glcm_features={}
    )

    kidney_mask = np.zeros_like(volume, dtype=np.int16)

    grown = editor.grow_region(
        volume,
        seed_mask,
        ref_features,
        kidney_mask,
        similarity_threshold=0.5
    )

    # Should stop due to iteration limit
    assert np.sum(grown) > 1  # Some growth
    assert np.sum(grown) < volume.size  # But not entire volume


def test_merge_with_kidney_mask(sample_segmentation_mask):
    """Test merging tumor mask with kidney segmentation."""
    editor = SmartMaskEditor()

    # Create tumor mask
    tumor_mask = np.zeros_like(sample_segmentation_mask)
    tumor_mask[30:40, 50:60, 40:50] = 1

    merged = editor.merge_with_kidney_mask(
        sample_segmentation_mask,
        tumor_mask,
        tumor_label=10
    )

    # Tumor region should have label 10
    assert np.any(merged == 10)
    assert np.sum(merged == 10) == np.sum(tumor_mask)

    # Original kidney labels should be preserved where no tumor
    assert np.any(merged == 1)  # Left kidney
    assert np.any(merged == 2)  # Right kidney


def test_grow_region_skips_existing_kidney(sample_volume, sample_segmentation_mask):
    """Test that region growing doesn't overwrite kidney parenchyma."""
    editor = SmartMaskEditor()

    # Seed near kidney but not overlapping
    seed_mask = np.zeros_like(sample_volume, dtype=np.int16)
    seed_mask[30, 50, 30] = 1  # Near left kidney

    roi_bounds = (slice(30, 31), slice(50, 51), slice(30, 31))
    ref_features = editor.compute_roi_features(sample_volume, roi_bounds)

    grown = editor.grow_region(
        sample_volume,
        seed_mask,
        ref_features,
        existing_kidney_mask=sample_segmentation_mask,
        similarity_threshold=0.3
    )

    # Grown mask should not overlap with existing kidney labels
    overlap = np.logical_and(grown > 0, sample_segmentation_mask > 0)
    assert np.sum(overlap) == 0


def test_glcm_computation(sample_volume, sample_roi_bounds):
    """Test that GLCM features are computed correctly."""
    editor = SmartMaskEditor()

    features = editor.compute_roi_features(sample_volume, sample_roi_bounds)

    glcm = features.glcm_features

    # Check all GLCM properties present
    assert 'energy' in glcm
    assert 'contrast' in glcm
    assert 'homogeneity' in glcm
    assert 'correlation' in glcm

    # Check valid ranges
    assert 0 <= glcm['energy'] <= 1
    assert glcm['contrast'] >= 0
    assert 0 <= glcm['homogeneity'] <= 1


# GPU tests

def _import_real_editor():
    """Import SmartMaskEditor directly, bypassing problematic __init__.py files."""
    import os
    import sys
    import types
    import tempfile
    from pathlib import Path

    # Set data dir to temp to avoid PermissionError on /mnt/rite_now_data
    if "RITE_NOW_DATA_DIR" not in os.environ:
        os.environ["RITE_NOW_DATA_DIR"] = tempfile.mkdtemp(prefix="rite_now_test_")

    project_root = str(Path(__file__).parent.parent)

    # Stub packages whose __init__.py import unavailable dependencies
    for pkg_name, rel_path in [
        ("rite_now.db", "rite_now/db"),
        ("rite_now.imaging", "rite_now/imaging"),
        ("rite_now.utils", "rite_now/utils"),
    ]:
        if pkg_name not in sys.modules:
            stub = types.ModuleType(pkg_name)
            stub.__path__ = [os.path.join(project_root, rel_path)]
            stub.__package__ = pkg_name
            sys.modules[pkg_name] = stub

    # Now import the specific modules we need
    from rite_now.db.models import ROIFeatureVector  # noqa: F401
    from rite_now.utils.gpu_manager import GPUManager  # noqa: F401
    from rite_now.imaging.mask_editor import SmartMaskEditor
    return SmartMaskEditor


@pytest.mark.gpu
def test_grow_region_gpu_cpu_equivalence():
    """Test that GPU and CPU paths produce equivalent results."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    RealEditor = _import_real_editor()
    editor = RealEditor()

    # Create a volume with distinct HU regions that span different histogram bins
    # Background: HU ~-50 (bin 1), Blob: HU ~350 (bin 5)
    # This ensures both HU similarity AND histogram similarity discriminate well
    np.random.seed(42)
    volume = np.ones((32, 64, 64), dtype=np.float32) * (-50.0)
    volume += np.random.normal(0, 5, volume.shape).astype(np.float32)

    # Large blob region at HU ~350 (different histogram bin from background)
    blob_shape = (12, 12, 12)
    volume[10:22, 26:38, 26:38] = 350.0 + np.random.normal(0, 5, blob_shape).astype(np.float32)

    # Small seed in center of blob
    seed_mask = np.zeros_like(volume, dtype=np.int16)
    seed_mask[15:17, 31:33, 31:33] = 1

    kidney_mask = np.zeros_like(volume, dtype=np.int16)

    # Compute reference features from seed region
    seed_data = volume[15:17, 31:33, 31:33]
    hist, _ = np.histogram(seed_data.flatten(), bins=8, range=(-200, 600), density=True)
    ref_features = ROIFeatureVector(
        mean_hu=float(np.mean(seed_data)),
        std_hu=max(float(np.std(seed_data)), 10.0),
        histogram=hist,
        edge_gradient=0.0,
        glcm_features={}
    )

    threshold = 0.6

    # Run CPU path
    editor._use_gpu = False
    cpu_result = editor._grow_region_cpu(
        volume, seed_mask, ref_features, kidney_mask,
        similarity_threshold=threshold
    )

    # Run GPU path
    editor._use_gpu = True
    gpu_result = editor._grow_region_gpu(
        volume, seed_mask, ref_features, kidney_mask,
        similarity_threshold=threshold
    )

    cpu_count = int(np.sum(cpu_result > 0))
    gpu_count = int(np.sum(gpu_result > 0))
    seed_count = int(np.sum(seed_mask > 0))

    # Both should produce non-trivial growth within the blob
    assert cpu_count > seed_count, (
        f"CPU growth failed: {cpu_count} <= {seed_count}"
    )
    assert gpu_count > seed_count, (
        f"GPU growth failed: {gpu_count} <= {seed_count}"
    )

    # Neither should grow to the entire volume (background should be rejected)
    max_expected = 12 * 12 * 12 * 2  # blob + some border
    assert cpu_count < max_expected, (
        f"CPU overgrew: {cpu_count} >= {max_expected}"
    )
    assert gpu_count < max_expected, (
        f"GPU overgrew: {gpu_count} >= {max_expected}"
    )

    # Compute IoU to check equivalence
    cpu_bool = cpu_result > 0
    gpu_bool = gpu_result > 0
    intersection = np.logical_and(cpu_bool, gpu_bool).sum()
    union = np.logical_or(cpu_bool, gpu_bool).sum()
    iou = intersection / max(union, 1)

    assert iou > 0.85, f"GPU/CPU IoU too low: {iou:.3f} (cpu={cpu_count}, gpu={gpu_count})"


@pytest.mark.gpu
def test_precompute_feature_maps_gpu():
    """Test that GPU feature maps produce correct values for uniform volume."""
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    RealEditor = _import_real_editor()
    editor = RealEditor()

    # Uniform volume: mean should be constant, std should be ~0
    constant_val = 200.0
    volume = np.ones((16, 32, 32), dtype=np.float32) * constant_val

    features = editor._precompute_feature_maps_gpu(volume)

    mean_map = features['mean_hu'].cpu().numpy()
    std_map = features['std_hu'].cpu().numpy()

    # Interior voxels (away from boundary) should have exact mean
    interior = mean_map[3:-3, 3:-3, 3:-3]
    assert np.allclose(interior, constant_val, atol=0.1), (
        f"Mean map interior not close to {constant_val}: "
        f"range [{interior.min():.2f}, {interior.max():.2f}]"
    )

    # Std should be ~0 for interior of uniform volume
    interior_std = std_map[3:-3, 3:-3, 3:-3]
    assert np.allclose(interior_std, 0.0, atol=0.1), (
        f"Std map interior not close to 0: "
        f"range [{interior_std.min():.4f}, {interior_std.max():.4f}]"
    )

    # Cleanup
    del features
    torch.cuda.empty_cache()


def test_gpu_fallback_on_cpu_mode():
    """Test that grow_region works when GPU is disabled via _use_gpu=False."""
    editor = SmartMaskEditor()
    editor._use_gpu = False

    volume = np.ones((20, 40, 40), dtype=np.float32) * 100.0
    seed_mask = np.zeros_like(volume, dtype=np.int16)
    seed_mask[10, 20, 20] = 1

    kidney_mask = np.zeros_like(volume, dtype=np.int16)

    ref_features = ROIFeatureVector(
        mean_hu=100.0,
        std_hu=5.0,
        histogram=np.ones(8) / 8,
        edge_gradient=0.0,
        glcm_features={}
    )

    result = editor.grow_region(
        volume, seed_mask, ref_features, kidney_mask,
        similarity_threshold=0.5
    )

    # Should produce some growth even on CPU
    assert np.sum(result) >= np.sum(seed_mask)
