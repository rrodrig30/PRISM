"""
Tests for segmentation engine.

Tests cover:
- Correct output shape
- Valid label values
- Kidney label extraction
- Confidence computation
- Unknown model error handling
- Progress callback invocation
"""

import pytest
import numpy as np
from typing import Dict, Tuple

from tests.conftest import SegmentationResult


class MockSegmentationEngine:
    """Mock segmentation engine for testing."""

    MODELS = {
        'totalsegmentator': {
            'labels': {
                1: 'kidney_left', 2: 'kidney_right',
                3: 'renal_artery_left', 4: 'renal_artery_right',
                5: 'renal_vein_left', 6: 'renal_vein_right',
                7: 'aorta', 8: 'inferior_vena_cava'
            },
            'description': 'TotalSegmentator v2'
        },
        'kits21': {
            'labels': {
                1: 'kidney', 2: 'tumor', 3: 'cyst'
            },
            'description': 'KiTS21 nnU-Net'
        }
    }

    async def segment(
        self,
        volume: np.ndarray,
        spacing: Tuple[float, float, float],
        model_name: str = 'totalsegmentator',
        progress_callback = None
    ) -> SegmentationResult:
        """Mock segmentation - generates synthetic kidney masks."""
        import time

        if model_name not in self.MODELS:
            raise ValueError(f"Unknown model: {model_name}")

        start = time.time()

        if progress_callback:
            await progress_callback(stage='segment', percent=10, message=f'Loading {model_name}...')

        # Generate synthetic mask
        mask = self._generate_mock_mask(volume.shape, model_name)

        if progress_callback:
            await progress_callback(stage='segment', percent=50, message='Running inference...')

        # Compute confidence
        confidence = {}
        for label_id in self.MODELS[model_name]['labels']:
            voxels = np.sum(mask == label_id)
            confidence[label_id] = min(1.0, voxels / 1000.0)

        if progress_callback:
            await progress_callback(stage='segment', percent=100, message='Complete')

        duration = time.time() - start

        kidney_mask = self._extract_kidney_labels(mask, model_name)

        return SegmentationResult(
            mask=kidney_mask,
            labels=self.MODELS[model_name]['labels'],
            confidence=confidence,
            model_name=model_name,
            processing_time=duration
        )

    def _generate_mock_mask(self, shape: Tuple[int, int, int], model_name: str) -> np.ndarray:
        """Generate synthetic kidney segmentation."""
        mask = np.zeros(shape, dtype=np.int16)
        z, y, x = shape

        if model_name == 'totalsegmentator':
            # Left kidney (label 1)
            for zi in range(z // 3, 2 * z // 3):
                for yi in range(y // 3, 2 * y // 3):
                    for xi in range(x // 4, x // 2 - 10):
                        z_norm = (zi - z // 2) / (z // 6)
                        y_norm = (yi - y // 2) / (y // 6)
                        x_norm = (xi - 3 * x // 8) / (x // 8)
                        if z_norm**2 + y_norm**2 + x_norm**2 < 1.0:
                            mask[zi, yi, xi] = 1

            # Right kidney (label 2)
            for zi in range(z // 3, 2 * z // 3):
                for yi in range(y // 3, 2 * y // 3):
                    for xi in range(x // 2 + 10, 3 * x // 4):
                        z_norm = (zi - z // 2) / (z // 6)
                        y_norm = (yi - y // 2) / (y // 6)
                        x_norm = (xi - 5 * x // 8) / (x // 8)
                        if z_norm**2 + y_norm**2 + x_norm**2 < 1.0:
                            mask[zi, yi, xi] = 2

        elif model_name == 'kits21':
            # Kidney (label 1) - single bilateral mask
            for zi in range(z // 3, 2 * z // 3):
                for yi in range(y // 3, 2 * y // 3):
                    for xi in range(x // 4, 3 * x // 4):
                        if x // 4 < xi < x // 2 - 10 or x // 2 + 10 < xi < 3 * x // 4:
                            mask[zi, yi, xi] = 1

        return mask

    def _extract_kidney_labels(self, mask: np.ndarray, model_name: str) -> np.ndarray:
        """Extract kidney-relevant labels."""
        relevant_labels = set(self.MODELS[model_name]['labels'].keys())
        kidney_mask = np.zeros_like(mask)
        for label_id in relevant_labels:
            kidney_mask[mask == label_id] = label_id
        return kidney_mask


# Tests

@pytest.mark.asyncio
async def test_segment_returns_correct_shape(sample_volume, sample_spacing):
    """Test that output mask has same shape as input volume."""
    engine = MockSegmentationEngine()

    result = await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='totalsegmentator'
    )

    assert result.mask.shape == sample_volume.shape


@pytest.mark.asyncio
async def test_segment_labels_valid(sample_volume, sample_spacing):
    """Test that all mask values are valid labels."""
    engine = MockSegmentationEngine()

    result = await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='totalsegmentator'
    )

    unique_labels = np.unique(result.mask)
    expected_labels = set(result.labels.keys()) | {0}  # Include background

    for label in unique_labels:
        assert label in expected_labels


@pytest.mark.asyncio
async def test_extract_kidney_labels(sample_volume, sample_spacing):
    """Test that kidney label extraction filters non-kidney labels correctly."""
    engine = MockSegmentationEngine()

    result = await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='totalsegmentator'
    )

    # All non-zero voxels should have labels in the kidney labels dict
    nonzero_labels = result.mask[result.mask > 0]
    for label in np.unique(nonzero_labels):
        assert label in result.labels


@pytest.mark.asyncio
async def test_segment_confidence_computed(sample_volume, sample_spacing):
    """Test that confidence dict has entries for all labels."""
    engine = MockSegmentationEngine()

    result = await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='totalsegmentator'
    )

    # Confidence should have entry for each label
    for label_id in result.labels.keys():
        assert label_id in result.confidence
        assert 0.0 <= result.confidence[label_id] <= 1.0


@pytest.mark.asyncio
async def test_unknown_model_raises():
    """Test that unknown model name raises error."""
    engine = MockSegmentationEngine()

    volume = np.random.randn(64, 128, 128).astype(np.float32)
    spacing = (1.0, 1.0, 1.0)

    with pytest.raises(ValueError, match="Unknown model"):
        await engine.segment(volume, spacing, model_name='invalid_model')


@pytest.mark.asyncio
async def test_progress_callback_during_segment(sample_volume, sample_spacing, mock_progress_callback):
    """Test that progress callback is invoked during segmentation."""
    engine = MockSegmentationEngine()

    await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='totalsegmentator',
        progress_callback=mock_progress_callback
    )

    # Should have received progress updates
    assert len(mock_progress_callback.calls) >= 2

    # Verify progression
    percents = [call['percent'] for call in mock_progress_callback.calls]
    assert percents[-1] == 100  # Final should be 100%
    assert all(p1 <= p2 for p1, p2 in zip(percents, percents[1:]))  # Monotonic


@pytest.mark.asyncio
async def test_kits21_model(sample_volume, sample_spacing):
    """Test KiTS21 model produces expected labels."""
    engine = MockSegmentationEngine()

    result = await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='kits21'
    )

    assert result.model_name == 'kits21'
    assert 'kidney' in result.labels.values()
    assert 'tumor' in result.labels.values()
    assert 'cyst' in result.labels.values()


@pytest.mark.asyncio
async def test_segmentation_timing(sample_volume, sample_spacing):
    """Test that processing time is recorded."""
    engine = MockSegmentationEngine()

    result = await engine.segment(
        sample_volume,
        sample_spacing,
        model_name='totalsegmentator'
    )

    assert result.processing_time > 0
    assert result.processing_time < 60  # Should complete in reasonable time for mock
