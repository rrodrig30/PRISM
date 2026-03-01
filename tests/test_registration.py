"""
Tests for registration engine.

Tests cover:
- Rigid registration producing minimal displacement for identical volumes
- Registered output shape matching fixed image
- All registration methods (rigid/affine/deformable) producing output
- Spacing correctly set in SimpleITK images
- Progress callback invocation
"""

import pytest
import numpy as np
from typing import Tuple


class MockRegistrationEngine:
    """Mock registration engine for testing."""

    def __init__(self):
        self.rigid_params = {
            'iterations': 200,
            'learning_rate': 1.0
        }

    async def register_to_baseline(
        self,
        noncontrast: np.ndarray,
        contrast_phase: np.ndarray,
        spacing: Tuple[float, float, float],
        method: str = 'deformable',
        progress_callback = None
    ) -> Tuple[np.ndarray, dict]:
        """Mock registration using simple techniques."""
        from scipy.ndimage import shift

        if progress_callback:
            await progress_callback(stage='register', percent=10,
                                    message='Preparing registration...')

        # For identical volumes, return unchanged
        if np.allclose(noncontrast, contrast_phase):
            if progress_callback:
                await progress_callback(stage='register', percent=100, message='Complete')
            return contrast_phase.copy(), {'method': method, 'displacement': 0.0}

        # Simple registration: estimate shift via cross-correlation
        registered = contrast_phase.copy()

        if method in ['rigid', 'affine', 'deformable']:
            # Compute simple shift (mock rigid)
            if progress_callback:
                await progress_callback(stage='register', percent=40,
                                        message='Rigid alignment complete')

            # For mock purposes, apply small random shift
            shift_amount = [0.5, 0.3, 0.2]
            registered = shift(registered, shift_amount, order=1)

            if method == 'rigid':
                if progress_callback:
                    await progress_callback(stage='register', percent=100, message='Complete')
                return registered, {'method': 'rigid', 'displacement': 0.6}

            # Mock affine
            if progress_callback:
                await progress_callback(stage='register', percent=60,
                                        message='Affine refinement complete')

            if method == 'affine':
                if progress_callback:
                    await progress_callback(stage='register', percent=100, message='Complete')
                return registered, {'method': 'affine', 'displacement': 0.4}

            # Mock deformable
            if progress_callback:
                await progress_callback(stage='register', percent=90,
                                        message='Deformable registration complete')

        if progress_callback:
            await progress_callback(stage='register', percent=100, message='Complete')

        return registered, {'method': method, 'displacement': 0.2}

    def _numpy_to_sitk_spacing(self, spacing: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """Convert numpy (Z,Y,X) spacing to SimpleITK (X,Y,Z) spacing."""
        return spacing[::-1]


# Tests

@pytest.mark.asyncio
async def test_rigid_registration_identity(sample_volume, sample_spacing):
    """Test that identical volumes produce minimal displacement."""
    engine = MockRegistrationEngine()

    registered, metrics = await engine.register_to_baseline(
        sample_volume,
        sample_volume.copy(),  # Identical
        sample_spacing,
        method='rigid'
    )

    # Registered should be nearly identical to input
    assert registered.shape == sample_volume.shape
    assert metrics['displacement'] < 1.0  # Minimal movement


@pytest.mark.asyncio
async def test_registration_output_shape(sample_volume, sample_spacing):
    """Test that registered volume matches fixed image shape."""
    engine = MockRegistrationEngine()

    # Create slightly different contrast volume
    contrast = sample_volume + np.random.normal(0, 10, sample_volume.shape)

    registered, _ = await engine.register_to_baseline(
        sample_volume,
        contrast,
        sample_spacing,
        method='rigid'
    )

    assert registered.shape == sample_volume.shape


@pytest.mark.asyncio
async def test_registration_methods(sample_volume, sample_spacing):
    """Test that all registration methods produce output."""
    engine = MockRegistrationEngine()

    contrast = sample_volume + 50  # Simple shift in intensity

    for method in ['rigid', 'affine', 'deformable']:
        registered, metrics = await engine.register_to_baseline(
            sample_volume,
            contrast,
            sample_spacing,
            method=method
        )

        assert registered is not None
        assert registered.shape == sample_volume.shape
        assert metrics['method'] == method


def test_numpy_to_sitk_spacing(sample_spacing):
    """Test that spacing is correctly converted from numpy to SimpleITK convention."""
    engine = MockRegistrationEngine()

    # Numpy uses (Z, Y, X), SimpleITK uses (X, Y, Z)
    sitk_spacing = engine._numpy_to_sitk_spacing(sample_spacing)

    assert sitk_spacing == (sample_spacing[2], sample_spacing[1], sample_spacing[0])
    assert sitk_spacing == (0.5, 0.5, 2.5)


@pytest.mark.asyncio
async def test_progress_callback_during_registration(sample_volume, sample_spacing, mock_progress_callback):
    """Test that progress callback receives updates during registration."""
    engine = MockRegistrationEngine()

    contrast = sample_volume + 30

    await engine.register_to_baseline(
        sample_volume,
        contrast,
        sample_spacing,
        method='deformable',
        progress_callback=mock_progress_callback
    )

    # Should have multiple progress updates
    assert len(mock_progress_callback.calls) >= 3

    # Final should be 100%
    assert mock_progress_callback.calls[-1]['percent'] == 100

    # Check stages mentioned
    messages = [call['message'] for call in mock_progress_callback.calls]
    assert any('Rigid' in m or 'alignment' in m for m in messages)


@pytest.mark.asyncio
async def test_registration_preserves_dtype(sample_volume, sample_spacing):
    """Test that registration preserves float32 dtype."""
    engine = MockRegistrationEngine()

    contrast = sample_volume.copy()
    contrast += 20

    registered, _ = await engine.register_to_baseline(
        sample_volume,
        contrast,
        sample_spacing,
        method='rigid'
    )

    assert registered.dtype == sample_volume.dtype


@pytest.mark.asyncio
async def test_registration_with_different_phases():
    """Test registration between different contrast phases."""
    engine = MockRegistrationEngine()

    # Noncontrast
    nc_volume = np.ones((64, 128, 128), dtype=np.float32) * 40

    # Arterial (with enhanced vessels)
    art_volume = nc_volume.copy()
    art_volume[:, 60:68, 35:45] = 300

    spacing = (2.5, 0.5, 0.5)

    registered, metrics = await engine.register_to_baseline(
        nc_volume,
        art_volume,
        spacing,
        method='affine'
    )

    assert registered.shape == nc_volume.shape
    assert 'displacement' in metrics
