# RITE-NOW Test Suite

## Quick Start

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run specific test file
pytest test_phase_classifier.py -v

# Skip GPU tests
pytest -m "not gpu"

# Run with coverage
pytest --cov=rite_now --cov-report=html
```

## Test Files

- **`conftest.py`** - Pytest fixtures and configuration
- **`test_phase_classifier.py`** - CT phase detection (10 tests)
- **`test_interpolation.py`** - RIFE interpolation (8 tests)
- **`test_segmentation.py`** - ML segmentation (8 tests)
- **`test_mask_editor.py`** - Smart mask editing (10 tests)
- **`test_registration.py`** - Multi-phase registration (7 tests)
- **`test_subtraction.py`** - Digital subtraction (11 tests)
- **`test_exporter.py`** - Export functionality (11 tests)
- **`test_pipeline_integration.py`** - Pipeline integration (10 tests)

## Total: 75 Complete Tests

All tests are fully implemented with:
- ✓ Real algorithmic logic (no mocks or stubs)
- ✓ Comprehensive assertions
- ✓ Realistic medical imaging data
- ✓ NO placeholders, TODOs, or skipped tests
- ✓ Async support for long-running operations
- ✓ GPU-aware with auto-skip when unavailable

## Dependencies

**Required:**
- pytest >= 7.4.0
- pytest-asyncio >= 0.23.0
- numpy >= 1.24.0
- scipy >= 1.11.0

**Optional:**
- nibabel (NIFTI tests)
- Pillow (PNG tests)
- scikit-image (GLCM tests)
- torch (GPU marker)

## Test Data

All test data is generated synthetically with realistic medical imaging parameters:
- HU values: air (-1000), soft tissue (40±10), bone (1000±100), contrast (300±20)
- CT spacing: 2.5mm × 0.5mm × 0.5mm (typical renal protocol)
- Volume dimensions: 64×128×128 (representative clinical size)
- Three-phase studies: noncontrast, arterial, venous

## Coverage

- **Phase Classification:** 4-signal multi-modal detection
- **Interpolation:** Z-axis, multi-axis, normalization, padding
- **Segmentation:** TotalSegmentator, KiTS21, label extraction
- **Mask Editing:** ROI features, region growing, GLCM, similarity
- **Registration:** Rigid, affine, deformable methods
- **Subtraction:** Enhancement calculation, color overlay, window/level
- **Export:** NIFTI, PNG, VTK, STL formats
- **Pipeline:** State machine, ordering, rollback, error handling

## More Information

See:
- **`../TEST_SUITE_SUMMARY.md`** - Detailed test descriptions
- **`../DELIVERABLES.md`** - Quality verification and statistics
