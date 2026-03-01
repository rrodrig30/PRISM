"""
Integration tests for the RITE-NOW pipeline.

Tests cover:
- Pipeline stage ordering enforcement
- Pipeline order violation detection
- Rollback clearing downstream data
- Progress tracking and history
- Full synthetic pipeline execution
"""

import pytest
import numpy as np
from typing import Dict, Any, Callable, Optional
from dataclasses import dataclass, field
from datetime import datetime

from tests.conftest import (
    Phase, PipelineStage, PatientStudy, DICOMSeriesInfo,
    SegmentationResult
)


@dataclass
class StageResult:
    """Output of a single pipeline stage execution."""
    stage: PipelineStage
    success: bool
    duration_seconds: float
    output_keys: list
    error: str = None
    metrics: Dict[str, Any] = field(default_factory=dict)


class PipelineOrderError(Exception):
    """Raised when attempting to execute a stage out of order."""
    pass


class PipelineController:
    """Mock pipeline controller for testing."""

    STAGE_ORDER = list(PipelineStage)

    def __init__(self, study: PatientStudy, progress_callback: Callable = None):
        self.study = study
        self.progress_callback = progress_callback
        self.current_stage = study.current_stage
        self.history = []

    def can_execute(self, target_stage: PipelineStage) -> bool:
        """Check if target stage can be executed."""
        if target_stage.value == 0:  # EMPTY
            return True
        required_prior = self.STAGE_ORDER[target_stage.value - 1]
        return self.current_stage.value >= required_prior.value

    async def execute_stage(
        self,
        stage: PipelineStage,
        executor: Callable,
        **params
    ) -> StageResult:
        """Execute a pipeline stage."""
        import time

        if not self.can_execute(stage):
            raise PipelineOrderError(
                f"Cannot execute {stage.name}: "
                f"requires {self.STAGE_ORDER[stage.value - 1].name} to be complete"
            )

        start = time.time()
        try:
            result_data = await executor(self.study, self.progress_callback, **params)
            duration = time.time() - start

            result = StageResult(
                stage=stage,
                success=True,
                duration_seconds=duration,
                output_keys=list(result_data.keys()) if isinstance(result_data, dict) else [],
                metrics=result_data.get('metrics', {}) if isinstance(result_data, dict) else {}
            )
            self.current_stage = stage
            self.study.current_stage = stage

        except Exception as e:
            duration = time.time() - start
            result = StageResult(
                stage=stage,
                success=False,
                duration_seconds=duration,
                output_keys=[],
                error=str(e)
            )

        self.history.append(result)
        return result

    def rollback_to(self, stage: PipelineStage) -> None:
        """Roll back pipeline to a previous stage."""
        if stage.value >= self.current_stage.value:
            return

        # Clear downstream outputs
        stage_clearers = {
            PipelineStage.LOADED: ['interpolated_phases', 'interpolated_spacing',
                                    'segmentation', 'edited_mask',
                                    'registered_phases', 'subtraction_maps'],
            PipelineStage.INTERPOLATED: ['segmentation', 'edited_mask',
                                          'registered_phases', 'subtraction_maps'],
            PipelineStage.SEGMENTED: ['edited_mask', 'registered_phases',
                                       'subtraction_maps'],
            PipelineStage.MASK_EDITED: ['registered_phases', 'subtraction_maps'],
            PipelineStage.REGISTERED: [],
        }

        fields_to_clear = stage_clearers.get(stage, [])
        for field_name in fields_to_clear:
            if hasattr(self.study, field_name):
                attr_value = getattr(self.study, field_name, None)
                if isinstance(attr_value, dict):
                    setattr(self.study, field_name, {})
                else:
                    setattr(self.study, field_name, None)

        self.current_stage = stage
        self.study.current_stage = stage


# Mock stage executors

async def mock_load_executor(study: PatientStudy, callback: Callable, **params) -> Dict:
    """Mock DICOM load executor."""
    if callback:
        await callback(stage='load', percent=50, message='Loading...')
        await callback(stage='load', percent=100, message='Complete')

    # Populate phases
    return {'phases_loaded': 3, 'metrics': {'file_count': 192}}


async def mock_interpolate_executor(study: PatientStudy, callback: Callable, **params) -> Dict:
    """Mock interpolation executor."""
    if callback:
        await callback(stage='interpolate', percent=50, message='Interpolating...')
        await callback(stage='interpolate', percent=100, message='Complete')

    # Create interpolated volumes
    for phase in study.phases.keys():
        study.interpolated_phases[phase] = np.random.randn(128, 128, 128).astype(np.float32)

    study.interpolated_spacing = (1.0, 1.0, 1.0)

    return {'interpolated_phases': len(study.interpolated_phases)}


async def mock_segment_executor(study: PatientStudy, callback: Callable, **params) -> Dict:
    """Mock segmentation executor."""
    if callback:
        await callback(stage='segment', percent=50, message='Segmenting...')
        await callback(stage='segment', percent=100, message='Complete')

    # Create segmentation
    mask = np.random.randint(0, 3, (128, 128, 128), dtype=np.int16)
    study.segmentation = SegmentationResult(
        mask=mask,
        labels={1: 'kidney_left', 2: 'kidney_right'},
        confidence={1: 0.91, 2: 0.88},
        model_name='totalsegmentator',
        processing_time=15.2
    )

    return {'segmentation_complete': True}


# Tests

def test_pipeline_stage_ordering():
    """Test that stages must execute in order."""
    study = PatientStudy(
        patient_id='PT001',
        patient_name='Test',
        study_uid='1.2.3',
        study_date=datetime.now(),
        study_description='Test',
        current_stage=PipelineStage.EMPTY
    )

    controller = PipelineController(study)

    # Can execute LOADED from EMPTY
    assert controller.can_execute(PipelineStage.LOADED)

    # Cannot execute INTERPOLATED from EMPTY
    assert not controller.can_execute(PipelineStage.INTERPOLATED)

    # Cannot execute SEGMENTED from EMPTY
    assert not controller.can_execute(PipelineStage.SEGMENTED)


@pytest.mark.asyncio
async def test_pipeline_order_violation():
    """Test that skipping stages raises PipelineOrderError."""
    study = PatientStudy(
        patient_id='PT001',
        patient_name='Test',
        study_uid='1.2.3',
        study_date=datetime.now(),
        study_description='Test',
        current_stage=PipelineStage.EMPTY
    )

    controller = PipelineController(study)

    # Try to execute INTERPOLATED before LOADED
    with pytest.raises(PipelineOrderError, match="requires LOADED"):
        await controller.execute_stage(
            PipelineStage.INTERPOLATED,
            mock_interpolate_executor
        )


@pytest.mark.asyncio
async def test_pipeline_rollback(patient_study_segmented):
    """Test that rollback clears downstream data."""
    controller = PipelineController(patient_study_segmented)

    # Study is at SEGMENTED stage
    assert patient_study_segmented.current_stage == PipelineStage.SEGMENTED
    assert patient_study_segmented.segmentation is not None

    # Rollback to INTERPOLATED
    controller.rollback_to(PipelineStage.INTERPOLATED)

    # Segmentation should be cleared
    assert patient_study_segmented.segmentation is None
    assert patient_study_segmented.current_stage == PipelineStage.INTERPOLATED

    # Interpolated data should still be present
    assert len(patient_study_segmented.interpolated_phases) > 0


@pytest.mark.asyncio
async def test_pipeline_progress_tracking(patient_study_loaded, mock_progress_callback):
    """Test that pipeline tracks execution history and progress."""
    controller = PipelineController(patient_study_loaded, mock_progress_callback)

    # Execute interpolation stage
    result = await controller.execute_stage(
        PipelineStage.INTERPOLATED,
        mock_interpolate_executor
    )

    # Check result
    assert result.success
    assert result.stage == PipelineStage.INTERPOLATED
    assert result.duration_seconds >= 0

    # Check history
    assert len(controller.history) == 1
    assert controller.history[0].stage == PipelineStage.INTERPOLATED

    # Check progress callbacks
    assert len(mock_progress_callback.calls) >= 2
    assert mock_progress_callback.calls[-1]['percent'] == 100


@pytest.mark.asyncio
@pytest.mark.gpu
async def test_full_pipeline_synthetic(sample_series_info_list, mock_progress_callback):
    """Test full pipeline execution with synthetic data."""
    # Create study
    study = PatientStudy(
        patient_id='PT002',
        patient_name='Pipeline Test',
        study_uid='1.2.3.4',
        study_date=datetime.now(),
        study_description='Synthetic Test',
        current_stage=PipelineStage.EMPTY
    )

    # Assign phases (mock loaded state)
    study.phases = {
        Phase.NONCONTRAST: sample_series_info_list[0],
        Phase.ARTERIAL: sample_series_info_list[1],
        Phase.VENOUS: sample_series_info_list[2]
    }
    study.current_stage = PipelineStage.LOADED

    controller = PipelineController(study, mock_progress_callback)

    # Execute INTERPOLATE
    result1 = await controller.execute_stage(
        PipelineStage.INTERPOLATED,
        mock_interpolate_executor
    )
    assert result1.success
    assert study.current_stage == PipelineStage.INTERPOLATED
    assert study.interpolated_spacing == (1.0, 1.0, 1.0)

    # Execute SEGMENT
    result2 = await controller.execute_stage(
        PipelineStage.SEGMENTED,
        mock_segment_executor
    )
    assert result2.success
    assert study.current_stage == PipelineStage.SEGMENTED
    assert study.segmentation is not None

    # Check history
    assert len(controller.history) == 2
    assert controller.history[0].stage == PipelineStage.INTERPOLATED
    assert controller.history[1].stage == PipelineStage.SEGMENTED

    # Verify all stages completed successfully
    assert all(h.success for h in controller.history)


@pytest.mark.asyncio
async def test_stage_execution_error_handling():
    """Test that stage execution errors are captured."""
    study = PatientStudy(
        patient_id='PT003',
        patient_name='Error Test',
        study_uid='1.2.3.5',
        study_date=datetime.now(),
        study_description='Error Test',
        current_stage=PipelineStage.LOADED
    )

    async def failing_executor(study, callback, **params):
        raise ValueError("Simulated error")

    controller = PipelineController(study)

    # Execute stage that will fail
    result = await controller.execute_stage(
        PipelineStage.INTERPOLATED,
        failing_executor
    )

    # Check error captured
    assert not result.success
    assert result.error == "Simulated error"
    assert result.stage == PipelineStage.INTERPOLATED

    # Stage should not have advanced
    assert study.current_stage == PipelineStage.LOADED


@pytest.mark.asyncio
async def test_rollback_preserves_earlier_stages(patient_study_segmented):
    """Test that rollback preserves data from earlier stages."""
    controller = PipelineController(patient_study_segmented)

    # Record interpolated data
    original_interp_keys = set(patient_study_segmented.interpolated_phases.keys())

    # Rollback to INTERPOLATED from SEGMENTED
    controller.rollback_to(PipelineStage.INTERPOLATED)

    # Interpolated data should be preserved
    assert set(patient_study_segmented.interpolated_phases.keys()) == original_interp_keys

    # Loaded data should be preserved
    assert len(patient_study_segmented.phases) > 0


@pytest.mark.asyncio
async def test_sequential_stage_execution(patient_study_loaded):
    """Test executing multiple stages sequentially."""
    controller = PipelineController(patient_study_loaded)

    # Execute stages in sequence
    stages = [
        (PipelineStage.INTERPOLATED, mock_interpolate_executor),
        (PipelineStage.SEGMENTED, mock_segment_executor)
    ]

    for stage, executor in stages:
        result = await controller.execute_stage(stage, executor)
        assert result.success
        assert patient_study_loaded.current_stage == stage


def test_rollback_noop_for_current_stage(patient_study_interpolated):
    """Test that rolling back to current stage is a no-op."""
    controller = PipelineController(patient_study_interpolated)

    current = patient_study_interpolated.current_stage
    interp_count = len(patient_study_interpolated.interpolated_phases)

    # Rollback to current stage
    controller.rollback_to(current)

    # Nothing should change
    assert patient_study_interpolated.current_stage == current
    assert len(patient_study_interpolated.interpolated_phases) == interp_count


@pytest.mark.asyncio
async def test_stage_metrics_recorded(patient_study_loaded):
    """Test that stage metrics are recorded in results."""
    controller = PipelineController(patient_study_loaded)

    result = await controller.execute_stage(
        PipelineStage.INTERPOLATED,
        mock_interpolate_executor
    )

    assert 'interpolated_phases' in result.output_keys
    assert result.duration_seconds > 0
