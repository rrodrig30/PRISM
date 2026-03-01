"""
Pipeline state machine for RITE-NOW six-stage processing workflow.

Manages the sequential execution of: Load → Interpolate → Segment → Edit → Register → Reconstruct.
Enforces stage ordering, tracks progress, handles errors, and provides rollback capabilities.
"""

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from rite_now.core.exceptions import PipelineOrderError
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class PipelineStage(Enum):
    """
    The six processing stages in order.

    Each stage has a numeric value representing its position in the pipeline.
    Stages must be completed sequentially; attempting to skip stages raises PipelineOrderError.
    """

    EMPTY = 0           # No data loaded
    LOADED = 1          # DICOM study loaded and phases classified
    INTERPOLATED = 2    # Volumes reconstructed to isotropic spacing
    SEGMENTED = 3       # Kidney segmentation complete
    MASK_EDITED = 4     # Tumor mask extended and finalized
    REGISTERED = 5      # Phases registered and subtraction computed
    RECONSTRUCTED = 6   # 3D visualization and export ready

    def __lt__(self, other: "PipelineStage") -> bool:
        """Enable comparison for stage ordering."""
        if not isinstance(other, PipelineStage):
            return NotImplemented
        return self.value < other.value

    def __le__(self, other: "PipelineStage") -> bool:
        """Enable comparison for stage ordering."""
        if not isinstance(other, PipelineStage):
            return NotImplemented
        return self.value <= other.value

    def __gt__(self, other: "PipelineStage") -> bool:
        """Enable comparison for stage ordering."""
        if not isinstance(other, PipelineStage):
            return NotImplemented
        return self.value > other.value

    def __ge__(self, other: "PipelineStage") -> bool:
        """Enable comparison for stage ordering."""
        if not isinstance(other, PipelineStage):
            return NotImplemented
        return self.value >= other.value


@dataclass
class StageResult:
    """
    Output of a single pipeline stage execution.

    Captures success/failure, timing metrics, output data keys, and error information.
    """

    stage: PipelineStage
    success: bool
    duration_seconds: float
    output_keys: List[str]  # Which data fields were populated (e.g., ['interpolated_phases', 'interpolated_spacing'])
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)  # Stage-specific metrics (e.g., GPU memory, iteration count)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        """Convert result to dictionary for serialization."""
        return {
            "stage": self.stage.name,
            "stage_value": self.stage.value,
            "success": self.success,
            "duration_seconds": self.duration_seconds,
            "output_keys": self.output_keys,
            "error": self.error,
            "metrics": self.metrics,
            "timestamp": self.timestamp,
        }


class PipelineController:
    """
    Manages the sequential six-stage processing pipeline.

    Enforces ordering: each stage requires the previous stage to be complete.
    Tracks state, logs operations, and provides rollback to any prior stage.
    Streams progress updates via callback for WebSocket forwarding.

    Example:
        controller = PipelineController(study, progress_callback=ws_send)
        result = await controller.execute_stage(
            PipelineStage.INTERPOLATED,
            interpolation_executor,
            target_spacing=1.0
        )
    """

    STAGE_ORDER = [
        PipelineStage.EMPTY,
        PipelineStage.LOADED,
        PipelineStage.INTERPOLATED,
        PipelineStage.SEGMENTED,
        PipelineStage.MASK_EDITED,
        PipelineStage.REGISTERED,
        PipelineStage.RECONSTRUCTED,
    ]

    # Defines which data fields are cleared when rolling back to each stage
    STAGE_CLEARERS = {
        PipelineStage.EMPTY: [
            "phases",
            "interpolated_phases",
            "interpolated_spacing",
            "segmentation",
            "edited_mask",
            "registered_phases",
            "subtraction_maps",
            "reconstruction_meshes",
        ],
        PipelineStage.LOADED: [
            "interpolated_phases",
            "interpolated_spacing",
            "segmentation",
            "edited_mask",
            "registered_phases",
            "subtraction_maps",
            "reconstruction_meshes",
        ],
        PipelineStage.INTERPOLATED: [
            "segmentation",
            "edited_mask",
            "registered_phases",
            "subtraction_maps",
            "reconstruction_meshes",
        ],
        PipelineStage.SEGMENTED: [
            "edited_mask",
            "registered_phases",
            "subtraction_maps",
            "reconstruction_meshes",
        ],
        PipelineStage.MASK_EDITED: [
            "registered_phases",
            "subtraction_maps",
            "reconstruction_meshes",
        ],
        PipelineStage.REGISTERED: [
            "reconstruction_meshes",
        ],
    }

    def __init__(
        self,
        study: Any,  # PatientStudy from db.models
        progress_callback: Optional[Callable[[str, int, str], None]] = None,
    ) -> None:
        """
        Initialize pipeline controller for a study.

        Args:
            study: PatientStudy instance containing all data
            progress_callback: Optional async callable(stage, percent, message) for progress updates
        """
        self.study = study
        self.progress_callback = progress_callback
        self.current_stage = study.current_stage
        self.history: List[StageResult] = []
        self._lock = asyncio.Lock()  # Prevent concurrent stage execution

    def can_execute(self, target_stage: PipelineStage) -> bool:
        """
        Check if target stage can be executed given current pipeline state.

        Args:
            target_stage: Stage to check

        Returns:
            True if prerequisites are met, False otherwise
        """
        if target_stage == PipelineStage.EMPTY:
            return True  # Can always reset to empty

        # Target stage requires the previous stage to be complete
        required_prior_value = target_stage.value - 1
        return self.current_stage.value >= required_prior_value

    def get_prerequisite_stage(self, target_stage: PipelineStage) -> Optional[PipelineStage]:
        """
        Get the prerequisite stage for target stage.

        Args:
            target_stage: Stage to check

        Returns:
            Required prior stage, or None if target is EMPTY or LOADED
        """
        if target_stage.value <= 1:
            return None

        required_index = target_stage.value - 1
        if 0 <= required_index < len(self.STAGE_ORDER):
            return self.STAGE_ORDER[required_index]

        return None

    async def execute_stage(
        self,
        stage: PipelineStage,
        executor: Callable,
        **params: Any
    ) -> StageResult:
        """
        Execute a pipeline stage with timing, error handling, and progress reporting.

        Args:
            stage: Which stage to run
            executor: Async callable that performs the work.
                      Signature: async def executor(study, progress_callback, **params) -> Dict[str, Any]
            **params: Stage-specific parameters to pass to executor

        Returns:
            StageResult with success/failure, timing, and metrics

        Raises:
            PipelineOrderError: If prerequisites are not met
            Exception: If executor raises an unhandled exception
        """
        async with self._lock:
            # Check prerequisites
            if not self.can_execute(stage):
                required = self.get_prerequisite_stage(stage)
                raise PipelineOrderError(
                    f"Cannot execute {stage.name}: requires {required.name if required else 'previous stage'} to be complete",
                    {
                        "target_stage": stage.name,
                        "current_stage": self.current_stage.name,
                        "required_stage": required.name if required else None,
                    }
                )

            logger.info(
                f"Starting pipeline stage: {stage.name}",
                extra={
                    "stage": stage.name,
                    "current_stage": self.current_stage.name,
                    "params": params,
                }
            )

            start_time = time.time()

            try:
                # Execute stage with progress callback
                result_data = await executor(self.study, self.progress_callback, **params)

                duration = time.time() - start_time

                # Extract output keys and metrics from result
                output_keys = []
                metrics = {}

                if isinstance(result_data, dict):
                    output_keys = [k for k in result_data.keys() if k != "metrics"]
                    metrics = result_data.get("metrics", {})

                result = StageResult(
                    stage=stage,
                    success=True,
                    duration_seconds=duration,
                    output_keys=output_keys,
                    metrics=metrics,
                )

                # Update pipeline state
                self.current_stage = stage
                self.study.current_stage = stage

                logger.info(
                    f"Stage {stage.name} completed successfully",
                    extra={
                        "stage": stage.name,
                        "duration": duration,
                        "output_keys": output_keys,
                        "metrics": metrics,
                    }
                )

            except Exception as e:
                duration = time.time() - start_time

                result = StageResult(
                    stage=stage,
                    success=False,
                    duration_seconds=duration,
                    output_keys=[],
                    error=str(e),
                )

                logger.error(
                    f"Stage {stage.name} failed",
                    extra={
                        "stage": stage.name,
                        "duration": duration,
                        "error": str(e),
                        "error_type": type(e).__name__,
                    },
                    exc_info=True
                )

                # Re-raise the exception after logging
                raise

            finally:
                # Always record in history
                self.history.append(result)

            return result

    def rollback_to(self, target_stage: PipelineStage) -> None:
        """
        Roll back pipeline state to a previous stage.

        Clears data generated by stages after the target stage.
        Useful when user wants to re-run interpolation with different parameters.

        Args:
            target_stage: Stage to roll back to

        Example:
            # Re-run interpolation with different spacing
            controller.rollback_to(PipelineStage.LOADED)
            await controller.execute_stage(PipelineStage.INTERPOLATED, ...)
        """
        if target_stage >= self.current_stage:
            logger.warning(
                f"Rollback to {target_stage.name} requested, but already at {self.current_stage.name}. No action taken."
            )
            return

        logger.info(
            f"Rolling back from {self.current_stage.name} to {target_stage.name}",
            extra={
                "from_stage": self.current_stage.name,
                "to_stage": target_stage.name,
            }
        )

        # Get fields to clear for target stage
        fields_to_clear = self.STAGE_CLEARERS.get(target_stage, [])

        # Clear data fields
        for field_name in fields_to_clear:
            if hasattr(self.study, field_name):
                attr = getattr(self.study, field_name)

                # Reset to appropriate empty value based on type
                if isinstance(attr, dict):
                    setattr(self.study, field_name, {})
                elif isinstance(attr, list):
                    setattr(self.study, field_name, [])
                else:
                    setattr(self.study, field_name, None)

                logger.debug(f"Cleared field: {field_name}")

        # Update pipeline state
        self.current_stage = target_stage
        self.study.current_stage = target_stage

        logger.info(f"Rollback complete. Current stage: {target_stage.name}")

    def get_stage_summary(self) -> Dict[str, Any]:
        """
        Get summary of pipeline state and history.

        Returns:
            Dictionary with current stage, completion status, and history
        """
        return {
            "current_stage": self.current_stage.name,
            "current_stage_value": self.current_stage.value,
            "total_stages": len(self.STAGE_ORDER),
            "completion_percentage": (self.current_stage.value / (len(self.STAGE_ORDER) - 1)) * 100,
            "history": [result.to_dict() for result in self.history],
            "total_processing_time": sum(r.duration_seconds for r in self.history if r.success),
            "failed_stages": [r.stage.name for r in self.history if not r.success],
        }

    def get_next_stage(self) -> Optional[PipelineStage]:
        """
        Get the next stage that can be executed.

        Returns:
            Next stage in sequence, or None if at final stage
        """
        next_value = self.current_stage.value + 1
        if next_value < len(self.STAGE_ORDER):
            return self.STAGE_ORDER[next_value]
        return None

    def is_complete(self) -> bool:
        """Check if pipeline has reached the final stage."""
        return self.current_stage == PipelineStage.RECONSTRUCTED

    def get_available_stages(self) -> List[PipelineStage]:
        """
        Get list of stages that can currently be executed.

        Returns:
            List of executable stages (typically just the next stage)
        """
        available = []

        # Can always rollback to any previous stage
        for stage in self.STAGE_ORDER:
            if stage < self.current_stage:
                available.append(stage)

        # Can execute next stage if not at the end
        next_stage = self.get_next_stage()
        if next_stage:
            available.append(next_stage)

        return available


__all__ = [
    "PipelineStage",
    "StageResult",
    "PipelineController",
]
