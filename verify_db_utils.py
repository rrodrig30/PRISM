#!/usr/bin/env python3
"""
Verification script for RITE-NOW db and utils packages.

This script verifies that all modules are properly implemented and
can be imported without errors. It also performs basic functionality
tests to ensure the implementations are working correctly.
"""

import sys
import asyncio
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def test_imports():
    """Test that all modules can be imported."""
    print("=" * 60)
    print("TESTING IMPORTS")
    print("=" * 60)

    try:
        from rite_now.core.config import config, Config
        print("✓ rite_now.core.config imported successfully")
        print(f"  - DATA_DIR: {config.DATA_DIR}")
        print(f"  - GPU_DEVICE: {config.GPU_DEVICE}")
        print(f"  - TASK_MAX_CONCURRENT: {config.TASK_MAX_CONCURRENT}")
    except Exception as e:
        print(f"✗ Failed to import config: {e}")
        return False

    try:
        from rite_now.db.models import (
            Phase, PipelineStage, DICOMSeriesInfo,
            ROIFeatureVector, SegmentationResult, PatientStudy
        )
        print("✓ rite_now.db.models imported successfully")
        print(f"  - Phase enum: {list(Phase)}")
        print(f"  - PipelineStage enum: {list(PipelineStage)}")
    except Exception as e:
        print(f"✗ Failed to import models: {e}")
        return False

    try:
        from rite_now.db.database import DatabaseManager
        print("✓ rite_now.db.database imported successfully")
    except Exception as e:
        print(f"✗ Failed to import database: {e}")
        return False

    try:
        from rite_now.utils.gpu_manager import GPUManager
        print("✓ rite_now.utils.gpu_manager imported successfully")
        gpu_mgr = GPUManager()
        device = gpu_mgr.get_device()
        print(f"  - Device: {device}")
        status = gpu_mgr.get_status()
        print(f"  - CUDA available: {status['cuda_available']}")
    except Exception as e:
        print(f"✗ Failed to import gpu_manager: {e}")
        return False

    try:
        from rite_now.utils.task_queue import TaskQueue, TaskState, TaskStatus
        print("✓ rite_now.utils.task_queue imported successfully")
        print(f"  - TaskState enum: {list(TaskState)}")
    except Exception as e:
        print(f"✗ Failed to import task_queue: {e}")
        return False

    try:
        from rite_now.utils.file_manager import FileManager, file_manager
        print("✓ rite_now.utils.file_manager imported successfully")
    except Exception as e:
        print(f"✗ Failed to import file_manager: {e}")
        return False

    print("\n✓ All imports successful!\n")
    return True


def test_models():
    """Test data models."""
    print("=" * 60)
    print("TESTING DATA MODELS")
    print("=" * 60)

    from rite_now.db.models import (
        Phase, PipelineStage, DICOMSeriesInfo, PatientStudy
    )
    import numpy as np

    try:
        # Test Phase enum
        phase = Phase.ARTERIAL
        assert phase.value == "arterial"
        assert Phase.from_string("venous") == Phase.VENOUS
        print("✓ Phase enum working correctly")
    except Exception as e:
        print(f"✗ Phase enum test failed: {e}")
        return False

    try:
        # Test PipelineStage enum
        stage = PipelineStage.LOADED
        assert stage < PipelineStage.SEGMENTED
        assert PipelineStage.from_string("interpolated") == PipelineStage.INTERPOLATED
        print("✓ PipelineStage enum working correctly")
    except Exception as e:
        print(f"✗ PipelineStage enum test failed: {e}")
        return False

    try:
        # Test DICOMSeriesInfo
        series_info = DICOMSeriesInfo(
            series_uid="1.2.3.4.5",
            phase=Phase.ARTERIAL,
            file_paths=["/path/to/file1.dcm", "/path/to/file2.dcm"],
            pixel_data=np.zeros((100, 512, 512), dtype=np.int16),
            spacing=(2.5, 0.8, 0.8),
            slice_count=100,
            phase_confidence=0.95
        )
        assert series_info.get_volume_shape() == (100, 512, 512)
        print("✓ DICOMSeriesInfo dataclass working correctly")
    except Exception as e:
        print(f"✗ DICOMSeriesInfo test failed: {e}")
        return False

    try:
        # Test PatientStudy
        study = PatientStudy(
            patient_id="TEST001",
            patient_name="Test Patient",
            study_uid="1.2.3.4.5.6",
            study_date=datetime.now(),
            study_description="Test Study"
        )
        study.phases[Phase.ARTERIAL] = series_info
        assert study.has_phase(Phase.ARTERIAL)
        assert Phase.ARTERIAL in study.get_available_phases()
        print("✓ PatientStudy dataclass working correctly")
    except Exception as e:
        print(f"✗ PatientStudy test failed: {e}")
        return False

    print("\n✓ All model tests passed!\n")
    return True


async def test_database():
    """Test database manager."""
    print("=" * 60)
    print("TESTING DATABASE MANAGER")
    print("=" * 60)

    from rite_now.db.database import DatabaseManager
    from rite_now.db.models import PatientStudy, PipelineStage
    from datetime import datetime
    import tempfile

    # Use temporary database for testing
    temp_db = Path(tempfile.mktemp(suffix=".db"))

    try:
        db = DatabaseManager(db_path=temp_db)
        await db.init_db()
        print("✓ Database initialized successfully")

        # Create test study
        study = PatientStudy(
            patient_id="TEST001",
            patient_name="Test Patient",
            study_uid="1.2.3.4.5.6",
            study_date=datetime.now(),
            study_description="Test Study",
            current_stage=PipelineStage.LOADED
        )

        # Save study
        study_id = await db.save_study(study)
        print(f"✓ Study saved with ID: {study_id}")

        # Retrieve study
        retrieved = await db.get_study(study.study_uid)
        assert retrieved is not None
        assert retrieved["patient_id"] == "TEST001"
        print("✓ Study retrieved successfully")

        # Update stage
        success = await db.update_study_stage(study.study_uid, PipelineStage.INTERPOLATED)
        assert success
        print("✓ Study stage updated successfully")

        # Log processing
        log_id = await db.log_processing(
            study.study_uid,
            "test_operation",
            PipelineStage.INTERPOLATED,
            datetime.now(),
            datetime.now(),
            True,
            parameters={"test": "value"}
        )
        print(f"✓ Processing log created with ID: {log_id}")

        # Get recent studies
        recent = await db.get_recent_studies(limit=5)
        assert len(recent) >= 1
        print(f"✓ Retrieved {len(recent)} recent studies")

        # Cleanup
        await db.close()
        temp_db.unlink()
        print("✓ Database cleaned up")

    except Exception as e:
        print(f"✗ Database test failed: {e}")
        import traceback
        traceback.print_exc()
        if temp_db.exists():
            temp_db.unlink()
        return False

    print("\n✓ All database tests passed!\n")
    return True


async def test_task_queue():
    """Test task queue."""
    print("=" * 60)
    print("TESTING TASK QUEUE")
    print("=" * 60)

    from rite_now.utils.task_queue import TaskQueue, TaskState

    try:
        queue = TaskQueue()
        await queue.start()
        print("✓ Task queue started")

        # Submit a test task
        async def test_task():
            await asyncio.sleep(0.1)
            return "test_result"

        task_id = await queue.submit_task("Test Task", test_task())
        print(f"✓ Task submitted with ID: {task_id}")

        # Wait for task
        status = await queue.wait_for_task(task_id, poll_interval=0.05)
        assert status.state == TaskState.COMPLETED
        assert status.result == "test_result"
        print("✓ Task completed successfully")

        # Test task cancellation
        async def long_task():
            await asyncio.sleep(10)

        cancel_task_id = await queue.submit_task("Long Task", long_task())
        await asyncio.sleep(0.05)
        cancelled = await queue.cancel_task(cancel_task_id)
        assert cancelled
        print("✓ Task cancelled successfully")

        await queue.stop()
        print("✓ Task queue stopped")

    except Exception as e:
        print(f"✗ Task queue test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n✓ All task queue tests passed!\n")
    return True


def test_gpu_manager():
    """Test GPU manager."""
    print("=" * 60)
    print("TESTING GPU MANAGER")
    print("=" * 60)

    from rite_now.utils.gpu_manager import GPUManager
    gpu_manager = GPUManager()

    try:
        device = gpu_manager.get_device()
        print(f"✓ Device retrieved: {device}")

        status = gpu_manager.get_status()
        print(f"✓ GPU status: {status['device_name']}")

        if gpu_manager.is_cuda_available():
            gpu_manager.clear_cache()
            print("✓ GPU cache cleared")

            with gpu_manager.track_memory("test_operation"):
                # Simulate some work
                pass
            print("✓ Memory tracking completed")
        else:
            print("ℹ Running in CPU mode - GPU-specific tests skipped")

    except Exception as e:
        print(f"✗ GPU manager test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n✓ All GPU manager tests passed!\n")
    return True


def test_file_manager():
    """Test file manager."""
    print("=" * 60)
    print("TESTING FILE MANAGER")
    print("=" * 60)

    from rite_now.utils.file_manager import file_manager
    import numpy as np
    import tempfile

    try:
        # Test temp directory
        temp_dir = file_manager.get_temp_dir()
        assert temp_dir.exists()
        print(f"✓ Temporary directory created: {temp_dir}")

        # Test numpy save/load
        test_array = np.random.rand(10, 20, 30)
        temp_path = temp_dir / "test_volume"

        saved_path = file_manager.save_numpy_volume(test_array, temp_path)
        print(f"✓ Numpy volume saved: {saved_path}")

        loaded_array = file_manager.load_numpy_volume(saved_path)
        assert np.allclose(test_array, loaded_array)
        print("✓ Numpy volume loaded and verified")

        # Test disk space
        total, used, free = file_manager.get_available_disk_space()
        print(f"✓ Disk space: {free / 1024**3:.1f} GB free")

        # Cleanup
        file_manager.cleanup_temp()
        print("✓ Temporary directory cleaned up")

    except Exception as e:
        print(f"✗ File manager test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n✓ All file manager tests passed!\n")
    return True


async def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("RITE-NOW DB & UTILS VERIFICATION")
    print("=" * 60 + "\n")

    results = []

    # Test imports
    results.append(("Imports", test_imports()))

    # Test models
    results.append(("Models", test_models()))

    # Test database (async)
    results.append(("Database", await test_database()))

    # Test task queue (async)
    results.append(("Task Queue", await test_task_queue()))

    # Test GPU manager
    results.append(("GPU Manager", test_gpu_manager()))

    # Test file manager
    results.append(("File Manager", test_file_manager()))

    # Print summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)

    all_passed = True
    for name, passed in results:
        status = "PASSED" if passed else "FAILED"
        symbol = "✓" if passed else "✗"
        print(f"{symbol} {name}: {status}")
        if not passed:
            all_passed = False

    print("=" * 60)

    if all_passed:
        print("\n✓ ALL TESTS PASSED!\n")
        return 0
    else:
        print("\n✗ SOME TESTS FAILED\n")
        return 1


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
