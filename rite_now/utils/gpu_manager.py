"""
GPU management and monitoring for RITE-NOW application.

Provides centralized GPU device management, memory monitoring, and
resource tracking for ML operations. Gracefully falls back to CPU
when CUDA is unavailable.
"""

import logging
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import torch

from rite_now.core.config import config

logger = logging.getLogger(__name__)

# Try to import pynvml for NVIDIA GPU monitoring
try:
    import pynvml
    PYNVML_AVAILABLE = True
except ImportError:
    PYNVML_AVAILABLE = False
    logger.warning("pynvml not available - GPU monitoring will be limited")


class GPUManager:
    """
    GPU resource management and monitoring.

    Handles device selection, memory tracking, and performance monitoring
    for PyTorch CUDA operations. Automatically falls back to CPU when
    CUDA is unavailable or when FORCE_CPU is set.

    Configuration is loaded from environment variables:
    - RITE_NOW_GPU_DEVICE: GPU device index (default: 0)
    - RITE_NOW_FORCE_CPU: Force CPU-only mode (default: false)
    - RITE_NOW_GPU_MEMORY_FRACTION: Max GPU memory to use (default: 0.9)
    - RITE_NOW_MONITOR_MEMORY_WARNING_THRESHOLD_GB: Warning threshold (default: 2.0)
    """

    def __init__(self):
        """
        Initialize GPU manager.

        Automatically detects CUDA availability and initializes NVML
        if available.
        """
        self._device: Optional[torch.device] = None
        self._nvml_initialized = False
        self._cuda_available = torch.cuda.is_available() and not config.FORCE_CPU

        if self._cuda_available and PYNVML_AVAILABLE:
            try:
                pynvml.nvmlInit()
                self._nvml_initialized = True
                logger.info("NVML initialized successfully for GPU monitoring")
            except Exception as e:
                logger.warning(f"Failed to initialize NVML: {e}")
                self._nvml_initialized = False

        # Initialize device
        self._initialize_device()

    def _initialize_device(self) -> None:
        """
        Initialize the PyTorch device based on configuration.

        Sets up the appropriate device (CUDA or CPU) and applies
        memory fraction limits for CUDA devices.
        """
        if config.FORCE_CPU:
            self._device = torch.device("cpu")
            logger.info("GPU manager initialized in CPU-only mode (FORCE_CPU=true)")
            return

        if not self._cuda_available:
            self._device = torch.device("cpu")
            logger.warning("CUDA not available - falling back to CPU")
            return

        # CUDA is available
        device_id = config.GPU_DEVICE
        device_count = torch.cuda.device_count()

        if device_id >= device_count:
            logger.warning(
                f"Requested GPU device {device_id} but only {device_count} available - "
                f"using device 0"
            )
            device_id = 0

        self._device = torch.device(f"cuda:{device_id}")

        # Set memory fraction if specified
        if config.GPU_MEMORY_FRACTION < 1.0:
            try:
                torch.cuda.set_per_process_memory_fraction(
                    config.GPU_MEMORY_FRACTION,
                    device=device_id
                )
                logger.info(
                    f"Set GPU memory fraction to {config.GPU_MEMORY_FRACTION} "
                    f"for device {device_id}"
                )
            except Exception as e:
                logger.warning(f"Failed to set GPU memory fraction: {e}")

        # Log device info
        device_name = torch.cuda.get_device_name(device_id)
        total_memory_gb = torch.cuda.get_device_properties(device_id).total_memory / 1024**3
        logger.info(
            f"GPU manager initialized: {device_name} "
            f"(device {device_id}, {total_memory_gb:.1f} GB total memory)"
        )

    def get_device(self) -> torch.device:
        """
        Get the current PyTorch device.

        Returns:
            torch.device instance (either 'cuda:X' or 'cpu').
        """
        return self._device

    def is_cuda_available(self) -> bool:
        """
        Check if CUDA is available and enabled.

        Returns:
            True if using CUDA, False if using CPU.
        """
        return self._device.type == "cuda"

    def get_status(self) -> Dict[str, Any]:
        """
        Get comprehensive GPU status information.

        Returns a dictionary containing:
        - device: Device name (e.g., 'cuda:0' or 'cpu')
        - device_name: Human-readable device name
        - cuda_available: Whether CUDA is available
        - total_memory_gb: Total GPU memory in GB (if CUDA)
        - allocated_memory_gb: Currently allocated memory in GB (if CUDA)
        - reserved_memory_gb: Reserved memory in GB (if CUDA)
        - free_memory_gb: Free memory in GB (if CUDA)
        - utilization_percent: GPU utilization percentage (if NVML available)
        - temperature_c: GPU temperature in Celsius (if NVML available)
        - power_watts: Current power draw in watts (if NVML available)

        Returns:
            Dictionary with GPU status information.
        """
        status = {
            "device": str(self._device),
            "device_name": "CPU",
            "cuda_available": self._cuda_available,
        }

        if not self.is_cuda_available():
            return status

        device_id = self._device.index
        device_props = torch.cuda.get_device_properties(device_id)

        status["device_name"] = device_props.name
        status["total_memory_gb"] = device_props.total_memory / 1024**3
        status["allocated_memory_gb"] = torch.cuda.memory_allocated(device_id) / 1024**3
        status["reserved_memory_gb"] = torch.cuda.memory_reserved(device_id) / 1024**3
        status["free_memory_gb"] = (
            status["total_memory_gb"] - status["allocated_memory_gb"]
        )

        # Get NVML stats if available
        if self._nvml_initialized:
            try:
                handle = pynvml.nvmlDeviceGetHandleByIndex(device_id)

                # Utilization
                utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)
                status["utilization_percent"] = utilization.gpu

                # Temperature
                temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
                status["temperature_c"] = temp

                # Power
                power_mw = pynvml.nvmlDeviceGetPowerUsage(handle)
                status["power_watts"] = power_mw / 1000.0

                # Memory info from NVML (more accurate than PyTorch)
                mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                status["nvml_total_memory_gb"] = mem_info.total / 1024**3
                status["nvml_used_memory_gb"] = mem_info.used / 1024**3
                status["nvml_free_memory_gb"] = mem_info.free / 1024**3

            except Exception as e:
                logger.debug(f"Failed to get NVML stats: {e}")

        return status

    def clear_cache(self) -> None:
        """
        Clear PyTorch CUDA cache.

        Releases all unoccupied cached memory from the GPU memory allocator.
        This can help recover memory after large operations, but may cause
        brief performance degradation as the cache rebuilds.
        """
        if not self.is_cuda_available():
            return

        torch.cuda.empty_cache()
        logger.debug("GPU cache cleared")

    def check_memory(self, required_gb: float) -> bool:
        """
        Check if sufficient GPU memory is available.

        Args:
            required_gb: Required memory in gigabytes.

        Returns:
            True if sufficient memory is available (or if using CPU).

        Raises:
            RuntimeError: If CUDA is required but insufficient memory available.
        """
        if not self.is_cuda_available():
            logger.debug(f"Memory check skipped (CPU mode) - requested {required_gb:.2f} GB")
            return True

        status = self.get_status()
        free_memory_gb = status["free_memory_gb"]

        if free_memory_gb < required_gb:
            error_msg = (
                f"Insufficient GPU memory: {free_memory_gb:.2f} GB available, "
                f"{required_gb:.2f} GB required"
            )
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        logger.debug(
            f"Memory check passed: {free_memory_gb:.2f} GB available, "
            f"{required_gb:.2f} GB required"
        )
        return True

    def monitor_memory(self, interval_seconds: Optional[int] = None) -> None:
        """
        Log current GPU memory status.

        This is intended to be called periodically during long-running
        operations to track memory usage over time.

        Args:
            interval_seconds: Logging interval from config if None.
        """
        if not self.is_cuda_available():
            return

        status = self.get_status()

        free_gb = status["free_memory_gb"]
        allocated_gb = status["allocated_memory_gb"]
        total_gb = status["total_memory_gb"]
        utilization = status.get("utilization_percent", 0)
        temp = status.get("temperature_c", 0)

        log_msg = (
            f"GPU {self._device.index}: "
            f"{allocated_gb:.2f}/{total_gb:.2f} GB allocated, "
            f"{free_gb:.2f} GB free"
        )

        if utilization > 0:
            log_msg += f", {utilization}% utilization"
        if temp > 0:
            log_msg += f", {temp}°C"

        # Check warning threshold
        if free_gb < config.MONITOR_MEMORY_WARNING_THRESHOLD_GB:
            logger.warning(
                f"Low GPU memory: {free_gb:.2f} GB free "
                f"(threshold: {config.MONITOR_MEMORY_WARNING_THRESHOLD_GB:.2f} GB)"
            )
        else:
            logger.info(log_msg)

    @contextmanager
    def track_memory(self, operation_name: str) -> Iterator[None]:
        """
        Context manager for tracking memory usage of an operation.

        Logs memory before and after the operation, and calculates the
        memory delta. Automatically clears cache on exit if configured.

        Args:
            operation_name: Name of the operation being tracked.

        Yields:
            None

        Example:
            with gpu_manager.track_memory("interpolation"):
                # Perform GPU-intensive operation
                result = model(input_tensor)
        """
        if not self.is_cuda_available():
            yield
            return

        # Get initial memory state
        torch.cuda.synchronize(self._device)
        initial_allocated = torch.cuda.memory_allocated(self._device) / 1024**3
        initial_time = time.time()

        logger.info(
            f"Starting {operation_name} - "
            f"Initial GPU memory: {initial_allocated:.2f} GB"
        )

        try:
            yield
        finally:
            # Get final memory state
            torch.cuda.synchronize(self._device)
            final_allocated = torch.cuda.memory_allocated(self._device) / 1024**3
            delta_allocated = final_allocated - initial_allocated
            elapsed_time = time.time() - initial_time

            logger.info(
                f"Completed {operation_name} in {elapsed_time:.2f}s - "
                f"GPU memory: {final_allocated:.2f} GB "
                f"(delta: {delta_allocated:+.2f} GB)"
            )

            # Clear cache if memory increased significantly
            if delta_allocated > 1.0:
                self.clear_cache()

    def get_device_properties(self) -> Optional[Dict[str, Any]]:
        """
        Get detailed CUDA device properties.

        Returns:
            Dictionary with device properties, or None if using CPU.
        """
        if not self.is_cuda_available():
            return None

        props = torch.cuda.get_device_properties(self._device)

        return {
            "name": props.name,
            "major": props.major,
            "minor": props.minor,
            "total_memory": props.total_memory,
            "multi_processor_count": props.multi_processor_count,
            "is_integrated": props.is_integrated,
            "is_multi_gpu_board": props.is_multi_gpu_board,
        }

    def __del__(self):
        """Cleanup NVML on deletion."""
        if self._nvml_initialized:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


__all__ = ["GPUManager"]
