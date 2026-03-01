"""
Async task queue for background processing in RITE-NOW application.

Provides task management for long-running operations with progress tracking,
timeout enforcement, and automatic cleanup. All tasks execute asynchronously
without blocking the web server.
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Coroutine, Dict, Optional

from rite_now.core.config import config

logger = logging.getLogger(__name__)


class TaskState(Enum):
    """
    Task execution state.

    Tracks the lifecycle of a background task from submission to completion.
    """
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def __str__(self) -> str:
        return self.value

    def is_terminal(self) -> bool:
        """
        Check if this is a terminal state.

        Returns:
            True if task is in a terminal state (completed, failed, or cancelled).
        """
        return self in (TaskState.COMPLETED, TaskState.FAILED, TaskState.CANCELLED)


@dataclass
class TaskStatus:
    """
    Status information for a background task.

    Tracks all relevant information about a task's execution state,
    progress, and results.

    Attributes:
        id: Unique task identifier.
        name: Human-readable task name.
        state: Current execution state.
        progress_percent: Progress percentage [0, 100].
        message: Current status message.
        result: Task result (if completed successfully).
        error: Error message (if failed).
        started_at: When the task started running.
        completed_at: When the task completed/failed/cancelled.
    """
    id: str
    name: str
    state: TaskState = TaskState.PENDING
    progress_percent: float = 0.0
    message: str = ""
    result: Any = None
    error: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert status to dictionary for serialization.

        Returns:
            Dictionary representation of task status.
        """
        return {
            "id": self.id,
            "name": self.name,
            "state": self.state.value,
            "progress_percent": self.progress_percent,
            "message": self.message,
            "result": self.result,
            "error": self.error,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }


class TaskQueue:
    """
    Async background task queue with progress tracking.

    Manages execution of long-running background tasks with:
    - Concurrent task limiting (configured via TASK_MAX_CONCURRENT)
    - Progress callback support for real-time updates
    - Timeout enforcement (configured via TASK_TIMEOUT_SECONDS)
    - Automatic cleanup of completed tasks
    - Task cancellation

    All tasks are executed as asyncio coroutines. The queue respects
    the maximum concurrent task limit to prevent resource exhaustion.
    """

    def __init__(self):
        """
        Initialize task queue.

        Sets up internal data structures and starts the cleanup task.
        """
        self._tasks: Dict[str, TaskStatus] = {}
        self._task_futures: Dict[str, asyncio.Task] = {}
        self._semaphore = asyncio.Semaphore(config.TASK_MAX_CONCURRENT)
        self._cleanup_task: Optional[asyncio.Task] = None
        self._running = False

        logger.info(
            f"Task queue initialized with max_concurrent={config.TASK_MAX_CONCURRENT}, "
            f"timeout={config.TASK_TIMEOUT_SECONDS}s"
        )

    async def start(self) -> None:
        """
        Start the task queue.

        Initializes the automatic cleanup task. Should be called during
        application startup.
        """
        if self._running:
            return

        self._running = True
        self._cleanup_task = asyncio.create_task(self._cleanup_loop())
        logger.info("Task queue started")

    async def stop(self) -> None:
        """
        Stop the task queue.

        Cancels all running tasks and the cleanup loop. Should be called
        during application shutdown.
        """
        if not self._running:
            return

        self._running = False

        # Cancel cleanup task
        if self._cleanup_task:
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass

        # Cancel all running tasks
        for task_id in list(self._task_futures.keys()):
            await self.cancel_task(task_id)

        logger.info("Task queue stopped")

    async def submit_task(
        self,
        name: str,
        coroutine: Coroutine,
        progress_callback: Optional[Callable[[float, str], None]] = None
    ) -> str:
        """
        Submit a task for background execution.

        The task will be queued and executed when a slot is available
        (respecting TASK_MAX_CONCURRENT). Progress updates can be provided
        via the progress_callback.

        Args:
            name: Human-readable task name.
            coroutine: Async coroutine to execute.
            progress_callback: Optional callback for progress updates.
                Called with (progress_percent, message).

        Returns:
            Unique task ID for status tracking.

        Example:
            async def my_operation():
                # Long-running operation
                await asyncio.sleep(10)
                return "result"

            task_id = await queue.submit_task("My Operation", my_operation())
            status = queue.get_task_status(task_id)
        """
        task_id = str(uuid.uuid4())

        # Create task status
        status = TaskStatus(
            id=task_id,
            name=name,
            state=TaskState.PENDING,
            message="Task queued"
        )
        self._tasks[task_id] = status

        # Create wrapper coroutine for execution
        async def task_wrapper():
            async with self._semaphore:
                await self._execute_task(task_id, coroutine, progress_callback)

        # Schedule task
        task = asyncio.create_task(task_wrapper())
        self._task_futures[task_id] = task

        logger.info(f"Task submitted: {name} (ID: {task_id})")
        return task_id

    async def _execute_task(
        self,
        task_id: str,
        coroutine: Coroutine,
        progress_callback: Optional[Callable[[float, str], None]]
    ) -> None:
        """
        Execute a task with timeout and error handling.

        Args:
            task_id: Task identifier.
            coroutine: Coroutine to execute.
            progress_callback: Optional progress callback.
        """
        status = self._tasks[task_id]
        status.state = TaskState.RUNNING
        status.started_at = datetime.now()
        status.message = "Task running"

        logger.info(f"Task started: {status.name} (ID: {task_id})")

        try:
            # Execute with timeout
            result = await asyncio.wait_for(
                coroutine,
                timeout=config.TASK_TIMEOUT_SECONDS
            )

            # Task completed successfully
            status.state = TaskState.COMPLETED
            status.result = result
            status.progress_percent = 100.0
            status.message = "Task completed successfully"
            status.completed_at = datetime.now()

            if progress_callback:
                progress_callback(100.0, "Completed")

            duration = (status.completed_at - status.started_at).total_seconds()
            logger.info(
                f"Task completed: {status.name} (ID: {task_id}) in {duration:.2f}s"
            )

        except asyncio.TimeoutError:
            # Task timed out
            status.state = TaskState.FAILED
            status.error = f"Task timed out after {config.TASK_TIMEOUT_SECONDS} seconds"
            status.message = "Task timed out"
            status.completed_at = datetime.now()

            logger.error(f"Task timed out: {status.name} (ID: {task_id})")

        except asyncio.CancelledError:
            # Task was cancelled
            status.state = TaskState.CANCELLED
            status.message = "Task cancelled"
            status.completed_at = datetime.now()

            logger.info(f"Task cancelled: {status.name} (ID: {task_id})")
            raise

        except Exception as e:
            # Task failed with exception
            status.state = TaskState.FAILED
            status.error = str(e)
            status.message = f"Task failed: {type(e).__name__}"
            status.completed_at = datetime.now()

            logger.error(
                f"Task failed: {status.name} (ID: {task_id})",
                exc_info=True
            )

        finally:
            # Clean up future reference
            if task_id in self._task_futures:
                del self._task_futures[task_id]

    def get_task_status(self, task_id: str) -> Optional[TaskStatus]:
        """
        Get current status of a task.

        Args:
            task_id: Task identifier.

        Returns:
            TaskStatus instance, or None if task not found.
        """
        return self._tasks.get(task_id)

    async def cancel_task(self, task_id: str) -> bool:
        """
        Cancel a running or pending task.

        Args:
            task_id: Task identifier.

        Returns:
            True if task was cancelled, False if not found or already terminal.
        """
        status = self._tasks.get(task_id)
        if status is None:
            logger.warning(f"Cannot cancel task {task_id}: not found")
            return False

        if status.state.is_terminal():
            logger.warning(
                f"Cannot cancel task {task_id}: already in terminal state {status.state}"
            )
            return False

        # Cancel the future
        future = self._task_futures.get(task_id)
        if future:
            future.cancel()

        # Update status
        status.state = TaskState.CANCELLED
        status.message = "Task cancelled by user"
        status.completed_at = datetime.now()

        logger.info(f"Task cancelled: {status.name} (ID: {task_id})")
        return True

    def get_all_tasks(self) -> Dict[str, TaskStatus]:
        """
        Get status of all tasks.

        Returns:
            Dictionary mapping task IDs to TaskStatus instances.
        """
        return self._tasks.copy()

    def get_running_tasks(self) -> Dict[str, TaskStatus]:
        """
        Get all currently running tasks.

        Returns:
            Dictionary mapping task IDs to TaskStatus for running tasks.
        """
        return {
            task_id: status
            for task_id, status in self._tasks.items()
            if status.state == TaskState.RUNNING
        }

    def get_pending_tasks(self) -> Dict[str, TaskStatus]:
        """
        Get all pending tasks.

        Returns:
            Dictionary mapping task IDs to TaskStatus for pending tasks.
        """
        return {
            task_id: status
            for task_id, status in self._tasks.items()
            if status.state == TaskState.PENDING
        }

    async def _cleanup_loop(self) -> None:
        """
        Background loop for cleaning up completed tasks.

        Runs periodically (interval from config) and removes tasks
        in terminal states to prevent unbounded memory growth.
        """
        while self._running:
            try:
                await asyncio.sleep(config.TASK_CLEANUP_INTERVAL_SECONDS)

                # Find tasks to clean up
                now = datetime.now()
                cleanup_cutoff = config.TASK_CLEANUP_INTERVAL_SECONDS

                tasks_to_remove = []
                for task_id, status in self._tasks.items():
                    if status.state.is_terminal() and status.completed_at:
                        age_seconds = (now - status.completed_at).total_seconds()
                        if age_seconds > cleanup_cutoff:
                            tasks_to_remove.append(task_id)

                # Remove old tasks
                for task_id in tasks_to_remove:
                    del self._tasks[task_id]

                if tasks_to_remove:
                    logger.info(f"Cleaned up {len(tasks_to_remove)} completed tasks")

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in cleanup loop: {e}", exc_info=True)

    async def wait_for_task(
        self,
        task_id: str,
        poll_interval: float = 0.5
    ) -> TaskStatus:
        """
        Wait for a task to complete.

        Polls task status until it reaches a terminal state.

        Args:
            task_id: Task identifier.
            poll_interval: How often to check status (seconds).

        Returns:
            Final TaskStatus.

        Raises:
            ValueError: If task not found.
        """
        while True:
            status = self.get_task_status(task_id)
            if status is None:
                raise ValueError(f"Task not found: {task_id}")

            if status.state.is_terminal():
                return status

            await asyncio.sleep(poll_interval)

    def update_task_progress(
        self,
        task_id: str,
        progress_percent: float,
        message: str
    ) -> None:
        """
        Update task progress.

        This is intended to be called from within the task coroutine
        to report progress updates.

        Args:
            task_id: Task identifier.
            progress_percent: Progress percentage [0, 100].
            message: Status message.
        """
        status = self._tasks.get(task_id)
        if status is None:
            return

        status.progress_percent = max(0.0, min(100.0, progress_percent))
        status.message = message

        logger.debug(
            f"Task progress: {status.name} (ID: {task_id}) - "
            f"{progress_percent:.1f}% - {message}"
        )


__all__ = ["TaskQueue", "TaskState", "TaskStatus"]
