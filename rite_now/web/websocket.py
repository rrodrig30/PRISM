"""
WebSocket progress streaming for RITE-NOW.

Provides real-time progress updates for long-running pipeline operations
via WebSocket connections. Implements a broadcast system where multiple
clients can subscribe to progress updates for a specific job.
"""

import asyncio
import json
from typing import Any, Callable, Dict, Set
from fastapi import WebSocket, WebSocketDisconnect

from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class ProgressManager:
    """
    Manages WebSocket connections and broadcasts progress updates.

    Singleton pattern - maintains registry of active WebSocket connections
    per job_id and broadcasts progress messages to all connected clients.

    Attributes:
        clients: Dict mapping job_id to set of connected WebSocket instances.
        heartbeat_interval: Seconds between heartbeat pings (default 30).
    """

    def __init__(self, heartbeat_interval: int = 30):
        """
        Initialize progress manager.

        Args:
            heartbeat_interval: Seconds between heartbeat pings to detect dead connections.
        """
        self.clients: Dict[str, Set[WebSocket]] = {}
        self.heartbeat_interval = heartbeat_interval
        self._heartbeat_tasks: Dict[str, asyncio.Task] = {}
        self._lock = asyncio.Lock()

    async def register_client(self, job_id: str, websocket: WebSocket) -> None:
        """
        Register a WebSocket client for a specific job.

        Args:
            job_id: Unique job identifier.
            websocket: WebSocket connection instance.
        """
        async with self._lock:
            if job_id not in self.clients:
                self.clients[job_id] = set()

            self.clients[job_id].add(websocket)
            logger.info(f"Client connected to job {job_id} (total: {len(self.clients[job_id])})")

            # Start heartbeat if first client
            if len(self.clients[job_id]) == 1:
                self._heartbeat_tasks[job_id] = asyncio.create_task(
                    self._heartbeat_loop(job_id)
                )

    async def unregister_client(self, job_id: str, websocket: WebSocket) -> None:
        """
        Unregister a WebSocket client.

        Args:
            job_id: Unique job identifier.
            websocket: WebSocket connection instance.
        """
        async with self._lock:
            if job_id in self.clients:
                self.clients[job_id].discard(websocket)
                remaining = len(self.clients[job_id])

                logger.info(f"Client disconnected from job {job_id} (remaining: {remaining})")

                # Clean up if no clients remain
                if remaining == 0:
                    del self.clients[job_id]

                    # Cancel heartbeat task
                    if job_id in self._heartbeat_tasks:
                        self._heartbeat_tasks[job_id].cancel()
                        del self._heartbeat_tasks[job_id]

    async def broadcast_progress(
        self,
        job_id: str,
        stage: str,
        percent: int,
        message: str,
        metadata: Dict[str, Any] = None,
    ) -> None:
        """
        Broadcast progress update to all clients subscribed to a job.

        Args:
            job_id: Unique job identifier.
            stage: Current pipeline stage (e.g., 'interpolate', 'segment').
            percent: Progress percentage (0-100). Use -1 for error.
            message: Human-readable progress message.
            metadata: Optional additional data to send with update.
        """
        async with self._lock:
            if job_id not in self.clients or len(self.clients[job_id]) == 0:
                return

            # Build progress message
            progress_data = {
                "type": "progress",
                "job_id": job_id,
                "stage": stage,
                "percent": percent,
                "message": message,
                "is_error": percent < 0,
                "is_complete": percent >= 100,
                "metadata": metadata or {},
            }

            message_json = json.dumps(progress_data)

            # Send to all connected clients
            dead_clients = set()
            for client in self.clients[job_id]:
                try:
                    await client.send_text(message_json)
                except Exception as e:
                    logger.warning(f"Failed to send to client: {e}")
                    dead_clients.add(client)

            # Remove dead clients
            for client in dead_clients:
                self.clients[job_id].discard(client)

            if len(self.clients[job_id]) == 0:
                del self.clients[job_id]

    async def _heartbeat_loop(self, job_id: str) -> None:
        """
        Periodic heartbeat to detect and clean up dead connections.

        Args:
            job_id: Job identifier for which to send heartbeats.
        """
        try:
            while True:
                await asyncio.sleep(self.heartbeat_interval)

                async with self._lock:
                    if job_id not in self.clients:
                        break

                    dead_clients = set()
                    ping_message = json.dumps({"type": "ping"})

                    for client in self.clients[job_id]:
                        try:
                            await client.send_text(ping_message)
                        except Exception as e:
                            logger.debug(f"Heartbeat failed for client: {e}")
                            dead_clients.add(client)

                    # Remove dead clients
                    for client in dead_clients:
                        self.clients[job_id].discard(client)

                    if len(self.clients[job_id]) == 0:
                        del self.clients[job_id]
                        break

        except asyncio.CancelledError:
            logger.debug(f"Heartbeat task cancelled for job {job_id}")
        except Exception as e:
            logger.exception(f"Heartbeat loop error for job {job_id}: {e}")

    def create_progress_callback(self, job_id: str) -> Callable:
        """
        Create a progress callback function for a specific job.

        Returns an async callable that can be passed to pipeline operations
        to automatically broadcast progress updates.

        Args:
            job_id: Unique job identifier.

        Returns:
            Async callable with signature (stage, percent, message, **metadata).
        """
        async def callback(
            stage: str,
            percent: int,
            message: str,
            **metadata: Any,
        ) -> None:
            await self.broadcast_progress(job_id, stage, percent, message, metadata)

        return callback

    async def get_job_count(self) -> int:
        """
        Get count of active jobs with connected clients.

        Returns:
            Number of jobs with active WebSocket connections.
        """
        async with self._lock:
            return len(self.clients)

    async def get_client_count(self, job_id: str) -> int:
        """
        Get count of clients connected to a specific job.

        Args:
            job_id: Job identifier.

        Returns:
            Number of connected clients, or 0 if job not found.
        """
        async with self._lock:
            return len(self.clients.get(job_id, set()))


# WebSocket endpoint handler
async def websocket_progress_endpoint(websocket: WebSocket, job_id: str, manager: ProgressManager) -> None:
    """
    WebSocket endpoint handler for progress updates.

    This function should be bound to a FastAPI WebSocket route.

    Args:
        websocket: WebSocket connection instance.
        job_id: Job identifier to subscribe to.
        manager: ProgressManager instance.
    """
    await websocket.accept()
    await manager.register_client(job_id, websocket)

    try:
        # Send initial connection confirmation
        await websocket.send_json({
            "type": "connected",
            "job_id": job_id,
            "message": "Connected to progress stream",
        })

        # Keep connection alive and listen for client messages
        # (client can send pong responses, but we don't require them)
        while True:
            try:
                # Wait for messages from client (timeout after 60 seconds)
                message = await asyncio.wait_for(
                    websocket.receive_text(),
                    timeout=60.0,
                )

                # Handle pong responses
                if message:
                    try:
                        data = json.loads(message)
                        if data.get("type") == "pong":
                            logger.debug(f"Received pong from client for job {job_id}")
                    except json.JSONDecodeError:
                        pass

            except asyncio.TimeoutError:
                # No message received - send ping to keep connection alive
                await websocket.send_json({"type": "ping"})

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected for job {job_id}")
    except Exception as e:
        logger.exception(f"WebSocket error for job {job_id}: {e}")
    finally:
        await manager.unregister_client(job_id, websocket)


# Export main class
__all__ = ["ProgressManager", "websocket_progress_endpoint"]
