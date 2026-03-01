"""
FastAPI application factory for RITE-NOW.

Creates and configures the FastAPI application instance with all routes,
middleware, static file serving, and lifecycle event handlers.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from rite_now import __version__, __app_name__
from rite_now.core.config import config
from rite_now.core.logging import get_logger
from rite_now.db.database import DatabaseManager
from rite_now.utils.gpu_manager import GPUManager
from rite_now.utils.task_queue import TaskQueue
from rite_now.web.routes import router as api_router
from rite_now.web.websocket import ProgressManager, websocket_progress_endpoint

logger = get_logger(__name__)

# Shared instances (initialized in lifespan)
db_manager: DatabaseManager = None
gpu_manager: GPUManager = None
task_queue: TaskQueue = None
progress_manager: ProgressManager = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager.

    Handles startup and shutdown operations including:
    - Database initialization
    - GPU manager initialization
    - Task queue startup
    - Directory creation
    - Resource cleanup on shutdown
    """
    global db_manager, gpu_manager, task_queue, progress_manager

    logger.info(f"Starting {__app_name__} v{__version__}")

    try:
        # Ensure required directories exist
        logger.info("Creating data directories...")
        config.ensure_directories()

        # Validate configuration
        errors = config.validate()
        if errors:
            for error in errors:
                logger.error(f"Configuration error: {error}")
            raise RuntimeError("Configuration validation failed")

        # Initialize database
        logger.info("Initializing database...")
        db_manager = DatabaseManager(config.get_database_path())
        await db_manager.init_db()

        # Initialize GPU manager
        logger.info("Initializing GPU manager...")
        gpu_manager = GPUManager()
        gpu_status = gpu_manager.get_status()
        logger.info(f"GPU status: {gpu_status}")

        # Initialize task queue
        logger.info("Initializing task queue...")
        task_queue = TaskQueue()
        await task_queue.start()

        # Initialize progress manager
        logger.info("Initializing progress manager...")
        progress_manager = ProgressManager()

        logger.info(f"{__app_name__} startup complete")

        # Application is running
        yield

    except Exception as e:
        logger.exception(f"Startup failed: {e}")
        raise

    finally:
        # Shutdown operations
        logger.info("Shutting down...")

        # Stop task queue
        if task_queue:
            logger.info("Stopping task queue...")
            await task_queue.stop()

        # Close database
        if db_manager:
            logger.info("Closing database...")
            await db_manager.close()

        # Clear GPU cache
        if gpu_manager:
            logger.info("Clearing GPU cache...")
            gpu_manager.clear_cache()

        logger.info("Shutdown complete")


def create_app() -> FastAPI:
    """
    Create and configure FastAPI application.

    Returns:
        Configured FastAPI instance ready to serve.
    """
    # Create FastAPI instance
    app = FastAPI(
        title=__app_name__,
        description="Renal Intravascular Tumor Extension — Networked Optimized Workflow",
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url="/api/redoc",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, restrict to specific origins
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Include API routes
    app.include_router(api_router)

    # WebSocket endpoint for progress updates
    @app.websocket("/ws/progress/{job_id}")
    async def websocket_progress(websocket: WebSocket, job_id: str):
        """WebSocket endpoint for real-time progress updates."""
        await websocket_progress_endpoint(websocket, job_id, progress_manager)

    # Mount static files
    project_root = Path(__file__).parent.parent.parent
    static_dir = project_root / "static"
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
        logger.info(f"Mounted static files from {static_dir}")
    else:
        logger.warning(f"Static directory not found: {static_dir}")

    # Health check endpoint
    @app.get("/health")
    async def health_check():
        """Simple health check endpoint."""
        return {
            "status": "healthy",
            "version": __version__,
            "gpu_available": not config.FORCE_CPU,
        }

    logger.info("FastAPI application created")

    return app


# Export factory function
__all__ = ["create_app"]
