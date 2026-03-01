"""
RITE-NOW application entry point.

Launches the FastAPI application using Uvicorn with configuration
from environment variables and provides graceful shutdown handling.
"""

import asyncio
import signal
import sys
from pathlib import Path

# Add project root to Python path
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn

from rite_now import __version__
from rite_now.core.app import create_app
from rite_now.core.config import config
from rite_now.core.logging import get_logger

logger = get_logger(__name__)


class GracefulShutdown:
    """
    Handles graceful shutdown on SIGINT and SIGTERM signals.

    Ensures that background tasks complete and resources are properly
    released before the application terminates.
    """

    def __init__(self):
        """Initialize shutdown handler."""
        self.shutdown_requested = False
        self.shutdown_event = asyncio.Event()

    def request_shutdown(self, signum, frame):
        """
        Signal handler for graceful shutdown.

        Args:
            signum: Signal number.
            frame: Current stack frame.
        """
        if not self.shutdown_requested:
            logger.info(f"Shutdown signal received (signal {signum})")
            self.shutdown_requested = True
            self.shutdown_event.set()
        else:
            logger.warning("Forcing immediate shutdown...")
            sys.exit(1)

    def install_handlers(self):
        """Install signal handlers for SIGINT and SIGTERM."""
        signal.signal(signal.SIGINT, self.request_shutdown)
        signal.signal(signal.SIGTERM, self.request_shutdown)
        logger.info("Graceful shutdown handlers installed")


def main():
    """
    Main entry point for RITE-NOW application.

    Creates FastAPI app and runs it with Uvicorn server using
    configuration from environment variables.
    """
    logger.info("=" * 70)
    logger.info(f"RITE-NOW v{__version__}")
    logger.info("Renal Intravascular Tumor Extension — Networked Optimized Workflow")
    logger.info("=" * 70)

    # Log configuration
    logger.info(f"Host: {config.HOST}")
    logger.info(f"Port: {config.PORT}")
    logger.info(f"Data directory: {config.DATA_DIR}")
    logger.info(f"Model directory: {config.MODEL_DIR}")
    logger.info(f"GPU device: {config.GPU_DEVICE if not config.FORCE_CPU else 'CPU only'}")
    logger.info(f"Log level: {config.LOG_LEVEL}")
    logger.info(f"Auth enabled: {config.AUTH_TOKEN is not None}")

    # Validate configuration
    errors = config.validate()
    if errors:
        logger.error("Configuration validation failed:")
        for error in errors:
            logger.error(f"  - {error}")
        sys.exit(1)

    # Install graceful shutdown handlers
    shutdown_handler = GracefulShutdown()
    shutdown_handler.install_handlers()

    # Create FastAPI application
    logger.info("Creating FastAPI application...")
    app = create_app()

    # Configure Uvicorn
    uvicorn_config = uvicorn.Config(
        app=app,
        host=config.HOST,
        port=config.PORT,
        log_level=config.LOG_LEVEL.lower(),
        access_log=True,
        server_header=False,
        date_header=False,
        # Workers should be 1 for single-user research application
        # to maintain in-memory state consistency
        workers=1,
    )

    # Create and run server
    server = uvicorn.Server(uvicorn_config)

    try:
        logger.info(f"Starting server on {config.HOST}:{config.PORT}")
        logger.info(f"Open browser to: http://{config.HOST}:{config.PORT}")
        logger.info("Press Ctrl+C to stop")
        logger.info("=" * 70)

        # Run server (blocking)
        server.run()

    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received")
    except Exception as e:
        logger.exception(f"Server error: {e}")
        sys.exit(1)
    finally:
        logger.info("Server stopped")


if __name__ == "__main__":
    main()
