"""
Structured logging configuration for RITE-NOW application.

Provides JSON-structured logging for file output and human-readable format for console.
Supports dynamic log level configuration via environment variables.
"""

import json
import logging
import sys
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional

from rite_now.core.config import config


class JSONFormatter(logging.Formatter):
    """
    JSON formatter for structured logging to files.

    Outputs log records as single-line JSON objects for easy parsing and analysis.
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record as JSON string.

        Args:
            record: LogRecord to format

        Returns:
            JSON-formatted log string
        """
        log_data = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)

        # Add extra fields if present
        if hasattr(record, "extra_fields"):
            log_data.update(record.extra_fields)

        return json.dumps(log_data)


class ConsoleFormatter(logging.Formatter):
    """
    Human-readable formatter for console output.

    Includes color coding for different log levels (if terminal supports it).
    """

    # ANSI color codes
    COLORS = {
        "DEBUG": "\033[36m",      # Cyan
        "INFO": "\033[32m",       # Green
        "WARNING": "\033[33m",    # Yellow
        "ERROR": "\033[31m",      # Red
        "CRITICAL": "\033[35m",   # Magenta
        "RESET": "\033[0m",       # Reset
    }

    def __init__(self, use_color: bool = True) -> None:
        """
        Initialize console formatter.

        Args:
            use_color: Whether to use ANSI color codes
        """
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        self.use_color = use_color and sys.stdout.isatty()

    def format(self, record: logging.LogRecord) -> str:
        """
        Format log record with optional color coding.

        Args:
            record: LogRecord to format

        Returns:
            Formatted log string
        """
        formatted = super().format(record)

        if self.use_color:
            color = self.COLORS.get(record.levelname, self.COLORS["RESET"])
            reset = self.COLORS["RESET"]
            return f"{color}{formatted}{reset}"

        return formatted


def setup_logging(
    log_level: Optional[str] = None,
    log_file: Optional[Path] = None,
    enable_console: bool = True,
    enable_file: bool = True,
) -> None:
    """
    Configure application-wide logging.

    Sets up both console and file handlers with appropriate formatters.
    Console uses human-readable format, file uses JSON for structured logging.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Path to log file (defaults to data_dir/logs/rite_now.log)
        enable_console: Whether to log to console
        enable_file: Whether to log to file
    """
    # Get log level from config if not provided
    if log_level is None:
        log_level = config.LOG_LEVEL

    # Validate log level
    numeric_level = getattr(logging, log_level.upper(), None)
    if not isinstance(numeric_level, int):
        numeric_level = logging.INFO

    # Get root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    # Remove existing handlers
    root_logger.handlers.clear()

    # Console handler
    if enable_console:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(numeric_level)
        console_handler.setFormatter(ConsoleFormatter(use_color=True))
        root_logger.addHandler(console_handler)

    # File handler
    if enable_file:
        try:
            if log_file is None:
                log_dir = config.DATA_DIR / "logs"
                log_dir.mkdir(parents=True, exist_ok=True)
                log_file = log_dir / "rite_now.log"

            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=10 * 1024 * 1024,  # 10 MB
                backupCount=5,
                encoding="utf-8"
            )
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(JSONFormatter())
            root_logger.addHandler(file_handler)
        except (PermissionError, OSError) as e:
            # If file logging fails, continue with console only
            if enable_console:
                root_logger.warning(f"Could not setup file logging: {e}. Using console only.")

    # Set lower log level for noisy third-party libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("PIL").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """
    Get or create logger for the specified module.

    Args:
        name: Logger name (typically __name__ of the calling module)

    Returns:
        Logger instance configured for the module
    """
    return logging.getLogger(name)


class LogContext:
    """
    Context manager for adding extra fields to log records.

    Usage:
        with LogContext(operation="interpolation", phase="arterial"):
            logger.info("Starting processing")
            # Log will include operation and phase fields
    """

    def __init__(self, **extra_fields: Any) -> None:
        """
        Initialize log context with extra fields.

        Args:
            **extra_fields: Key-value pairs to add to log records
        """
        self.extra_fields = extra_fields
        self.old_factory = logging.getLogRecordFactory()

    def __enter__(self) -> "LogContext":
        """Enter context and modify log record factory."""
        def record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = self.old_factory(*args, **kwargs)
            record.extra_fields = self.extra_fields
            return record

        logging.setLogRecordFactory(record_factory)
        return self

    def __exit__(self, *args: Any) -> None:
        """Exit context and restore original log record factory."""
        logging.setLogRecordFactory(self.old_factory)


# Initialize logging on module import
setup_logging()


__all__ = [
    "setup_logging",
    "get_logger",
    "LogContext",
    "JSONFormatter",
    "ConsoleFormatter",
]
