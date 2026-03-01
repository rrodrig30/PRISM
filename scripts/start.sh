#!/bin/bash

#
# RITE-NOW Application Start Script
#
# Starts the RITE-NOW FastAPI application with proper environment setup,
# health checks, and logging.
#
# Usage:
#   bash scripts/start.sh              # Start in foreground
#   bash scripts/start.sh --daemon     # Start in background
#   bash scripts/start.sh --reload     # Start with auto-reload (dev mode)
#

set -e

# Color codes
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

print_success() { echo -e "${GREEN}✓${NC} $1"; }
print_error() { echo -e "${RED}✗${NC} $1"; }
print_warning() { echo -e "${YELLOW}⚠${NC} $1"; }
print_info() { echo -e "${BLUE}ℹ${NC} $1"; }

# Change to project root
cd "$(dirname "$0")/.."

# Parse arguments
DAEMON_MODE=0
RELOAD_MODE=0

while [[ $# -gt 0 ]]; do
    case $1 in
        --daemon)
            DAEMON_MODE=1
            shift
            ;;
        --reload)
            RELOAD_MODE=1
            shift
            ;;
        *)
            print_error "Unknown option: $1"
            echo "Usage: $0 [--daemon] [--reload]"
            exit 1
            ;;
    esac
done

echo "======================================================================"
echo "RITE-NOW Application Startup"
echo "======================================================================"

# Check if virtual environment exists (.venv or venv)
if [ -d ".venv" ]; then
    VENV_DIR=".venv"
elif [ -d "venv" ]; then
    VENV_DIR="venv"
else
    print_error "Virtual environment not found (.venv or venv)"
    print_info "Run: bash scripts/setup_environment.sh"
    exit 1
fi

# Activate virtual environment
print_info "Activating virtual environment ($VENV_DIR)..."
source "$VENV_DIR/bin/activate"

# Load environment variables
if [ -f ".env" ]; then
    print_success ".env file loaded"
    export $(grep -v '^#' .env | xargs)
else
    print_warning ".env file not found, using defaults"
fi

# Get configuration
HOST="${RITE_NOW_HOST:-127.0.0.1}"
PORT="${RITE_NOW_PORT:-8080}"
DATA_DIR="${RITE_NOW_DATA_DIR:-./data}"
LOG_LEVEL="${RITE_NOW_LOG_LEVEL:-INFO}"

# Create data directory if it doesn't exist
mkdir -p "$DATA_DIR/logs"

# Define PID file and log file
PID_FILE="$DATA_DIR/rite_now.pid"
LOG_FILE="$DATA_DIR/logs/rite_now.log"

# Check if already running
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if ps -p "$OLD_PID" > /dev/null 2>&1; then
        print_warning "RITE-NOW is already running (PID: $OLD_PID)"
        read -p "Stop existing instance and restart? [Y/n] " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Nn]$ ]]; then
            print_info "Stopping existing instance..."
            bash scripts/stop.sh
            sleep 2
        else
            print_info "Exiting without restart"
            exit 0
        fi
    else
        print_warning "Stale PID file found, removing..."
        rm -f "$PID_FILE"
    fi
fi

# Run quick verification
print_info "Running pre-flight checks..."
python scripts/verify_installation.py --quick > /dev/null 2>&1

if [ $? -ne 0 ]; then
    print_error "Pre-flight checks failed"
    print_info "Run for details: python scripts/verify_installation.py"
    read -p "Continue anyway? [y/N] " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

print_success "Pre-flight checks passed"

# Build uvicorn command
UVICORN_CMD="python -m uvicorn rite_now.core.app:create_app --factory --host $HOST --port $PORT --log-level $(echo $LOG_LEVEL | tr '[:upper:]' '[:lower:]')"

if [ $RELOAD_MODE -eq 1 ]; then
    UVICORN_CMD="$UVICORN_CMD --reload"
    print_info "Running in development mode with auto-reload"
fi

# Start application
if [ $DAEMON_MODE -eq 1 ]; then
    print_info "Starting RITE-NOW in background mode..."

    # Start with nohup and redirect output to log
    nohup $UVICORN_CMD > "$LOG_FILE" 2>&1 &
    APP_PID=$!

    # Write PID to file
    echo $APP_PID > "$PID_FILE"

    # Wait a moment to check if it started successfully
    sleep 2

    if ps -p "$APP_PID" > /dev/null 2>&1; then
        print_success "RITE-NOW started successfully"
        print_info "PID: $APP_PID"
        print_info "Logs: $LOG_FILE"
        print_info "Access URL: http://$HOST:$PORT"
        echo ""
        print_info "To stop: bash scripts/stop.sh"
        print_info "To view logs: tail -f $LOG_FILE"
    else
        print_error "RITE-NOW failed to start"
        print_info "Check logs: $LOG_FILE"
        rm -f "$PID_FILE"
        exit 1
    fi

else
    print_success "Starting RITE-NOW in foreground mode..."
    echo ""
    print_info "Access URL: http://$HOST:$PORT"
    print_info "Press Ctrl+C to stop"
    echo ""
    echo "======================================================================"
    echo ""

    # Run in foreground
    $UVICORN_CMD
fi
