#!/bin/bash

#
# RITE-NOW Application Stop Script
#
# Gracefully stops the RITE-NOW application running in background mode.
# Sends SIGTERM for graceful shutdown, waits, then SIGKILL if necessary.
#
# Usage:
#   bash scripts/stop.sh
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

echo "======================================================================"
echo "RITE-NOW Application Shutdown"
echo "======================================================================"

# Load environment to get data directory
if [ -f ".env" ]; then
    export $(grep -v '^#' .env | xargs)
fi

DATA_DIR="${RITE_NOW_DATA_DIR:-./data}"
PID_FILE="$DATA_DIR/rite_now.pid"

# Check if PID file exists
if [ ! -f "$PID_FILE" ]; then
    print_warning "PID file not found at $PID_FILE"
    print_info "RITE-NOW may not be running, or was started in foreground mode"

    # Try to find process by name
    PIDS=$(pgrep -f "uvicorn rite_now.main:app" || true)
    if [ -n "$PIDS" ]; then
        print_info "Found RITE-NOW process(es): $PIDS"
        read -p "Kill these processes? [Y/n] " -n 1 -r
        echo
        if [[ ! $REPLY =~ ^[Nn]$ ]]; then
            echo "$PIDS" | xargs kill -TERM 2>/dev/null || true
            sleep 2
            echo "$PIDS" | xargs kill -KILL 2>/dev/null || true
            print_success "Processes terminated"
        fi
    else
        print_info "No RITE-NOW processes found"
    fi

    exit 0
fi

# Read PID from file
PID=$(cat "$PID_FILE")

# Check if process is running
if ! ps -p "$PID" > /dev/null 2>&1; then
    print_warning "Process $PID is not running (stale PID file)"
    rm -f "$PID_FILE"
    print_info "Removed stale PID file"
    exit 0
fi

print_info "Found RITE-NOW process (PID: $PID)"
print_info "Sending SIGTERM for graceful shutdown..."

# Send SIGTERM for graceful shutdown
kill -TERM "$PID" 2>/dev/null || {
    print_error "Failed to send SIGTERM (permission denied?)"
    exit 1
}

# Wait up to 10 seconds for graceful shutdown
print_info "Waiting for graceful shutdown (up to 10 seconds)..."
WAIT_COUNT=0
MAX_WAIT=10

while ps -p "$PID" > /dev/null 2>&1 && [ $WAIT_COUNT -lt $MAX_WAIT ]; do
    sleep 1
    WAIT_COUNT=$((WAIT_COUNT + 1))
    echo -n "."
done
echo ""

# Check if process stopped
if ! ps -p "$PID" > /dev/null 2>&1; then
    print_success "RITE-NOW stopped gracefully"
    rm -f "$PID_FILE"
    exit 0
fi

# Process still running, send SIGKILL
print_warning "Process did not stop gracefully, sending SIGKILL..."
kill -KILL "$PID" 2>/dev/null || true

# Wait a moment
sleep 1

# Final check
if ! ps -p "$PID" > /dev/null 2>&1; then
    print_success "RITE-NOW stopped forcefully"
    rm -f "$PID_FILE"
    exit 0
else
    print_error "Failed to stop RITE-NOW (PID: $PID)"
    print_info "You may need to manually kill the process"
    exit 1
fi
