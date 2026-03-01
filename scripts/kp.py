#!/usr/bin/env python3
"""
Kill processes occupying a given TCP port.

Usage:
    python scripts/kp.py 8080
    python scripts/kp.py 8080 --force
"""

import os
import signal
import subprocess
import sys


def find_pids_on_port(port: int) -> list:
    """Return list of (pid, cmd) tuples for processes listening on *port*."""
    try:
        result = subprocess.run(
            ["ss", "-tlnp", f"sport = :{port}"],
            capture_output=True, text=True
        )
    except FileNotFoundError:
        # Fallback to lsof if ss not available
        result = subprocess.run(
            ["lsof", "-ti", f":{port}"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            return []
        pids = [int(p) for p in result.stdout.strip().split("\n") if p.strip()]
        entries = []
        for pid in pids:
            try:
                cmd = subprocess.run(
                    ["ps", "-p", str(pid), "-o", "cmd="],
                    capture_output=True, text=True
                ).stdout.strip()
            except Exception:
                cmd = "unknown"
            entries.append((pid, cmd))
        return entries

    entries = []
    for line in result.stdout.strip().split("\n"):
        if "pid=" not in line:
            continue
        # Extract all pid= values from the line
        parts = line.split("pid=")
        for part in parts[1:]:
            pid_str = part.split(",")[0].split(")")[0]
            try:
                pid = int(pid_str)
            except ValueError:
                continue
            try:
                cmd = subprocess.run(
                    ["ps", "-p", str(pid), "-o", "cmd="],
                    capture_output=True, text=True
                ).stdout.strip()
            except Exception:
                cmd = "unknown"
            if pid not in [e[0] for e in entries]:
                entries.append((pid, cmd))
    return entries


def main():
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <port> [--force]")
        sys.exit(1)

    try:
        port = int(sys.argv[1])
    except ValueError:
        print(f"Invalid port: {sys.argv[1]}")
        sys.exit(1)

    force = "--force" in sys.argv

    entries = find_pids_on_port(port)

    if not entries:
        print(f"No processes found on port {port}")
        sys.exit(0)

    print(f"Processes on port {port}:")
    for pid, cmd in entries:
        print(f"  PID {pid}: {cmd}")

    sig = signal.SIGKILL if force else signal.SIGTERM
    sig_name = "SIGKILL" if force else "SIGTERM"

    for pid, cmd in entries:
        try:
            os.kill(pid, sig)
            print(f"  Sent {sig_name} to PID {pid}")
        except ProcessLookupError:
            print(f"  PID {pid} already exited")
        except PermissionError:
            print(f"  Permission denied for PID {pid} (try sudo)")

    print(f"Port {port} should now be free")


if __name__ == "__main__":
    main()
