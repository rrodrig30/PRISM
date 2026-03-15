"""
Web interface layer for PRISM application.

Provides FastAPI routes, WebSocket handlers, and web-specific services
for the browser-based medical imaging interface.
"""

__all__ = [
    "routes",
    "websocket",
    "directory_browser",
    "slice_server",
    "scene_server",
]
