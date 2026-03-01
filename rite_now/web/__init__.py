"""
Web interface layer for RITE-NOW application.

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
