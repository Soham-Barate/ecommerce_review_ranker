"""Backward-compatible entrypoint forwarding to `app.api.main:app`."""

from app.api.main import app, create_app

__all__ = ["app", "create_app"]
