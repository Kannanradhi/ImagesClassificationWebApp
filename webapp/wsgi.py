"""Production WSGI entry point for Gunicorn."""

from __future__ import annotations

import os

from app import create_app

application = create_app(os.environ.get("FLASK_ENV", "production"))
app = application
