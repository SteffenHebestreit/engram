"""Entrypoint shim: the FastAPI app moved to app/interfaces/main.py (layer 3).

Kept so the published `uvicorn app.main:app` target keeps working; new code
should import from `app.interfaces.main`.
"""

from .interfaces.main import app  # noqa: F401
