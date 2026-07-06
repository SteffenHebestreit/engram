"""Entrypoint shim: the FastAPI app moved to engram/interfaces/main.py (layer 3).

Kept so the published `uvicorn engram.main:app` target keeps working; new code
should import from `engram.interfaces.main`.
"""

from .interfaces.main import app  # noqa: F401
