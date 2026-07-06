"""Layer 3 — the interfaces: how the outside world talks to engram.

`main.py` is the FastAPI HTTP API; `mcp_server.py` is the MCP adapter (a pure
HTTP proxy onto the API). The interface layer is chosen by what you start —
`uvicorn engram.main:app`, `python -m engram.mcp_server`, or none at all (library
use of the core layer).
"""
