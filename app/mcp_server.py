"""Entrypoint shim: the MCP adapter moved to app/interfaces/mcp_server.py
(layer 3).

Kept so the published `python -m app.mcp_server` invocation keeps working;
new code should import from `app.interfaces.mcp_server`.
"""

from .interfaces.mcp_server import build_server, main  # noqa: F401

if __name__ == "__main__":
    main()
