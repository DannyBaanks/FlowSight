"""Adapter for the MCP server SDK (CrossPlatform-Parity capability contract).

Contract: exposing tools needs a ``MCPServer``-shaped object built from an
already installed SDK layout. The product code declares only that contract.

Layouts seen in the wild:
  * ``mcp.server.mcpserver.MCPServer``  -> mcp 2.x (the one this repo targets)
  * ``mcp.server.fastmcp.FastMCP``      -> mcp 1.x (current stable pip release)

On any host (Linux, macOS, Windows) the same resolve order applies. When no
SDK is installed the adapter returns ``None``: the server then reports
``UNAVAILABLE`` and the rest of the tools stay importable, instead of crashing
the whole product. No emulation is invented.
"""
from __future__ import annotations

MODULE_UNAVAILABLE = "mcp-sdk-not-installed"


def get_mcp_server_class():
    """Return the MCPServer-compatible class of the installed SDK, or None."""
    try:
        from mcp.server.mcpserver import MCPServer  # type: ignore[attr-defined]

        return MCPServer
    except Exception:
        pass
    try:
        from mcp.server.fastmcp import FastMCP  # type: ignore[attr-defined]

        return FastMCP
    except Exception:
        return None


def is_available() -> bool:
    """True when a usable MCP SDK is installed on this host."""
    return get_mcp_server_class() is not None


def unavailable_reason() -> str:
    """Machine-readable cause when the capability is absent."""
    return MODULE_UNAVAILABLE