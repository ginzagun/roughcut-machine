"""Roughcut Machine — automatic rough cuts from raw clips."""
import os
from pathlib import Path

__version__ = "2.0.0"

# GUI MCP hosts (Claude Desktop, Antigravity, etc.) often omit Homebrew & ~/.local/bin from PATH.
for _p in ("/opt/homebrew/bin", "/usr/local/bin", str(Path("~/.local/bin").expanduser())):
    if _p not in os.environ.get("PATH", "").split(os.pathsep) and os.path.isdir(_p):
        os.environ["PATH"] = _p + os.pathsep + os.environ.get("PATH", "")

