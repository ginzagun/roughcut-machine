"""MCP server: exposes roughcut v2 to ILONA, Claude, Antigravity, any MCP harness.

Run:  roughcut-mcp        (stdio)
"""
from __future__ import annotations

import anyio
try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
except ImportError:  # mcp 2.x renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as _Server

from .analyze import Settings
from .pipeline import run
from .transcribe import available_engines

mcp = _Server("roughcut")


@mcp.tool()
async def roughcut(
    inputs: list[str],
    output_dir: str | None = None,
    name: str | None = None,
    max_pause: float = 0.45,
    remove_fillers: bool = True,
    remove_retakes: bool = True,
    broll: str = "keep",
    render_video: bool = True,
    resolution: str | None = None,
    orientation: str = "source",
    codec: str = "hevc",
    loudnorm: bool = False,
    fit: str = "pad",
    denoise: bool = False,
    engine: str = "auto",
    lang: str = "id",
    lite: bool = False,
    remove_shaky: bool = True,
    dedup: bool = True,
    remove_unpurpose: bool = True,
    shotlist: bool = True,
    diarize: bool = True,
    ai_curate: bool = False,
) -> dict:
    """Make an automatic rough cut v2 from raw video clips.

    Deduplicates exact/visual copies, trims long pauses, fillers (eee/emm/anu), earlier retakes,
    black frames, blur, sustained shake, and unpurpose shots (sky/wall/finger/overexposed/dark).
    Produces 3 derivative outputs: <name>_roughcut.mp4, <name>_roughcut.srt, and
    <name>_shotlist.json / *_shotlist.md for headless editing (plus optional .fcpxml and report).
    """
    s = Settings(
        max_pause=max_pause, remove_fillers=remove_fillers,
        remove_retakes=remove_retakes, broll=broll, remove_shaky=remove_shaky,
        dedup=dedup, remove_unpurpose=remove_unpurpose,
    )
    lang_code = None if not lang or lang == "auto" else lang
    r = await anyio.to_thread.run_sync(lambda: run(
        inputs, output_dir=output_dir, name=name, engine=engine, lang=lang_code, settings=s,
        render_video=render_video, resolution=resolution, loudnorm=loudnorm, fit=fit, denoise=denoise,
        lite=lite, ai_curate=ai_curate, codec=codec, orientation=orientation,
        shotlist=shotlist, diarize=diarize))
    return {k: r[k] for k in (
        "version", "duration_in", "duration_out", "saved_pct",
        "bytes_in", "bytes_out", "bytes_saved_pct", "duplicates_removed",
        "segments", "outputs", "retakes", "engine", "mode",
    )}


@mcp.tool()
def roughcut_engines() -> list[str]:
    """List speech engines installed on this machine."""
    return available_engines()


def main():
    mcp.run()


if __name__ == "__main__":
    main()
