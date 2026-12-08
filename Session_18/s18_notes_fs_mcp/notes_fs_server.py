import argparse
import json
import os
from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parent
SANDBOX_DIR = (BASE_DIR / "notes_sandbox").resolve()
MAX_NOTE_CHARS = 2000


def _resolve_sandbox_path(name: str) -> tuple[bool, Path | str]:
    """
    Resolve `name` strictly inside `SANDBOX_DIR` using Path.resolve() and is_relative_to().
    Blocks path traversal ('../secret.txt', 'a/../../secret.txt', backslashes, symlinks, absolute paths).
    """
    if not isinstance(name, str) or not name.strip():
        return False, "Blocked: note name must be a non-empty string."

    raw = name.strip()

    # Reject Windows-style backslashes or null bytes
    if "\\" in raw or "\x00" in raw:
        return False, f"Blocked: invalid path characters in '{raw}'."

    # Reject explicit absolute paths immediately
    p_in = Path(raw)
    if p_in.is_absolute():
        return False, f"Blocked: absolute path '{raw}' is not allowed."

    candidate = (SANDBOX_DIR / p_in).resolve()

    # Verify resolved path is strictly inside SANDBOX_DIR (and not SANDBOX_DIR itself)
    if not candidate.is_relative_to(SANDBOX_DIR) or candidate == SANDBOX_DIR:
        return False, f"Blocked: path traversal outside sandbox detected for '{raw}'."

    # Only allow files directly inside notes_sandbox (no nested subdirectories escaping or hiding)
    if candidate.parent != SANDBOX_DIR:
        return False, f"Blocked: subdirectories are not permitted in sandbox ('{raw}')."

    if candidate.suffix.lower() != ".md":
        return False, f"Blocked: only '.md' markdown files are allowed, got '{candidate.name}'."

    return True, candidate


def list_notes() -> dict:
    """List all markdown (.md) notes inside `notes_sandbox/`."""
    SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(
        f.name for f in SANDBOX_DIR.iterdir()
        if f.is_file() and f.resolve().is_relative_to(SANDBOX_DIR) and f.suffix.lower() == ".md"
    )
    return {
        "ok": True,
        "sandbox": str(SANDBOX_DIR),
        "count": len(files),
        "notes": files
    }


def read_note(name: str) -> dict:
    """Read a markdown note inside `notes_sandbox/`."""
    ok, target_or_err = _resolve_sandbox_path(name)
    if not ok:
        return {"ok": False, "error": str(target_or_err)}

    target: Path = target_or_err
    if not target.exists() or not target.is_file():
        return {"ok": False, "error": f"Note '{name}' does not exist in sandbox."}

    content = target.read_text(encoding="utf-8")
    return {
        "ok": True,
        "name": target.name,
        "line_count": len(content.splitlines()),
        "content": content
    }


def search_notes(keyword: str) -> dict:
    """Search all markdown notes in `notes_sandbox/` for a case-insensitive keyword."""
    if not isinstance(keyword, str) or not keyword.strip():
        return {"ok": False, "error": "Keyword must be a non-empty string."}

    kw = keyword.strip().lower()
    matches = []
    for f in sorted(SANDBOX_DIR.iterdir()):
        if f.is_file() and f.resolve().is_relative_to(SANDBOX_DIR) and f.suffix.lower() == ".md":
            text = f.read_text(encoding="utf-8")
            if kw in text.lower():
                matching_lines = [ln.strip() for ln in text.splitlines() if kw in ln.lower()]
                matches.append({
                    "name": f.name,
                    "matching_lines": matching_lines,
                    "content": text
                })

    return {
        "ok": True,
        "keyword": keyword.strip(),
        "match_count": len(matches),
        "matches": matches
    }


def write_note(name: str, text: str) -> dict:
    """
    Create a new '.md' note inside `notes_sandbox/`:
    - Accepts only '.md' names inside sandbox
    - Accepts text up to 2,000 characters
    - Refuses to overwrite existing notes
    """
    ok, target_or_err = _resolve_sandbox_path(name)
    if not ok:
        return {"ok": False, "error": str(target_or_err)}

    if not isinstance(text, str) or not text.strip():
        return {"ok": False, "error": "Blocked: note text must be non-empty."}

    if len(text) > MAX_NOTE_CHARS:
        return {
            "ok": False,
            "error": f"Blocked: text length {len(text)} exceeds maximum limit of {MAX_NOTE_CHARS} characters."
        }

    target: Path = target_or_err
    if target.exists():
        return {"ok": False, "error": f"Blocked: file '{target.name}' already exists; overwriting is refused."}

    target.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return {
        "ok": True,
        "name": target.name,
        "bytes_written": target.stat().st_size
    }


try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("NotesSandboxMCPServer")

    @mcp.tool()
    def mcp_list_notes() -> dict:
        """List all markdown notes inside notes_sandbox/."""
        return list_notes()

    @mcp.tool()
    def mcp_read_note(name: str) -> dict:
        """Read a markdown note inside notes_sandbox/."""
        return read_note(name)

    @mcp.tool()
    def mcp_search_notes(keyword: str) -> dict:
        """Search markdown notes inside notes_sandbox/ for a keyword."""
        return search_notes(keyword)

    @mcp.tool()
    def mcp_write_note(name: str, text: str) -> dict:
        """Write a new .md note (<= 2000 chars, no overwrite) inside notes_sandbox/."""
        return write_note(name, text)

    HAS_OFFICIAL_MCP = True
except ImportError:
    HAS_OFFICIAL_MCP = False


def run_stdio_fallback():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        msg_id = msg.get("id")
        if msg_id is None:
            continue
        method = msg.get("method", "")
        params = msg.get("params") or {}

        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "NotesSandboxMCPServer", "version": "1.0.0"}
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {"name": "list_notes", "description": "List .md notes in sandbox.", "inputSchema": {"type": "object", "properties": {}}},
                    {"name": "read_note", "description": "Read a .md note in sandbox.", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
                    {"name": "search_notes", "description": "Search notes by keyword.", "inputSchema": {"type": "object", "properties": {"keyword": {"type": "string"}}, "required": ["keyword"]}},
                    {"name": "write_note", "description": "Write a new .md note (<=2000 chars, no overwrite).", "inputSchema": {"type": "object", "properties": {"name": {"type": "string"}, "text": {"type": "string"}}, "required": ["name", "text"]}},
                ]
            }
        elif method == "tools/call":
            t_name = params.get("name")
            t_args = params.get("arguments") or {}
            if t_name == "list_notes":
                out = list_notes()
            elif t_name == "read_note":
                out = read_note(**t_args)
            elif t_name == "search_notes":
                out = search_notes(**t_args)
            elif t_name == "write_note":
                out = write_note(**t_args)
            else:
                out = {"ok": False, "error": f"Unknown tool: {t_name}"}
            result = {
                "content": [{"type": "text", "text": json.dumps(out)}],
                "structuredContent": out,
                "isError": not out.get("ok", True)
            }
        else:
            result = {}

        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if HAS_OFFICIAL_MCP:
        mcp.run(transport="stdio")
    else:
        run_stdio_fallback()
