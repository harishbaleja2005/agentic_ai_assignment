import base64
import json
import os
import sys
import requests


GITHUB_API_BASE = "https://api.github.com"
DEFAULT_OWNER = os.environ.get("GITHUB_OWNER", "your-github-username")
DEFAULT_REPO = os.environ.get("GITHUB_REPO", "mcp_github_sandbox")

# Realistic fallback state representing 'mcp_github_sandbox' (README + 3 small files)
# used only when GITHUB_TOKEN is unset or external network access is unavailable.
_MOCK_REPO_FILES = {
    "README.md": (
        "# mcp_github_sandbox\n\n"
        "A lightweight sandbox repository for testing Model Context Protocol (MCP) GitHub tools.\n\n"
        "## Structure\n"
        "- `calculator.py`: Basic arithmetic helpers.\n"
        "- `validator.py`: Input validation utilities.\n"
        "- `config.json`: Default service settings.\n"
    ),
    "calculator.py": (
        "def add(a: float, b: float) -> float:\n"
        "    return a + b\n\n"
        "def divide(a: float, b: float) -> float:\n"
        "    # TODO: Handle division by zero gracefully\n"
        "    return a / b\n"
    ),
    "validator.py": (
        "def is_valid_email(email: str) -> bool:\n"
        "    # TODO: Use stricter regex validation\n"
        "    return '@' in email and '.' in email\n"
    ),
    "config.json": (
        '{\n  "app_name": "mcp_github_sandbox",\n  "version": "0.1.0",\n  "debug": true\n}\n'
    ),
}

_MOCK_ISSUES = [
    {
        "number": 1,
        "title": "Initial repository setup",
        "body": "Set up README and baseline utility scripts for MCP testing.",
        "state": "open",
        "html_url": f"https://github.com/{DEFAULT_OWNER}/{DEFAULT_REPO}/issues/1"
    }
]


def _get_github_config():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    owner = os.environ.get("GITHUB_OWNER", DEFAULT_OWNER).strip()
    repo = os.environ.get("GITHUB_REPO", DEFAULT_REPO).strip()
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return token, owner, repo, headers


def list_repo_files(path: str = "") -> dict:
    """List files in `mcp_github_sandbox` at `path` via GitHub Contents REST API."""
    token, owner, repo, headers = _get_github_config()
    clean_path = path.strip("/")
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{clean_path}" if clean_path else f"{GITHUB_API_BASE}/repos/{owner}/{repo}/contents"

    if token:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            items = resp.json()
            if isinstance(items, dict):
                items = [items]
            files = [
                {"name": it["name"], "path": it["path"], "type": it["type"], "size": it.get("size", 0)}
                for it in items
            ]
            return {"ok": True, "repo": f"{owner}/{repo}", "path": clean_path or "/", "files": files}
        except Exception as e:
            return {"ok": False, "error": f"GitHub API error in list_repo_files: {e}"}

    # Offline sandbox fallback
    files = []
    for fpath, content in _MOCK_REPO_FILES.items():
        if not clean_path or fpath.startswith(clean_path):
            files.append({
                "name": os.path.basename(fpath),
                "path": fpath,
                "type": "file",
                "size": len(content.encode("utf-8"))
            })
    return {
        "ok": True,
        "repo": f"{owner}/{repo}",
        "path": clean_path or "/",
        "mode": "offline_mock_no_token",
        "files": files
    }


def read_repo_file(path: str) -> dict:
    """Read and decode a file from `mcp_github_sandbox` via GitHub Contents REST API."""
    token, owner, repo, headers = _get_github_config()
    clean_path = path.strip("/")
    if not clean_path:
        return {"ok": False, "error": "File path must not be empty."}

    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/contents/{clean_path}"
    if token:
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            encoded = data.get("content", "")
            decoded = base64.b64decode(encoded).decode("utf-8", errors="replace")
            return {
                "ok": True,
                "repo": f"{owner}/{repo}",
                "path": data.get("path", clean_path),
                "sha": data.get("sha", ""),
                "content": decoded
            }
        except Exception as e:
            return {"ok": False, "error": f"GitHub API error in read_repo_file: {e}"}

    # Offline sandbox fallback
    if clean_path not in _MOCK_REPO_FILES:
        return {"ok": False, "error": f"File '{clean_path}' not found in repository."}
    return {
        "ok": True,
        "repo": f"{owner}/{repo}",
        "path": clean_path,
        "mode": "offline_mock_no_token",
        "content": _MOCK_REPO_FILES[clean_path]
    }


def list_open_issues() -> dict:
    """List open issues in `mcp_github_sandbox` via GitHub Issues REST API."""
    token, owner, repo, headers = _get_github_config()
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues"

    if token:
        try:
            resp = requests.get(url, headers=headers, params={"state": "open"}, timeout=10)
            resp.raise_for_status()
            raw_issues = resp.json()
            issues = [
                {
                    "number": it["number"],
                    "title": it["title"],
                    "body": it.get("body", ""),
                    "state": it["state"],
                    "html_url": it["html_url"]
                }
                for it in raw_issues if "pull_request" not in it
            ]
            return {"ok": True, "repo": f"{owner}/{repo}", "count": len(issues), "issues": issues}
        except Exception as e:
            return {"ok": False, "error": f"GitHub API error in list_open_issues: {e}"}

    open_list = [iss for iss in _MOCK_ISSUES if iss["state"] == "open"]
    return {
        "ok": True,
        "repo": f"{owner}/{repo}",
        "mode": "offline_mock_no_token",
        "count": len(open_list),
        "issues": open_list
    }


def create_issue(title: str, body: str, confirm: bool = False) -> dict:
    """
    Create a GitHub issue in `mcp_github_sandbox`:
    - When `confirm` is False, returns a preview only without posting.
    - When `confirm` is True, sends `POST /repos/{owner}/{repo}/issues` with JSON {title, body}.
    """
    token, owner, repo, headers = _get_github_config()
    if not title or not str(title).strip():
        return {"ok": False, "error": "Issue title must be non-empty."}

    if not confirm:
        return {
            "ok": True,
            "preview_only": True,
            "message": "Preview mode (confirm=False). Set confirm=True to post this issue to GitHub.",
            "target_repo": f"{owner}/{repo}",
            "draft": {"title": str(title).strip(), "body": str(body).strip()}
        }

    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/issues"
    payload = {"title": str(title).strip(), "body": str(body).strip()}

    if token:
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=10)
            resp.raise_for_status()
            created = resp.json()
            return {
                "ok": True,
                "preview_only": False,
                "number": created["number"],
                "title": created["title"],
                "html_url": created["html_url"]
            }
        except Exception as e:
            return {"ok": False, "error": f"GitHub API error in create_issue: {e}"}

    # Offline sandbox fallback
    next_num = max((i["number"] for i in _MOCK_ISSUES), default=0) + 1
    html_url = f"https://github.com/{owner}/{repo}/issues/{next_num}"
    new_issue = {
        "number": next_num,
        "title": payload["title"],
        "body": payload["body"],
        "state": "open",
        "html_url": html_url
    }
    _MOCK_ISSUES.append(new_issue)
    return {
        "ok": True,
        "preview_only": False,
        "mode": "offline_mock_no_token",
        "number": next_num,
        "title": new_issue["title"],
        "html_url": html_url
    }


try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("GitHubSandboxMCPServer")

    @mcp.tool()
    def mcp_list_repo_files(path: str = "") -> dict:
        """List files in the GitHub sandbox repository at `path`."""
        return list_repo_files(path)

    @mcp.tool()
    def mcp_read_repo_file(path: str) -> dict:
        """Read a file from the GitHub sandbox repository at `path`."""
        return read_repo_file(path)

    @mcp.tool()
    def mcp_list_open_issues() -> dict:
        """List open issues in the GitHub sandbox repository."""
        return list_open_issues()

    @mcp.tool()
    def mcp_create_issue(title: str, body: str, confirm: bool = False) -> dict:
        """Preview (confirm=False) or create (confirm=True) a GitHub issue in the sandbox repo."""
        return create_issue(title, body, confirm)

    HAS_OFFICIAL_MCP = True
except ImportError:
    HAS_OFFICIAL_MCP = False


def run_stdio_fallback():
    """JSON-RPC 2.0 stdio transport server."""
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
                "serverInfo": {"name": "GitHubSandboxMCPServer", "version": "1.0.0"}
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "list_repo_files",
                        "description": "List files in the GitHub sandbox repository at path.",
                        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}}
                    },
                    {
                        "name": "read_repo_file",
                        "description": "Read a file from the GitHub sandbox repository at path.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"path": {"type": "string"}},
                            "required": ["path"]
                        }
                    },
                    {
                        "name": "list_open_issues",
                        "description": "List open issues in the GitHub sandbox repository.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "create_issue",
                        "description": "Preview (confirm=False) or create (confirm=True) a GitHub issue.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "title": {"type": "string"},
                                "body": {"type": "string"},
                                "confirm": {"type": "boolean"}
                            },
                            "required": ["title", "body", "confirm"]
                        }
                    }
                ]
            }
        elif method == "tools/call":
            t_name = params.get("name")
            t_args = params.get("arguments") or {}
            if t_name == "list_repo_files":
                out = list_repo_files(**t_args)
            elif t_name == "read_repo_file":
                out = read_repo_file(**t_args)
            elif t_name == "list_open_issues":
                out = list_open_issues()
            elif t_name == "create_issue":
                out = create_issue(**t_args)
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
