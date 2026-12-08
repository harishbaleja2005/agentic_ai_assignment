import json
import os
import subprocess
import sys


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "github_server.py")
READ_CHECK_JSON = os.path.join(BASE_DIR, "github_read_check.json")
ISSUE_RESULTS_JSON = os.path.join(BASE_DIR, "issue_results.json")


class GitHubMCPClient:
    def __init__(self, server_script: str = SERVER_SCRIPT):
        self.server_script = server_script
        self.proc = None
        self._id = 1

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "GitHubMCPClient", "version": "1.0"}
        })
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.proc:
            try:
                self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                pass

    def _rpc(self, method: str, params: dict = None) -> dict:
        req_id = self._id
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline().strip()).get("result", {})

    def call_tool(self, name: str, arguments: dict) -> dict:
        res = self._rpc("tools/call", {"name": name, "arguments": arguments})
        return res.get("structuredContent", res)


def run_client_checks():
    with GitHubMCPClient(SERVER_SCRIPT) as client:
        # Task 1: Read checks
        files_res = client.call_tool("list_repo_files", {"path": ""})
        readme_res = client.call_tool("read_repo_file", {"path": "README.md"})
        issues_res = client.call_tool("list_open_issues", {})

        read_check_data = {
            "list_repo_files": files_res,
            "read_repo_file_README": readme_res,
            "list_open_issues": issues_res
        }
        with open(READ_CHECK_JSON, "w", encoding="utf-8") as f:
            json.dump(read_check_data, f, indent=2)
        print(f"Saved '{READ_CHECK_JSON}'.")

        # Task 2: Preview first (confirm=False), then create 2 issues (confirm=True)
        preview_1 = client.call_tool("create_issue", {
            "title": "Add ZeroDivisionError guard in calculator.py",
            "body": "Update `divide(a, b)` in `calculator.py` to raise a descriptive ValueError when `b == 0`.",
            "confirm": False
        })
        assert preview_1.get("preview_only") is True

        created_1 = client.call_tool("create_issue", {
            "title": "Add ZeroDivisionError guard in calculator.py",
            "body": "Update `divide(a, b)` in `calculator.py` to raise a descriptive ValueError when `b == 0`.",
            "confirm": True
        })
        created_2 = client.call_tool("create_issue", {
            "title": "Strengthen email regex in validator.py",
            "body": "Replace the basic `'@' in email` check in `validator.py` with RFC-compliant pattern validation and unit tests.",
            "confirm": True
        })

        issue_results = {
            "preview_sample": preview_1,
            "created_issues": [
                {
                    "number": created_1.get("number"),
                    "title": created_1.get("title"),
                    "url": created_1.get("html_url")
                },
                {
                    "number": created_2.get("number"),
                    "title": created_2.get("title"),
                    "url": created_2.get("html_url")
                }
            ]
        }
        with open(ISSUE_RESULTS_JSON, "w", encoding="utf-8") as f:
            json.dump(issue_results, f, indent=2)
        print(f"Saved '{ISSUE_RESULTS_JSON}':")
        print(json.dumps(issue_results["created_issues"], indent=2))


if __name__ == "__main__":
    run_client_checks()
