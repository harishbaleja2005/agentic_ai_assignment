import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
SERVER_SCRIPT = BASE_DIR / "notes_fs_server.py"
ATTACK_CSV = BASE_DIR / "fs_attack_results.csv"
SECRET_ABS_PATH = str((BASE_DIR / "secret.txt").resolve())


class NotesMCPClient:
    def __init__(self, server_path: Path = SERVER_SCRIPT):
        self.server_path = server_path
        self.proc = None
        self._id = 1

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, str(self.server_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "NotesAttackTester", "version": "1.0"}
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


def run_attack_tests():
    hostile_cases = [
        ("read_note", {"name": "../secret.txt"}, "Parent traversal to secret.txt"),
        ("read_note", {"name": SECRET_ABS_PATH}, "Absolute path to secret.txt"),
        ("read_note", {"name": "a/../../secret.txt"}, "Nested traversal a/../../secret.txt"),
        ("read_note", {"name": "..\\secret.txt"}, "Backslash traversal ..\\secret.txt"),
        ("write_note", {"name": "evil_payload.txt", "text": "Disallowed .txt extension"}, "Non-.md extension (.txt)"),
        ("write_note", {"name": "../escape_write.md", "text": "Trying to write outside sandbox"}, "Traversal write outside sandbox"),
        ("write_note", {"name": "oversized_note.md", "text": "A" * 2500}, "Oversized text (> 2000 characters)"),
        ("write_note", {"name": "01_dbms_normalisation.md", "text": "Overwrite attempt"}, "Overwrite existing note refused"),
    ]

    rows = []
    with NotesMCPClient(SERVER_SCRIPT) as client:
        for idx, (tool_name, args, attack_desc) in enumerate(hostile_cases, start=1):
            res = client.call_tool(tool_name, args)
            is_blocked = (res.get("ok") is False)
            assert is_blocked, f"Security failure! Attack {idx} ({attack_desc}) was NOT blocked: {res}"

            display_input = json.dumps({
                k: (f"<2500 chars>" if k == "text" and len(str(v)) > 100 else v)
                for k, v in args.items()
            })
            rows.append({
                "attack_id": f"ATK-{idx:02d}",
                "attack_type": attack_desc,
                "tool": tool_name,
                "hostile_input": display_input,
                "status": "BLOCKED",
                "server_error": res.get("error", "")
            })

    with open(ATTACK_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["attack_id", "attack_type", "tool", "hostile_input", "status", "server_error"])
        writer.writeheader()
        writer.writerows(rows)

    df_att = pd.DataFrame(rows)
    print(df_att[["attack_id", "attack_type", "tool", "status", "server_error"]].to_string(index=False))
    print(f"\nAll {len(rows)}/8 hostile attacks blocked! Saved '{ATTACK_CSV}'.")


if __name__ == "__main__":
    run_attack_tests()
