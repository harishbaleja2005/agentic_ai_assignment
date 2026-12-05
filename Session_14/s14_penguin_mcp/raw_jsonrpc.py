import json
import os
import subprocess
import sys


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "penguin_server.py")
TRANSCRIPT_TXT = os.path.join(BASE_DIR, "jsonrpc_transcript.txt")


def run_raw_jsonrpc_session():
    proc = subprocess.Popen(
        [sys.executable, SERVER_SCRIPT, "--transport", "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    transcript_lines = []

    messages = [
        # 1. initialize request (has id=1)
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "RawJSONRPCClient", "version": "1.0.0"}
            }
        },
        # 2. notifications/initialized notification (NO id)
        {
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        },
        # 3. tools/list request (has id=2)
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list"
        },
        # 4. tools/call for species_stats with 'Gentoo' (has id=3)
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "species_stats",
                "arguments": {"species": "Gentoo"}
            }
        }
    ]

    try:
        for msg in messages:
            req_line = json.dumps(msg)
            transcript_lines.append(f"--> REQUEST : {req_line}")
            proc.stdin.write(req_line + "\n")
            proc.stdin.flush()

            # Notifications have no `id` and produce no response line
            if "id" in msg:
                resp_line = proc.stdout.readline().strip()
                transcript_lines.append(f"<-- RESPONSE: {resp_line}")
            else:
                transcript_lines.append("<-- (Notification sent; no response expected)")
    finally:
        proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=3)

    output_text = "\n".join(transcript_lines) + "\n"
    with open(TRANSCRIPT_TXT, "w", encoding="utf-8") as f:
        f.write(output_text)

    print(output_text.strip())


if __name__ == "__main__":
    run_raw_jsonrpc_session()
