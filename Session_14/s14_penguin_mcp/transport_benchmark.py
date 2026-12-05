import csv
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from penguin_server import species_stats
from penguin_client import StdioMCPHostSession


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "penguin_server.py")
TIMING_CSV = os.path.join(BASE_DIR, "transport_timing.csv")


def wait_for_port(host: str, port: int, timeout: float = 10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.2):
                return True
        except OSError:
            time.sleep(0.1)
    raise RuntimeError(f"Server did not start listening on {host}:{port} within {timeout}s")


def call_http_mcp(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def benchmark_transports(n_calls: int = 20):
    results = []

    # 1. Plain Python function call
    t0 = time.perf_counter()
    for _ in range(n_calls):
        res = species_stats("Gentoo")
        assert res["species"] == "Gentoo"
    py_total = time.perf_counter() - t0
    results.append({
        "transport": "plain_python_call",
        "calls": n_calls,
        "total_seconds": round(py_total, 6),
        "avg_ms": round((py_total / n_calls) * 1000.0, 4)
    })

    # 2. MCP over stdio transport
    with StdioMCPHostSession(SERVER_SCRIPT) as stdio_sess:
        t0 = time.perf_counter()
        for _ in range(n_calls):
            out = stdio_sess.call_tool("species_stats", {"species": "Gentoo"})
            assert "Gentoo" in json.dumps(out)
        stdio_total = time.perf_counter() - t0
    results.append({
        "transport": "mcp_stdio",
        "calls": n_calls,
        "total_seconds": round(stdio_total, 6),
        "avg_ms": round((stdio_total / n_calls) * 1000.0, 4)
    })

    # 3. MCP over HTTP transport on localhost:8000 (started as separate server process)
    http_proc = subprocess.Popen(
        [sys.executable, SERVER_SCRIPT, "--transport", "http", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    try:
        wait_for_port("127.0.0.1", 8000, timeout=10.0)
        http_url = "http://127.0.0.1:8000/mcp"

        # Initialize HTTP session
        call_http_mcp(http_url, {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "HTTPBenchmarkClient", "version": "1.0.0"}
            }
        })

        t0 = time.perf_counter()
        for idx in range(2, n_calls + 2):
            out = call_http_mcp(http_url, {
                "jsonrpc": "2.0",
                "id": idx,
                "method": "tools/call",
                "params": {"name": "species_stats", "arguments": {"species": "Gentoo"}}
            })
            assert "Gentoo" in json.dumps(out)
        http_total = time.perf_counter() - t0
    finally:
        http_proc.terminate()
        http_proc.wait(timeout=3)

    results.append({
        "transport": "mcp_http_localhost_8000",
        "calls": n_calls,
        "total_seconds": round(http_total, 6),
        "avg_ms": round((http_total / n_calls) * 1000.0, 4)
    })

    with open(TIMING_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["transport", "calls", "total_seconds", "avg_ms"])
        writer.writeheader()
        writer.writerows(results)

    import pandas as pd
    print(pd.DataFrame(results).to_string(index=False))
    print(f"\nSaved '{TIMING_CSV}'.")


if __name__ == "__main__":
    benchmark_transports(n_calls=20)
