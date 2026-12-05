import argparse
import json
import os
import subprocess
import sys
import pandas as pd
import seaborn as sns


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL_CHECK_TXT = os.path.join(BASE_DIR, "flights_tool_check.txt")

# Exact classic Box & Jenkins (1976) airline passenger dataset (1949-1960, 144 rows)
# used as deterministic offline fallback if seaborn cannot reach GitHub in an offline sandbox.
BOX_JENKINS_FLIGHTS = {
    1949: [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118],
    1950: [115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140],
    1951: [145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166],
    1952: [171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194],
    1953: [196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201],
    1954: [204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229],
    1955: [242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278],
    1956: [284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306],
    1957: [315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336],
    1958: [340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337],
    1959: [360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405],
    1960: [417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432],
}
MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December"
]


def load_flights_df() -> pd.DataFrame:
    """Load seaborn `flights` dataset (with exact offline Box-Jenkins fallback)."""
    try:
        return sns.load_dataset("flights")
    except Exception:
        rows = []
        for yr, vals in BOX_JENKINS_FLIGHTS.items():
            for m_name, p_cnt in zip(MONTH_NAMES, vals):
                rows.append({"year": yr, "month": m_name, "passengers": p_cnt})
        return pd.DataFrame(rows)


FLIGHTS_DF = load_flights_df()


def total_passengers(year: int) -> dict:
    """Return total airline passengers for a given year (1949-1960)."""
    y = int(year)
    subset = FLIGHTS_DF[FLIGHTS_DF["year"] == y]
    if subset.empty:
        return {
            "year": y,
            "found": False,
            "error": f"Year {y} is outside dataset range (1949-1960)."
        }
    return {
        "year": y,
        "found": True,
        "total_passengers": int(subset["passengers"].sum())
    }


def busiest_month(year: int) -> dict:
    """Return the month with maximum passengers for a given year (1949-1960)."""
    y = int(year)
    subset = FLIGHTS_DF[FLIGHTS_DF["year"] == y]
    if subset.empty:
        return {
            "year": y,
            "found": False,
            "error": f"Year {y} is outside dataset range (1949-1960)."
        }
    top_row = subset.loc[subset["passengers"].idxmax()]
    return {
        "year": y,
        "found": True,
        "busiest_month": str(top_row["month"]),
        "passengers": int(top_row["passengers"])
    }


def growth_pct(year_a: int, year_b: int) -> dict:
    """Return percentage passenger growth from year_a to year_b rounded to 1 decimal place."""
    ya, yb = int(year_a), int(year_b)
    sub_a = FLIGHTS_DF[FLIGHTS_DF["year"] == ya]
    sub_b = FLIGHTS_DF[FLIGHTS_DF["year"] == yb]
    if sub_a.empty or sub_b.empty:
        missing = [str(y) for y, s in [(ya, sub_a), (yb, sub_b)] if s.empty]
        return {
            "year_a": ya,
            "year_b": yb,
            "found": False,
            "error": f"Year(s) {', '.join(missing)} outside dataset range (1949-1960)."
        }
    tot_a = float(sub_a["passengers"].sum())
    tot_b = float(sub_b["passengers"].sum())
    pct = round(((tot_b - tot_a) / tot_a) * 100.0, 1)
    return {
        "year_a": ya,
        "year_b": yb,
        "found": True,
        "total_a": int(tot_a),
        "total_b": int(tot_b),
        "growth_pct": pct
    }


try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("FlightsMCPServer")

    @mcp.tool()
    def mcp_total_passengers(year: int) -> dict:
        """Return total passengers in the given year."""
        return total_passengers(year)

    @mcp.tool()
    def mcp_busiest_month(year: int) -> dict:
        """Return the busiest month and its passenger count in the given year."""
        return busiest_month(year)

    @mcp.tool()
    def mcp_growth_pct(year_a: int, year_b: int) -> dict:
        """Return percentage passenger growth from year_a to year_b rounded to 1 decimal."""
        return growth_pct(year_a, year_b)

    HAS_OFFICIAL_MCP = True
except ImportError:
    HAS_OFFICIAL_MCP = False


def run_stdio_fallback():
    """Minimal JSON-RPC 2.0 stdio server when official `mcp` SDK is not installed."""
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
                "serverInfo": {"name": "FlightsMCPServer", "version": "1.0.0"}
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "total_passengers",
                        "description": "Return total passengers in the given year.",
                        "inputSchema": {"type": "object", "properties": {"year": {"type": "integer"}}, "required": ["year"]}
                    },
                    {
                        "name": "busiest_month",
                        "description": "Return the busiest month in the given year.",
                        "inputSchema": {"type": "object", "properties": {"year": {"type": "integer"}}, "required": ["year"]}
                    },
                    {
                        "name": "growth_pct",
                        "description": "Return percentage growth from year_a to year_b rounded to 1 decimal.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"year_a": {"type": "integer"}, "year_b": {"type": "integer"}},
                            "required": ["year_a", "year_b"]
                        }
                    }
                ]
            }
        elif method == "tools/call":
            t_name = params.get("name")
            t_args = params.get("arguments") or {}
            if t_name == "total_passengers":
                out = total_passengers(**t_args)
            elif t_name == "busiest_month":
                out = busiest_month(**t_args)
            elif t_name == "growth_pct":
                out = growth_pct(**t_args)
            else:
                out = {"error": f"Unknown tool: {t_name}"}
            result = {
                "content": [{"type": "text", "text": json.dumps(out)}],
                "structuredContent": out,
                "isError": False
            }
        else:
            result = {}

        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}) + "\n")
        sys.stdout.flush()


def run_short_client_check():
    """Short MCP stdio client calling each tool for 1955 and 1960 and saving 'flights_tool_check.txt'."""
    proc = subprocess.Popen(
        [sys.executable, os.path.abspath(__file__), "--serve"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1
    )

    def rpc(req_id, method, params=None):
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        return json.loads(proc.stdout.readline().strip())["result"]

    try:
        rpc(1, "initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "CheckClient", "version": "1.0"}})
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        proc.stdin.flush()

        calls = [
            ("total_passengers(1955)", "total_passengers", {"year": 1955}),
            ("total_passengers(1960)", "total_passengers", {"year": 1960}),
            ("busiest_month(1955)", "busiest_month", {"year": 1955}),
            ("busiest_month(1960)", "busiest_month", {"year": 1960}),
            ("growth_pct(1955, 1960)", "growth_pct", {"year_a": 1955, "year_b": 1960}),
        ]

        lines = ["FLIGHTS MCP SERVER TOOL CHECK (1955 & 1960)", "=" * 56]
        for idx, (label, t_name, t_args) in enumerate(calls, start=2):
            res = rpc(idx, "tools/call", {"name": t_name, "arguments": t_args})
            val = res.get("structuredContent", res)
            lines.append(f"{label:24s} -> {json.dumps(val)}")
    finally:
        proc.stdin.close()
        proc.terminate()
        proc.wait(timeout=3)

    report = "\n".join(lines) + "\n"
    with open(TOOL_CHECK_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    print(report.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Flights FastMCP Server")
    parser.add_argument("--serve", action="store_true", help="Run MCP server over stdio transport")
    args = parser.parse_args()

    if args.serve:
        if HAS_OFFICIAL_MCP:
            mcp.run(transport="stdio")
        else:
            run_stdio_fallback()
    else:
        run_short_client_check()
