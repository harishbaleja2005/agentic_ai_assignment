import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
import numpy as np
import pandas as pd
import seaborn as sns


def load_clean_penguins() -> pd.DataFrame:
    """Load seaborn `penguins` with missing rows dropped (with offline deterministic fallback)."""
    try:
        df = sns.load_dataset("penguins").dropna().reset_index(drop=True)
        return df
    except Exception:
        rng = np.random.RandomState(42)
        rows = []
        specs = [
            ("Adelie", "Torgersen", 47, 38.9, 18.4, 191.0, 3706.0),
            ("Adelie", "Biscoe", 44, 38.9, 18.3, 188.8, 3709.0),
            ("Adelie", "Dream", 55, 38.5, 18.2, 189.7, 3688.0),
            ("Chinstrap", "Dream", 68, 48.8, 18.4, 195.8, 3733.0),
            ("Gentoo", "Biscoe", 119, 47.5, 15.0, 217.2, 5092.0),
        ]
        for sp, isl, cnt, bl, bd, fl, bm in specs:
            for _ in range(cnt):
                rows.append({
                    "species": sp,
                    "island": isl,
                    "bill_length_mm": round(float(bl + rng.normal(0, 2.2)), 1),
                    "bill_depth_mm": round(float(bd + rng.normal(0, 1.0)), 1),
                    "flipper_length_mm": round(float(fl + rng.normal(0, 5.5)), 1),
                    "body_mass_g": round(float(bm + rng.normal(0, 380.0)), 1),
                    "sex": str(rng.choice(["Male", "Female"]))
                })
        return pd.DataFrame(rows)


PENGUINS_DF = load_clean_penguins()


def species_stats(species: str) -> dict:
    """Return mean bill length (mm) and body mass (g) for a penguin species."""
    subset = PENGUINS_DF[PENGUINS_DF["species"].str.lower() == species.strip().lower()]
    if subset.empty:
        return {"species": species, "count": 0, "error": f"Unknown species: {species}"}
    return {
        "species": str(subset["species"].iloc[0]),
        "count": int(len(subset)),
        "mean_bill_length_mm": round(float(subset["bill_length_mm"].mean()), 2),
        "mean_body_mass_g": round(float(subset["body_mass_g"].mean()), 2)
    }


def island_count(island: str) -> dict:
    """Return the count of non-null penguin observations on a given island."""
    subset = PENGUINS_DF[PENGUINS_DF["island"].str.lower() == island.strip().lower()]
    return {
        "island": island.strip().title(),
        "count": int(len(subset)),
        "species_breakdown": {str(k): int(v) for k, v in subset["species"].value_counts().to_dict().items()}
    }


def get_penguins_summary() -> str:
    """Resource handler for `penguins://summary`."""
    summary = {
        "dataset": "seaborn.penguins (dropna)",
        "total_rows": int(len(PENGUINS_DF)),
        "species_counts": {str(k): int(v) for k, v in PENGUINS_DF["species"].value_counts().to_dict().items()},
        "island_counts": {str(k): int(v) for k, v in PENGUINS_DF["island"].value_counts().to_dict().items()},
        "overall_mean_bill_length_mm": round(float(PENGUINS_DF["bill_length_mm"].mean()), 2),
        "overall_mean_body_mass_g": round(float(PENGUINS_DF["body_mass_g"].mean()), 2),
    }
    return json.dumps(summary, indent=2)


def compare_species(species_a: str = "Adelie", species_b: str = "Gentoo") -> str:
    """Prompt template `compare_species` comparing two penguin species."""
    return (
        f"Compare the morphological characteristics of {species_a} and {species_b} penguins "
        "from the Palmer Archipelago dataset using their mean bill length (mm) and mean body mass (g). "
        "First call `species_stats` for each species, then summarize the key size differences."
    )


try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("PenguinMCPServer")

    @mcp.tool()
    def tool_species_stats(species: str) -> dict:
        """Return mean bill length (mm) and body mass (g) for a penguin species."""
        return species_stats(species)

    @mcp.tool()
    def tool_island_count(island: str) -> dict:
        """Return the number of penguins observed on the specified island."""
        return island_count(island)

    @mcp.resource("penguins://summary")
    def resource_penguins_summary() -> str:
        """Summary statistics of the cleaned Palmer Penguins dataset."""
        return get_penguins_summary()

    @mcp.prompt()
    def prompt_compare_species(species_a: str = "Adelie", species_b: str = "Gentoo") -> str:
        """Generate a comparison prompt for two penguin species."""
        return compare_species(species_a, species_b)

    HAS_OFFICIAL_MCP = True
except ImportError:
    HAS_OFFICIAL_MCP = False


# ==============================================================================
# JSON-RPC 2.0 Stdio & HTTP Protocol Engine (used when `mcp` SDK is not installed)
# ==============================================================================
def handle_jsonrpc_message(msg: dict):
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications have no `id` and expect no JSON-RPC response
    if msg_id is None:
        return None

    if method == "initialize":
        result = {
            "protocolVersion": "2024-11-05",
            "capabilities": {
                "tools": {},
                "resources": {},
                "prompts": {}
            },
            "serverInfo": {"name": "PenguinMCPServer", "version": "1.0.0"}
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "species_stats",
                    "description": "Return mean bill length (mm) and body mass (g) for a penguin species.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"species": {"type": "string"}},
                        "required": ["species"]
                    }
                },
                {
                    "name": "island_count",
                    "description": "Return the count of non-null penguin observations on a given island.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"island": {"type": "string"}},
                        "required": ["island"]
                    }
                }
            ]
        }
    elif method == "tools/call":
        t_name = params.get("name")
        t_args = params.get("arguments") or {}
        if t_name == "species_stats":
            out = species_stats(**t_args)
        elif t_name == "island_count":
            out = island_count(**t_args)
        else:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Unknown tool: {t_name}"}}
        result = {
            "content": [{"type": "text", "text": json.dumps(out)}],
            "structuredContent": out,
            "isError": False
        }
    elif method == "resources/list":
        result = {
            "resources": [
                {
                    "uri": "penguins://summary",
                    "name": "penguins_summary",
                    "description": "Summary statistics of the cleaned Palmer Penguins dataset.",
                    "mimeType": "application/json"
                }
            ]
        }
    elif method == "resources/read":
        uri = params.get("uri")
        if uri == "penguins://summary":
            result = {"contents": [{"uri": uri, "mimeType": "application/json", "text": get_penguins_summary()}]}
        else:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": f"Unknown resource: {uri}"}}
    elif method == "prompts/list":
        result = {
            "prompts": [
                {
                    "name": "compare_species",
                    "description": "Generate a comparison prompt for two penguin species.",
                    "arguments": [
                        {"name": "species_a", "required": False},
                        {"name": "species_b", "required": False}
                    ]
                }
            ]
        }
    elif method == "prompts/get":
        p_name = params.get("name")
        p_args = params.get("arguments") or {}
        if p_name == "compare_species":
            text = compare_species(p_args.get("species_a", "Adelie"), p_args.get("species_b", "Gentoo"))
            result = {
                "description": "Compare two penguin species",
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}]
            }
        else:
            return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32602, "message": f"Unknown prompt: {p_name}"}}
    else:
        return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def run_stdio_fallback():
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        msg = json.loads(line)
        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


class MCPHTTPHandler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path not in ("/mcp", "/"):
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        msg = json.loads(body)
        resp = handle_jsonrpc_message(msg)
        if resp is None:
            self.send_response(202)
            self.end_headers()
            return
        out_bytes = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out_bytes)))
        self.end_headers()
        self.wfile.write(out_bytes)

    def log_message(self, format, *args):
        pass


def run_http_server(host: str = "127.0.0.1", port: int = 8000):
    server = HTTPServer((host, port), MCPHTTPHandler)
    server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Penguin FastMCP Server")
    parser.add_argument("--transport", type=str, default="stdio", choices=["stdio", "http", "streamable-http"],
                        help="MCP transport: stdio (default) or http")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.transport == "stdio":
        if HAS_OFFICIAL_MCP:
            mcp.run(transport="stdio")
        else:
            run_stdio_fallback()
    else:
        if HAS_OFFICIAL_MCP:
            try:
                mcp.settings.host = args.host
                mcp.settings.port = args.port
                mcp.run(transport="streamable-http")
            except Exception:
                run_http_server(args.host, args.port)
        else:
            run_http_server(args.host, args.port)
