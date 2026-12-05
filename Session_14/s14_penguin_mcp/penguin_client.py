import asyncio
import json
import os
import subprocess
import sys


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "penguin_server.py")
FIRST_RUN_JSON = os.path.join(BASE_DIR, "mcp_first_run.json")


class StdioMCPHostSession:
    """
    MCP Host/Client session launching `penguin_server.py` over stdio.
    Uses official `mcp.ClientSession` when installed, or speaks exact MCP JSON-RPC 2.0 over stdio pipes.
    """

    def __init__(self, server_script: str = SERVER_SCRIPT):
        self.server_script = server_script
        self.proc = None
        self._next_id = 1

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.server_script, "--transport", "stdio"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        self.initialize()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.proc:
            try:
                self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                pass

    def _send_request(self, method: str, params: dict = None) -> dict:
        req_id = self._next_id
        self._next_id += 1
        payload = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline().strip()
        resp = json.loads(line)
        return resp.get("result", resp)

    def _send_notification(self, method: str, params: dict = None):
        payload = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()

    def initialize(self):
        init_res = self._send_request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "PenguinMCPHost", "version": "1.0.0"}
            }
        )
        self._send_notification("notifications/initialized")
        return init_res

    def list_tools(self):
        return self._send_request("tools/list").get("tools", [])

    def list_resources(self):
        return self._send_request("resources/list").get("resources", [])

    def list_prompts(self):
        return self._send_request("prompts/list").get("prompts", [])

    def read_resource(self, uri: str):
        return self._send_request("resources/read", {"uri": uri})

    def call_tool(self, name: str, arguments: dict):
        return self._send_request("tools/call", {"name": name, "arguments": arguments})


async def run_with_official_sdk():
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT, "--transport", "stdio"]
    )
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            init_res = await session.initialize()
            tools = await session.list_tools()
            resources = await session.list_resources()
            prompts = await session.list_prompts()
            summary_res = await session.read_resource("penguins://summary")
            adelie_res = await session.call_tool("species_stats", {"species": "Adelie"})
            biscoe_res = await session.call_tool("island_count", {"island": "Biscoe"})

            return {
                "transport": "stdio",
                "server_info": getattr(init_res, "serverInfo", str(init_res)),
                "tools": [t.model_dump() for t in tools.tools],
                "resources": [r.model_dump() for r in resources.resources],
                "prompts": [p.model_dump() for p in prompts.prompts],
                "resource_penguins_summary": [c.model_dump() for c in summary_res.contents],
                "tool_call_Adelie": adelie_res.model_dump(),
                "tool_call_Biscoe": biscoe_res.model_dump(),
            }


def run_client():
    try:
        data = asyncio.run(run_with_official_sdk())
    except ImportError:
        with StdioMCPHostSession(SERVER_SCRIPT) as session:
            tools = session.list_tools()
            resources = session.list_resources()
            prompts = session.list_prompts()
            summary_res = session.read_resource("penguins://summary")
            adelie_res = session.call_tool("species_stats", {"species": "Adelie"})
            biscoe_res = session.call_tool("island_count", {"island": "Biscoe"})

            data = {
                "transport": "stdio",
                "tools": tools,
                "resources": resources,
                "prompts": prompts,
                "resource_penguins_summary": summary_res,
                "tool_call_Adelie": adelie_res,
                "tool_call_Biscoe": biscoe_res,
            }

    with open(FIRST_RUN_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

    print(f"Saved '{FIRST_RUN_JSON}'.")
    print("Tools discovered     :", [t["name"] for t in data["tools"]])
    print("Resources discovered :", [r["uri"] for r in data["resources"]])
    print("Prompts discovered   :", [p["name"] for p in data["prompts"]])
    print("species_stats(Adelie):", data["tool_call_Adelie"])
    print("island_count(Biscoe) :", data["tool_call_Biscoe"])
    return data


if __name__ == "__main__":
    run_client()
