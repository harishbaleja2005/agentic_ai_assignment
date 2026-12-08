import datetime
import json
import os
import subprocess
import sys
from boutique_server import init_catalog, ORDERS_CSV


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "boutique_server.py")
CLIENT_LOG_JSON = os.path.join(BASE_DIR, "boutique_client_log.json")


class BoutiqueMCPClient:
    def __init__(self, server_script: str = SERVER_SCRIPT):
        self.server_script = server_script
        self.proc = None
        self._id = 1
        self.log = []

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.server_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        # Handshake
        self._raw_rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "BoutiqueMCPClient", "version": "1.0"}
        }, record=False)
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

    def _raw_rpc(self, method: str, params: dict = None, record: bool = True) -> dict:
        req_id = self._id
        self._id += 1
        request_obj = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            request_obj["params"] = params

        self.proc.stdin.write(json.dumps(request_obj) + "\n")
        self.proc.stdin.flush()
        response_obj = json.loads(self.proc.stdout.readline().strip())

        if record:
            self.log.append({
                "call_number": len(self.log) + 1,
                "request": request_obj,
                "response": response_obj
            })
        return response_obj.get("result", response_obj)

    def read_catalog(self):
        return self._raw_rpc("resources/read", {"uri": "boutique://catalog"})

    def call_tool(self, name: str, arguments: dict):
        res = self._raw_rpc("tools/call", {"name": name, "arguments": arguments})
        return res.get("structuredContent", res)


def run_10_client_calls():
    # Reset catalog and orders for deterministic 10-call benchmark
    init_catalog()
    if os.path.exists(ORDERS_CSV):
        os.remove(ORDERS_CSV)

    today_str = datetime.date.today().isoformat()

    with BoutiqueMCPClient(SERVER_SCRIPT) as client:
        # 1. Read resource boutique://catalog
        client.read_catalog()
        # 2. Valid price quote: Kurti x 2
        client.call_tool("price_with_gst", {"item": "Kurti", "qty": 2})
        # 3. Valid price quote: Sherwani x 1
        client.call_tool("price_with_gst", {"item": "Sherwani", "qty": 1})
        # 4. Valid order: Meera orders 2 Kurtis
        client.call_tool("place_order", {"customer": "Meera", "item": "Kurti", "qty": 2})
        # 5. Valid order: Aarav orders 1 Nehru Jacket
        client.call_tool("place_order", {"customer": "Aarav", "item": "Nehru Jacket", "qty": 1})
        # 6. Valid order: Priya orders 3 Saree Blouses
        client.call_tool("place_order", {"customer": "Priya", "item": "Saree Blouse", "qty": 3})
        # 7. INVALID CALL 1: Unknown item
        client.call_tool("price_with_gst", {"item": "Diamond Crown", "qty": 1})
        # 8. INVALID CALL 2: Quantity 0
        client.call_tool("place_order", {"customer": "Rohan", "item": "Cotton Shirt", "qty": 0})
        # 9. INVALID CALL 3: Quantity above stock (e.g., 999 units)
        client.call_tool("place_order", {"customer": "Kavya", "item": "Lehenga Skirt", "qty": 999})
        # 10. Valid daily_summary for today
        client.call_tool("daily_summary", {"order_date": today_str})

        with open(CLIENT_LOG_JSON, "w", encoding="utf-8") as f:
            json.dump(client.log, f, indent=2)

        print(f"Saved '{CLIENT_LOG_JSON}' with {len(client.log)} recorded MCP calls.")
        for entry in client.log:
            req = entry["request"]
            res = entry["response"].get("result", {})
            struct = res.get("structuredContent", {"resource_loaded": "boutique://catalog"})
            print(f"  Call {entry['call_number']:02d} [{req['method']}]: {struct}")


if __name__ == "__main__":
    run_10_client_calls()
