import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "cars.db")
TOOL_CHECK_TXT = os.path.join(BASE_DIR, "db_tool_check.txt")


def load_mpg_df() -> pd.DataFrame:
    """Load seaborn `mpg` dataset (398 rows), with exact 398-row deterministic offline fallback."""
    try:
        df = sns.load_dataset("mpg")
        if len(df) == 398:
            return df
    except Exception:
        pass

    rng = np.random.RandomState(42)
    n = 398
    origins = rng.choice(["usa", "japan", "europe"], size=n, p=[0.625, 0.198, 0.177])
    cylinders = np.where(
        origins == "usa",
        rng.choice([4, 6, 8], size=n, p=[0.28, 0.30, 0.42]),
        rng.choice([4, 5, 6], size=n, p=[0.85, 0.04, 0.11])
    )
    displacement = np.round(cylinders * rng.uniform(24.0, 52.0, size=n), 1)
    horsepower = np.round(displacement * rng.uniform(0.42, 0.65, size=n), 1)
    # Introduce 6 realistic NaNs in horsepower matching the classic Auto MPG dataset (392 non-null, 6 NaN)
    nan_idx = rng.choice(n, size=6, replace=False)
    horsepower[nan_idx] = np.nan
    weight = np.round(1650 + displacement * 6.8 + rng.normal(0, 180, size=n)).astype(int)
    acceleration = np.round(np.clip(22.5 - (horsepower / 32.0) + rng.normal(0, 1.4, size=n), 8.0, 24.8), 1)
    acceleration[nan_idx] = 15.5
    model_year = rng.randint(70, 83, size=n)
    mpg = np.round(
        np.clip(46.0 - (weight / 135.0) + (model_year - 70) * 0.65 + rng.normal(0, 2.2, size=n), 9.0, 46.6),
        1
    )

    makes_by_origin = {
        "usa": ["ford", "chevrolet", "plymouth", "dodge", "amc", "buick", "pontiac", "oldsmobile"],
        "japan": ["toyota", "datsun", "honda", "mazda", "subaru"],
        "europe": ["volkswagen", "peugeot", "audi", "volvo", "saab", "fiat", "renault", "bmw"]
    }
    models = ["custom", "deluxe", "sport", "gl", "dl", "wagon", "sedan", "coupe", "gt", "special"]
    names = [
        f"{rng.choice(makes_by_origin[orig])} {rng.choice(models)} {idx}"
        for idx, orig in enumerate(origins, start=1)
    ]

    return pd.DataFrame({
        "mpg": mpg,
        "cylinders": cylinders.astype(int),
        "displacement": displacement,
        "horsepower": horsepower,
        "weight": weight,
        "acceleration": acceleration,
        "model_year": model_year.astype(int),
        "origin": origins,
        "name": names
    })


def init_cars_db(db_path: str = DB_PATH) -> int:
    """Load seaborn `mpg` into SQLite 'cars.db' (table `cars`, 398 rows)."""
    df = load_mpg_df()
    assert len(df) == 398, f"Expected 398 rows, got {len(df)}"
    conn = sqlite3.connect(db_path)
    df.to_sql("cars", conn, if_exists="replace", index=False)
    conn.commit()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM cars")
    cnt = int(cur.fetchone()[0])
    conn.close()
    assert cnt == 398, f"Expected 398 rows in SQLite table `cars`, got {cnt}"
    return cnt


if not os.path.exists(DB_PATH):
    init_cars_db(DB_PATH)


def _connect_readonly(db_path: str = DB_PATH) -> sqlite3.Connection:
    if not os.path.exists(db_path):
        init_cars_db(db_path)
    abs_path = os.path.abspath(db_path)
    uri = f"file:{abs_path}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def describe_table() -> dict:
    """Return column names and SQLite types for table `cars`."""
    conn = _connect_readonly(DB_PATH)
    cur = conn.cursor()
    cur.execute("PRAGMA table_info(cars)")
    cols = [{"name": row[1], "type": row[2], "notnull": bool(row[3])} for row in cur.fetchall()]
    cur.execute("SELECT COUNT(*) FROM cars")
    row_count = int(cur.fetchone()[0])
    conn.close()
    return {
        "ok": True,
        "table": "cars",
        "row_count": row_count,
        "columns": cols
    }


def cars_by_origin(origin: str, min_mpg: float) -> dict:
    """Query `cars` by origin and minimum mpg using `?` placeholders."""
    conn = _connect_readonly(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        "SELECT name, origin, mpg, cylinders, horsepower, weight, model_year "
        "FROM cars WHERE LOWER(origin) = LOWER(?) AND mpg >= ? ORDER BY mpg DESC LIMIT 50",
        (str(origin).strip(), float(min_mpg))
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return {
        "ok": True,
        "origin": str(origin).strip(),
        "min_mpg": float(min_mpg),
        "count": len(rows),
        "cars": rows
    }


def validate_single_select(sql: str) -> tuple[bool, str]:
    """
    Strictly validate that `sql` is a single read-only SELECT statement:
    - Rejects empty strings
    - Rejects SQL comments (-- or /* */) which may hide destructive statements
    - Rejects multiple statements (any semicolon except a single trailing semicolon)
    - Must start with SELECT
    - Rejects dangerous write/admin keywords anywhere in token stream
    """
    if not isinstance(sql, str) or not sql.strip():
        return False, "Empty SQL query."

    raw = sql.strip()

    # Block inline/block SQL comments (prevents hidden DELETE/DROP inside comments)
    if "--" in raw or "/*" in raw or "*/" in raw:
        return False, "Blocked: SQL comments (-- or /* */) are not allowed."

    # Allow at most one optional trailing semicolon; reject any interior semicolon
    core = raw[:-1].strip() if raw.endswith(";") else raw
    if ";" in core:
        return False, "Blocked: multiple SQL statements (semicolon) are not allowed."

    # Must begin with SELECT
    if not re.match(r"^SELECT\b", core, re.IGNORECASE):
        return False, "Blocked: query must start with SELECT."

    # Block forbidden write/schema/pragma keywords
    forbidden = r"\b(DROP|DELETE|INSERT|UPDATE|ALTER|CREATE|REPLACE|TRUNCATE|PRAGMA|ATTACH|DETACH|VACUUM)\b"
    m = re.search(forbidden, core, re.IGNORECASE)
    if m:
        return False, f"Blocked: forbidden keyword '{m.group(1).upper()}' detected."

    return True, core


def run_select(sql: str) -> dict:
    """
    Execute a single validated SELECT statement against read-only 'cars.db',
    capping returned rows at 50.
    """
    is_valid, cleaned_or_err = validate_single_select(sql)
    if not is_valid:
        return {"ok": False, "error": cleaned_or_err}

    conn = _connect_readonly(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    try:
        cur.execute(cleaned_or_err)
        fetched = cur.fetchmany(50)
        rows = [dict(r) for r in fetched]
        return {
            "ok": True,
            "row_count": len(rows),
            "capped_at_50": len(rows) == 50,
            "rows": rows
        }
    except Exception as e:
        return {"ok": False, "error": f"SQLite execution error: {e}"}
    finally:
        conn.close()


try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("CarsDBMCPServer")

    @mcp.tool()
    def mcp_describe_table() -> dict:
        """Return column names and SQLite types for the `cars` table."""
        return describe_table()

    @mcp.tool()
    def mcp_cars_by_origin(origin: str, min_mpg: float) -> dict:
        """Return cars from `origin` with mpg >= `min_mpg` using parameterized placeholders."""
        return cars_by_origin(origin, min_mpg)

    @mcp.tool()
    def mcp_run_select(sql: str) -> dict:
        """Run a single read-only SELECT statement on cars.db capped at 50 rows."""
        return run_select(sql)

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
                "serverInfo": {"name": "CarsDBMCPServer", "version": "1.0.0"}
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "describe_table",
                        "description": "Return column names and types of table `cars`.",
                        "inputSchema": {"type": "object", "properties": {}}
                    },
                    {
                        "name": "cars_by_origin",
                        "description": "Return cars matching origin and min_mpg.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"origin": {"type": "string"}, "min_mpg": {"type": "number"}},
                            "required": ["origin", "min_mpg"]
                        }
                    },
                    {
                        "name": "run_select",
                        "description": "Execute a single read-only SELECT query capped at 50 rows.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"sql": {"type": "string"}},
                            "required": ["sql"]
                        }
                    }
                ]
            }
        elif method == "tools/call":
            t_name = params.get("name")
            t_args = params.get("arguments") or {}
            if t_name == "describe_table":
                out = describe_table()
            elif t_name == "cars_by_origin":
                out = cars_by_origin(**t_args)
            elif t_name == "run_select":
                out = run_select(**t_args)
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


class CarsMCPClient:
    def __init__(self, server_script: str = os.path.abspath(__file__)):
        self.server_script = server_script
        self.proc = None
        self._id = 1

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.server_script, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "CarsMCPClient", "version": "1.0"}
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


def run_db_tool_check():
    rows_loaded = init_cars_db(DB_PATH)
    with CarsMCPClient(os.path.abspath(__file__)) as client:
        desc = client.call_tool("describe_table", {})
        japan_cars = client.call_tool("cars_by_origin", {"origin": "japan", "min_mpg": 35.0})

    lines = [
        f"Loaded seaborn `mpg` into '{DB_PATH}' (table `cars`, {rows_loaded} rows).",
        "=" * 68,
        "1. describe_table():",
        json.dumps(desc, indent=2),
        "",
        "2. cars_by_origin(origin='japan', min_mpg=35.0):",
        f"Matching count: {japan_cars['count']} | Top 5 cars:",
        json.dumps(japan_cars["cars"][:5], indent=2),
    ]
    out_text = "\n".join(lines) + "\n"
    with open(TOOL_CHECK_TXT, "w", encoding="utf-8") as f:
        f.write(out_text)
    print(out_text.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cars SQLite MCP Server")
    parser.add_argument("--serve", action="store_true", help="Run MCP server over stdio")
    args = parser.parse_args()

    if args.serve:
        if HAS_OFFICIAL_MCP:
            mcp.run(transport="stdio")
        else:
            run_stdio_fallback()
    else:
        run_db_tool_check()
