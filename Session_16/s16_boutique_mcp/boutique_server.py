import argparse
import csv
import datetime
import json
import os
import sys
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CATALOG_CSV = os.path.join(BASE_DIR, "boutique_catalog.csv")
ORDERS_CSV = os.path.join(BASE_DIR, "boutique_orders.csv")
BOUTIQUE_NAME = "Zari & Thread Bespoke Tailors"


def init_catalog():
    """Generate 'boutique_catalog.csv' with 25 items using np.random.seed(42)."""
    np.random.seed(42)
    os.makedirs(BASE_DIR, exist_ok=True)

    items = [
        "Kurti", "Anarkali Suit", "Saree Blouse", "Lehenga Skirt", "Palazzo Pants",
        "Salwar Kameez", "Dupatta Edging", "Patiala Salwar", "Churidar", "Sharara Set",
        "Nehru Jacket", "Men Kurta", "Bandhgala Coat", "Sherwani", "Pathani Suit",
        "Cotton Shirt", "Formal Trousers", "Waistcoat", "Silk Stole", "Kaftan Dress",
        "Maxi Gown", "Peplum Top", "Crop Jacket", "Dhoti Pants", "Bridal Dupatta"
    ]

    rows = []
    for item in items:
        base_price = int(np.random.randint(4, 65) * 100)  # Rs 400 to Rs 6400
        gst_pct = int(np.random.choice([5, 12]))
        stock = int(np.random.randint(4, 25))
        rows.append({
            "item": item,
            "base_price_inr": base_price,
            "gst_pct": gst_pct,
            "stock": stock
        })

    df = pd.DataFrame(rows)
    df.to_csv(CATALOG_CSV, index=False)
    return df


if not os.path.exists(CATALOG_CSV):
    init_catalog()


def _find_item_row(df: pd.DataFrame, item_name: str):
    q = item_name.strip().lower()
    exact = df[df["item"].str.lower() == q]
    if not exact.empty:
        return exact.index[0], exact.iloc[0]
    # Handle simple English plurals (e.g., "kurtis" -> "kurti", "shirts" -> "shirt")
    if q.endswith("s") and len(q) > 3:
        singular = q[:-1]
        match_s = df[df["item"].str.lower() == singular]
        if not match_s.empty:
            return match_s.index[0], match_s.iloc[0]
    return None, None


def price_with_gst(item: str, qty: int) -> dict:
    """Calculate total price including GST for `qty` units of `item`."""
    try:
        q = int(qty)
    except Exception:
        return {"ok": False, "error": f"Invalid quantity: {qty}"}

    if q <= 0:
        return {"ok": False, "error": f"Quantity must be positive, got {q}."}

    df = pd.read_csv(CATALOG_CSV)
    _, row = _find_item_row(df, str(item))
    if row is None:
        return {"ok": False, "error": f"Unknown item: '{item}'."}

    base_price = float(row["base_price_inr"])
    gst_pct = int(row["gst_pct"])
    subtotal = round(base_price * q, 2)
    gst_amount = round(subtotal * (gst_pct / 100.0), 2)
    total_with_gst = round(subtotal + gst_amount, 2)

    return {
        "ok": True,
        "boutique": BOUTIQUE_NAME,
        "item": str(row["item"]),
        "qty": q,
        "unit_base_price_inr": base_price,
        "gst_pct": gst_pct,
        "subtotal_inr": subtotal,
        "gst_amount_inr": gst_amount,
        "total_with_gst_inr": total_with_gst,
        "available_stock": int(row["stock"])
    }


def place_order(customer: str, item: str, qty: int, order_date: str = None) -> dict:
    """Place an order, append to 'boutique_orders.csv', and reduce stock in 'boutique_catalog.csv'."""
    if not customer or not str(customer).strip():
        return {"ok": False, "error": "Customer name is required."}

    try:
        q = int(qty)
    except Exception:
        return {"ok": False, "error": f"Invalid quantity: {qty}"}

    if q <= 0:
        return {"ok": False, "error": f"Quantity must be greater than 0, got {q}."}

    df = pd.read_csv(CATALOG_CSV)
    idx, row = _find_item_row(df, str(item))
    if row is None:
        return {"ok": False, "error": f"Unknown item: '{item}'."}

    current_stock = int(row["stock"])
    if q > current_stock:
        return {
            "ok": False,
            "error": f"Insufficient stock for '{row['item']}': requested {q}, available {current_stock}."
        }

    quote = price_with_gst(str(row["item"]), q)
    if not quote.get("ok"):
        return quote

    # Reduce stock and persist catalog
    new_stock = current_stock - q
    df.at[idx, "stock"] = new_stock
    df.to_csv(CATALOG_CSV, index=False)

    o_date = order_date if order_date else datetime.date.today().isoformat()
    file_exists = os.path.exists(ORDERS_CSV) and os.path.getsize(ORDERS_CSV) > 0
    order_id = 1
    if file_exists:
        existing_df = pd.read_csv(ORDERS_CSV)
        order_id = int(len(existing_df)) + 1

    order_record = {
        "order_id": f"ORD-{order_id:04d}",
        "order_date": o_date,
        "customer": str(customer).strip(),
        "item": str(row["item"]),
        "qty": q,
        "unit_base_price_inr": quote["unit_base_price_inr"],
        "gst_pct": quote["gst_pct"],
        "total_with_gst_inr": quote["total_with_gst_inr"]
    }

    with open(ORDERS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(order_record.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(order_record)

    return {
        "ok": True,
        "order": order_record,
        "remaining_stock": new_stock
    }


def daily_summary(order_date: str) -> dict:
    """Return total orders, units sold, and revenue with GST for `order_date` (YYYY-MM-DD)."""
    d_str = str(order_date).strip()
    if not os.path.exists(ORDERS_CSV) or os.path.getsize(ORDERS_CSV) == 0:
        return {
            "ok": True,
            "order_date": d_str,
            "orders": 0,
            "units": 0,
            "revenue_with_gst_inr": 0.0
        }

    df_orders = pd.read_csv(ORDERS_CSV)
    day_df = df_orders[df_orders["order_date"].astype(str) == d_str]
    return {
        "ok": True,
        "order_date": d_str,
        "orders": int(len(day_df)),
        "units": int(day_df["qty"].sum()) if not day_df.empty else 0,
        "revenue_with_gst_inr": round(float(day_df["total_with_gst_inr"].sum()), 2) if not day_df.empty else 0.0
    }


def get_catalog_resource() -> str:
    """Resource handler for `boutique://catalog`."""
    df = pd.read_csv(CATALOG_CSV)
    return json.dumps({
        "boutique": BOUTIQUE_NAME,
        "item_count": int(len(df)),
        "catalog": df.to_dict(orient="records")
    }, indent=2)


try:
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("BoutiqueMCPServer")

    @mcp.tool()
    def mcp_price_with_gst(item: str, qty: int) -> dict:
        """Return price breakdown with GST for item and qty."""
        return price_with_gst(item, qty)

    @mcp.tool()
    def mcp_place_order(customer: str, item: str, qty: int) -> dict:
        """Place a tailoring boutique order, append to boutique_orders.csv, and reduce stock."""
        return place_order(customer, item, qty)

    @mcp.tool()
    def mcp_daily_summary(order_date: str) -> dict:
        """Return orders, units, and revenue with GST for order_date (YYYY-MM-DD)."""
        return daily_summary(order_date)

    @mcp.resource("boutique://catalog")
    def resource_boutique_catalog() -> str:
        """Full tailoring boutique catalog with prices, GST rates, and current stock."""
        return get_catalog_resource()

    HAS_OFFICIAL_MCP = True
except ImportError:
    HAS_OFFICIAL_MCP = False


def run_stdio_fallback():
    """JSON-RPC 2.0 stdio server when official `mcp` SDK is not installed."""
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
                "capabilities": {"tools": {}, "resources": {}},
                "serverInfo": {"name": "BoutiqueMCPServer", "version": "1.0.0"}
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "price_with_gst",
                        "description": "Calculate price with GST for item and qty.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"item": {"type": "string"}, "qty": {"type": "integer"}},
                            "required": ["item", "qty"]
                        }
                    },
                    {
                        "name": "place_order",
                        "description": "Place an order, append to boutique_orders.csv, and reduce stock.",
                        "inputSchema": {
                            "type": "object",
                            "properties": {
                                "customer": {"type": "string"},
                                "item": {"type": "string"},
                                "qty": {"type": "integer"}
                            },
                            "required": ["customer", "item", "qty"]
                        }
                    },
                    {
                        "name": "daily_summary",
                        "description": "Return orders, units, and revenue with GST for order_date (YYYY-MM-DD).",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"order_date": {"type": "string"}},
                            "required": ["order_date"]
                        }
                    }
                ]
            }
        elif method == "tools/call":
            t_name = params.get("name")
            t_args = params.get("arguments") or {}
            if t_name == "price_with_gst":
                out = price_with_gst(**t_args)
            elif t_name == "place_order":
                out = place_order(**t_args)
            elif t_name == "daily_summary":
                out = daily_summary(**t_args)
            else:
                out = {"ok": False, "error": f"Unknown tool: {t_name}"}
            result = {
                "content": [{"type": "text", "text": json.dumps(out)}],
                "structuredContent": out,
                "isError": not out.get("ok", True)
            }
        elif method == "resources/list":
            result = {
                "resources": [
                    {
                        "uri": "boutique://catalog",
                        "name": "boutique_catalog",
                        "description": "Full catalog of Zari & Thread Bespoke Tailors",
                        "mimeType": "application/json"
                    }
                ]
            }
        elif method == "resources/read":
            uri = params.get("uri")
            if uri == "boutique://catalog":
                result = {"contents": [{"uri": uri, "mimeType": "application/json", "text": get_catalog_resource()}]}
            else:
                result = {"error": f"Unknown resource: {uri}"}
        else:
            result = {}

        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg_id, "result": result}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Boutique MCP Server")
    parser.add_argument("--init-only", action="store_true", help="Initialize boutique_catalog.csv and exit")
    args = parser.parse_args()

    if args.init_only:
        df = init_catalog()
        print(f"Initialized '{CATALOG_CSV}' for {BOUTIQUE_NAME} with {len(df)} items.")
    else:
        if HAS_OFFICIAL_MCP:
            mcp.run(transport="stdio")
        else:
            run_stdio_fallback()
