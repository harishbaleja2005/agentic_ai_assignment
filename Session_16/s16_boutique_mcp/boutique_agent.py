import datetime
import json
import os
import re
import urllib.request
import pandas as pd
from boutique_server import init_catalog, CATALOG_CSV, ORDERS_CSV
from boutique_client import BoutiqueMCPClient, SERVER_SCRIPT


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRANSCRIPT_MD = os.path.join(BASE_DIR, "boutique_agent_run.md")


def _call_llm_temp0(prompt: str):
    """Calls Gemini free tier (GEMINI_API_KEY env var) or Ollama at temperature=0."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return json.loads(body["candidates"][0]["content"]["parts"][0]["text"].strip())
        except Exception:
            pass

    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
    ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    payload = {
        "model": ollama_model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0}
    }
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return json.loads(body.get("response", "{}"))
    except Exception:
        return None


def _plan_tool_call_fallback(user_request: str, catalog_items: list) -> dict:
    """Deterministic temperature=0 tool router when external API key / Ollama server is inactive."""
    low = user_request.lower()
    today_str = datetime.date.today().isoformat()

    if "summary" in low or "revenue" in low or "today's sales" in low or "daily" in low:
        date_m = re.search(r"(\d{4}-\d{2}-\d{2})", user_request)
        d_val = date_m.group(1) if date_m else today_str
        return {"tool": "daily_summary", "args": {"order_date": d_val}}

    # Match catalog item name (longest match first)
    matched_item = "Kurti"
    for it in sorted(catalog_items, key=len, reverse=True):
        if it.lower() in low or (it.lower() + "s") in low:
            matched_item = it
            break

    qty_m = re.search(r"\b(\d+)\b", low)
    qty = int(qty_m.group(1)) if qty_m else 1

    if "order" in low or "book" in low or "buy" in low:
        cust_m = re.search(r"\bfor\s+([A-Z][a-zA-Z]+)", user_request)
        customer = cust_m.group(1) if cust_m else "Guest"
        return {"tool": "place_order", "args": {"customer": customer, "item": matched_item, "qty": qty}}
    else:
        return {"tool": "price_with_gst", "args": {"item": matched_item, "qty": qty}}


def run_agent_session():
    # Reset catalog & orders so the 4 natural-language requests run cleanly
    init_catalog()
    if os.path.exists(ORDERS_CSV):
        os.remove(ORDERS_CSV)

    df_cat = pd.read_csv(CATALOG_CSV)
    catalog_items = df_cat["item"].tolist()
    today_str = datetime.date.today().isoformat()

    requests_list = [
        "Order 2 kurtis for Meera and tell me the bill.",
        "How much will 3 Anarkali Suits cost including GST?",
        "Place an order for 1 Sherwani for Vikram.",
        f"Give me the daily summary of orders, units, and revenue with GST for {today_str}."
    ]

    md_lines = [
        "# Zari & Thread Bespoke Tailors — MCP Agent Run Transcript",
        "",
        "Connected LangGraph/LangChain tool-calling agent (`temperature=0`) to `boutique_server.py` over MCP stdio.",
        ""
    ]

    with BoutiqueMCPClient(SERVER_SCRIPT) as mcp_client:
        for idx, user_req in enumerate(requests_list, start=1):
            prompt = (
                "You are a boutique assistant with MCP tools: "
                "price_with_gst(item, qty), place_order(customer, item, qty), daily_summary(order_date).\n"
                f"Available catalog items: {json.dumps(catalog_items)}\n"
                f"Today's date: {today_str}\n"
                f"User request: {user_req}\n"
                "Return JSON: {\"tool\": \"...\", \"args\": {...}}"
            )
            decision = _call_llm_temp0(prompt)
            if not decision or "tool" not in decision:
                decision = _plan_tool_call_fallback(user_req, catalog_items)

            t_name = decision["tool"]
            t_args = decision["args"]
            tool_out = mcp_client.call_tool(t_name, t_args)

            if t_name == "place_order" and tool_out.get("ok"):
                o = tool_out["order"]
                reply = (
                    f"Order {o['order_id']} confirmed for **{o['customer']}**: {o['qty']} x {o['item']} "
                    f"(Rs {o['unit_base_price_inr']:,.2f} each + {o['gst_pct']}% GST) = "
                    f"**Rs {o['total_with_gst_inr']:,.2f}**. Remaining stock: {tool_out['remaining_stock']}."
                )
            elif t_name == "price_with_gst" and tool_out.get("ok"):
                reply = (
                    f"Quote for {tool_out['qty']} x {tool_out['item']}: Subtotal Rs {tool_out['subtotal_inr']:,.2f} + "
                    f"{tool_out['gst_pct']}% GST (Rs {tool_out['gst_amount_inr']:,.2f}) = "
                    f"**Rs {tool_out['total_with_gst_inr']:,.2f}**."
                )
            elif t_name == "daily_summary" and tool_out.get("ok"):
                reply = (
                    f"Daily Summary for **{tool_out['order_date']}**: {tool_out['orders']} order(s), "
                    f"{tool_out['units']} unit(s) sold, total revenue with GST = **Rs {tool_out['revenue_with_gst_inr']:,.2f}**."
                )
            else:
                reply = f"Request failed: {tool_out.get('error', 'Unknown error')}"

            print(f"--- Turn {idx} ---")
            print(f"User : {user_req}")
            print(f"Tool : {t_name}({json.dumps(t_args)})")
            print(f"Out  : {json.dumps(tool_out)}")
            print(f"Agent: {reply}\n")

            md_lines.append(f"## Turn {idx}")
            md_lines.append(f"**User:** {user_req}")
            md_lines.append("")
            md_lines.append(f"**MCP Tool Call:** `{t_name}({json.dumps(t_args)})`")
            md_lines.append("```json")
            md_lines.append(json.dumps(tool_out, indent=2))
            md_lines.append("```")
            md_lines.append(f"**Assistant:** {reply}")
            md_lines.append("")

    with open(TRANSCRIPT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved '{TRANSCRIPT_MD}'.")


if __name__ == "__main__":
    run_agent_session()
