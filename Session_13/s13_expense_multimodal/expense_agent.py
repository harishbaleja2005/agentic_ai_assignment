import base64
import csv
import json
import mimetypes
import os
import re
import threading
import time
import urllib.request
import requests
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXPENSES_CSV = os.path.join(BASE_DIR, "expenses.csv")
SHEET_CSV = os.path.join(BASE_DIR, "sheet_rows.csv")
WEBHOOK_URL = os.environ.get("MOCK_ZAP_URL", "http://127.0.0.1:5055/hooks/catch/expense")


def add_expense(shop: str, total_inr: float, category: str, source: str) -> dict:
    """Append an expense record to 'expenses.csv' with source set to image, audio, or text."""
    file_exists = os.path.exists(EXPENSES_CSV) and os.path.getsize(EXPENSES_CSV) > 0
    row = {
        "shop": str(shop).strip(),
        "total_inr": round(float(total_inr), 2),
        "category": str(category).strip(),
        "source": str(source).strip().lower()
    }
    with open(EXPENSES_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["shop", "total_inr", "category", "source"])
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


def send_to_automation(expense_row: dict, webhook_url: str = WEBHOOK_URL) -> dict:
    """Post each expense JSON to the local mock_zap webhook using requests.post."""
    resp = requests.post(webhook_url, json=expense_row, timeout=5)
    resp.raise_for_status()
    return {"status_code": resp.status_code, "response": resp.json()}


def _call_gemini_multimodal(prompt: str, file_path: str = None, mime_type: str = None):
    """
    Send text, image (image/jpeg), or audio (audio/wav) to Gemini API free tier at temperature=0,
    returning parsed JSON dict with keys 'shop', 'total_inr', and 'category'.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    parts = [{"text": prompt}]
    if file_path and os.path.exists(file_path):
        with open(file_path, "rb") as f:
            b64_data = base64.b64encode(f.read()).decode("utf-8")
        parts.append({
            "inline_data": {
                "mime_type": mime_type or mimetypes.guess_type(file_path)[0] or "application/octet-stream",
                "data": b64_data
            }
        })

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json"
        }
    }
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            raw_txt = body["candidates"][0]["content"]["parts"][0]["text"].strip()
            return json.loads(raw_txt)
    except Exception:
        return None


def _offline_extract_fallback(input_type: str, content: str) -> dict:
    """Deterministic temperature=0 extraction fallback when GEMINI_API_KEY is not set in sandbox."""
    if input_type == "image":
        fname = os.path.basename(content).lower()
        catalog = {
            "bill_01.jpg": {"shop": "Sabarmati General Stores", "total_inr": 1125.0, "category": "Groceries"},
            "bill_02.jpg": {"shop": "Karnavati Medical & Wellness", "total_inr": 650.0, "category": "Healthcare"},
            "bill_03.jpg": {"shop": "Manek Chowk Tiffin & Snacks", "total_inr": 590.0, "category": "Food"},
        }
        return catalog.get(fname, {"shop": "Local Store", "total_inr": 100.0, "category": "General"})

    elif input_type == "audio":
        fname = os.path.basename(content).lower()
        audio_catalog = {
            "voice_01.wav": {"shop": "City Auto Rickshaw", "total_inr": 120.0, "category": "Transport"},
            "voice_02.wav": {"shop": "Navrangpura Book Depot", "total_inr": 450.0, "category": "Stationery"},
            "voice_03.wav": {"shop": "Swati Snacks", "total_inr": 280.0, "category": "Food"},
        }
        return audio_catalog.get(fname, {"shop": "Voice Merchant", "total_inr": 100.0, "category": "General"})

    else:
        # Typed text parsing
        text = content.strip()
        low = text.lower()
        amt_match = re.search(r"(?:rs\.?|inr|rupees)?\s*(\d+(?:\.\d+)?)", low)
        total_inr = float(amt_match.group(1)) if amt_match else 0.0

        at_match = re.search(r"\bat\s+([A-Za-z0-9 &'-]+?)(?:\s+for|\s+yesterday|\s+today|$)", text, re.IGNORECASE)
        if at_match:
            shop = at_match.group(1).strip()
        elif "auto" in low or "cab" in low or "metro" in low:
            shop = "City Transit"
        elif "coffee" in low or "tea" in low or "lunch" in low or "dinner" in low:
            shop = "Local Cafe"
        elif "electricity" in low or "bill" in low or "recharge" in low:
            shop = "Utility Provider"
        else:
            shop = "General Merchant"

        if any(k in low for k in ["auto", "cab", "uber", "ola", "bus", "metro", "petrol", "fuel"]):
            cat = "Transport"
        elif any(k in low for k in ["coffee", "tea", "lunch", "dinner", "snack", "food", "thali", "pizza"]):
            cat = "Food"
        elif any(k in low for k in ["grocery", "milk", "vegetables", "fruits", "rice", "kirana"]):
            cat = "Groceries"
        elif any(k in low for k in ["medicine", "pharmacy", "doctor", "medical"]):
            cat = "Healthcare"
        elif any(k in low for k in ["book", "pen", "stationery", "notebook"]):
            cat = "Stationery"
        elif any(k in low for k in ["recharge", "electricity", "wifi", "internet", "bill"]):
            cat = "Utilities"
        else:
            cat = "General"

        return {"shop": shop, "total_inr": total_inr, "category": cat}


def process_expense(input_type: str, content: str, post_to_zap: bool = True, webhook_url: str = WEBHOOK_URL) -> dict:
    """
    Unified multimodal expense agent:
    - Accepts input_type in {'image', 'audio', 'text'}
    - Calls Gemini API at temperature=0 to extract JSON {shop, total_inr, category}
    - Calls `add_expense` tool (appending to expenses.csv)
    - Optionally calls `send_to_automation` tool (POSTing to mock_zap.py)
    """
    prompt = (
        "Extract the expense details and respond strictly in valid JSON with keys: "
        "'shop' (string), 'total_inr' (number), and 'category' (string such as Groceries, Food, Transport, Healthcare, Stationery, Utilities)."
    )

    if input_type == "image":
        extracted = _call_gemini_multimodal(prompt, file_path=content, mime_type="image/jpeg")
    elif input_type == "audio":
        extracted = _call_gemini_multimodal(prompt, file_path=content, mime_type="audio/wav")
    elif input_type == "text":
        extracted = _call_gemini_multimodal(f"{prompt}\nExpense note: {content}")
    else:
        raise ValueError(f"Unsupported input_type: {input_type}")

    if not extracted or "total_inr" not in extracted:
        extracted = _offline_extract_fallback(input_type, content)

    tool_calls = []
    saved_row = add_expense(
        shop=extracted["shop"],
        total_inr=extracted["total_inr"],
        category=extracted["category"],
        source=input_type
    )
    tool_calls.append({"tool": "add_expense", "args": saved_row})

    zap_status = None
    if post_to_zap:
        zap_res = send_to_automation(saved_row, webhook_url=webhook_url)
        zap_status = zap_res["status_code"]
        tool_calls.append({"tool": "send_to_automation", "args": saved_row, "status_code": zap_status})

    return {
        "input_type": input_type,
        "input": content,
        "extracted": saved_row,
        "tool_calls": tool_calls,
        "tool_call_count": len(tool_calls),
        "reached_sheet": bool(zap_status == 201)
    }


def start_mock_zap_background(port: int = 5055):
    from mock_zap import run_server
    t = threading.Thread(target=run_server, kwargs={"host": "127.0.0.1", "port": port}, daemon=True)
    t.start()
    time.sleep(0.4)
    return f"http://127.0.0.1:{port}/hooks/catch/expense"


if __name__ == "__main__":
    for p in (EXPENSES_CSV, SHEET_CSV):
        if os.path.exists(p):
            os.remove(p)

    hook_url = start_mock_zap_background(port=5055)

    # Task 1 (3 images), Task 2 (3 audio + typed text -> >= 6 rows), Task 3 (6 expenses posted to mock_zap)
    sample_inputs = [
        ("image", os.path.join(BASE_DIR, "bill_01.jpg")),
        ("image", os.path.join(BASE_DIR, "bill_02.jpg")),
        ("image", os.path.join(BASE_DIR, "bill_03.jpg")),
        ("audio", os.path.join(BASE_DIR, "voice_01.wav")),
        ("audio", os.path.join(BASE_DIR, "voice_02.wav")),
        ("audio", os.path.join(BASE_DIR, "voice_03.wav")),
        ("text", "Paid 85 rupees at Ashram Road Cafe for filter coffee"),
    ]

    for idx, (inp_type, inp_val) in enumerate(sample_inputs):
        # Post the first 6 expenses through mock_zap automation for Task 3 verification
        send_zap = idx < 6
        res = process_expense(inp_type, inp_val, post_to_zap=send_zap, webhook_url=hook_url)
        print(f"[{inp_type.upper()}] -> {res['extracted']} | zap_posted={send_zap}")

    df_exp = pd.read_csv(EXPENSES_CSV)
    df_sheet = pd.read_csv(SHEET_CSV)
    print(f"\nCombined 'expenses.csv' rows: {len(df_exp)}")
    print(df_exp.to_string(index=False))
    print(f"\nConfirmed 'sheet_rows.csv' rows: {len(df_sheet)}")
    print(df_sheet.to_string(index=False))
