import os
import sqlite3
import json
import urllib.request
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MARKS_CSV = os.path.join(BASE_DIR, "coaching_marks.csv")
DB_PATH = os.path.join(BASE_DIR, "coaching.db")


def init_data():
    """Generate 'coaching_marks.csv' (60 students, 4 subjects, marks 0-100, np.random.seed(42)) and 'coaching.db'."""
    np.random.seed(42)
    os.makedirs(BASE_DIR, exist_ok=True)

    first_names = [
        "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan", "Krishna", "Ishaan",
        "Ananya", "Diya", "Saanvi", "Aadhya", "Kiara", "Myra", "Pari", "Riya", "Navya", "Kavya",
        "Rohan", "Karan", "Neha", "Pooja", "Rahul", "Sneha", "Amit", "Priya", "Vikram", "Nisha"
    ]
    last_names = ["Patel", "Shah", "Mehta", "Desai", "Joshi", "Sharma", "Verma", "Nair", "Rao", "Gupta"]

    rows = []
    for idx in range(1, 61):
        student_id = f"STU-{idx:03d}"
        name = f"{first_names[(idx - 1) % len(first_names)]} {last_names[(idx * 3) % len(last_names)]}"
        batch = "A" if idx <= 20 else ("B" if idx <= 40 else "C")
        city = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"][idx % 4]
        marks = np.random.randint(15, 101, size=4)
        # Ensure a few realistic low-scoring cases (<40 average) across batches
        if idx in (3, 9, 15, 24, 33, 45, 52):
            marks = np.random.randint(18, 39, size=4)
        rows.append({
            "student_id": student_id,
            "name": name,
            "batch": batch,
            "city": city,
            "Physics": int(marks[0]),
            "Chemistry": int(marks[1]),
            "Maths": int(marks[2]),
            "Biology": int(marks[3])
        })

    df_marks = pd.DataFrame(rows)
    df_marks.to_csv(MARKS_CSV, index=False)

    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DROP TABLE IF EXISTS fees")
    cur.execute("""
        CREATE TABLE fees (
            student_id TEXT PRIMARY KEY,
            student_name TEXT,
            batch TEXT,
            total_fee REAL,
            paid_fee REAL,
            due_amount REAL,
            status TEXT,
            due_date TEXT
        )
    """)

    fee_records = []
    for idx, r in df_marks.iterrows():
        sid = r["student_id"]
        total_fee = 25000.0
        if (idx + 1) in (2, 5, 9, 14, 18, 22, 29, 35, 41, 48, 55):
            paid_fee = 15000.0
            status = "OVERDUE"
            due_date = "2026-11-30"
        else:
            paid_fee = 25000.0
            status = "PAID"
            due_date = "2026-11-30"
        fee_records.append((
            sid, r["name"], r["batch"], total_fee, paid_fee, total_fee - paid_fee, status, due_date
        ))

    cur.executemany(
        "INSERT INTO fees (student_id, student_name, batch, total_fee, paid_fee, due_amount, status, due_date) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        fee_records
    )
    conn.commit()
    conn.close()


if not os.path.exists(MARKS_CSV) or not os.path.exists(DB_PATH):
    init_data()


def read_marks_csv(student_id: str) -> dict:
    """Reads 'coaching_marks.csv' for a given student_id and returns a dict."""
    if not os.path.exists(MARKS_CSV):
        init_data()
    df = pd.read_csv(MARKS_CSV)
    match = df[df["student_id"] == student_id]
    if match.empty:
        return {"student_id": student_id, "found": False, "error": "Student not found"}
    rec = match.iloc[0].to_dict()
    avg_marks = round(float(np.mean([rec["Physics"], rec["Chemistry"], rec["Maths"], rec["Biology"]])), 2)
    return {
        "student_id": rec["student_id"],
        "name": rec["name"],
        "batch": rec["batch"],
        "city": rec["city"],
        "marks": {
            "Physics": int(rec["Physics"]),
            "Chemistry": int(rec["Chemistry"]),
            "Maths": int(rec["Maths"]),
            "Biology": int(rec["Biology"])
        },
        "average_marks": avg_marks,
        "found": True
    }


def query_fees_db(student_id: str) -> dict:
    """Runs a parameterised query on the `fees` table in 'coaching.db' and returns a dict."""
    if not os.path.exists(DB_PATH):
        init_data()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute(
        "SELECT student_id, student_name, batch, total_fee, paid_fee, due_amount, status, due_date FROM fees WHERE student_id = ?",
        (student_id,)
    )
    row = cur.fetchone()
    conn.close()
    if row is None:
        return {"student_id": student_id, "found": False, "error": "Fee record not found"}
    res = dict(row)
    res["found"] = True
    return res


def get_rain_forecast(city: str) -> dict:
    """Calls Open-Meteo for the next 6 hours' rain chance and returns a dict."""
    coords = {
        "Ahmedabad": (23.0225, 72.5714),
        "Surat": (21.1702, 72.8311),
        "Vadodara": (22.3072, 73.1812),
        "Rajkot": (22.3039, 70.8022),
        "Mumbai": (19.0760, 72.8777),
        "Delhi": (28.6139, 77.2090)
    }
    lat, lon = coords.get(city, (23.0225, 72.5714))
    url = (
        f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
        "&hourly=precipitation_probability&forecast_hours=6"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "CoachingChainAgent/1.0"})
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            probs = data.get("hourly", {}).get("precipitation_probability", [])[:6]
            times = data.get("hourly", {}).get("time", [])[:6]
            max_prob = max(probs) if probs else 0
            return {
                "city": city,
                "source": "open-meteo-live",
                "next_6h_times": times,
                "next_6h_rain_chance_pct": probs,
                "max_rain_chance_pct": max_prob,
                "rain_alert": bool(max_prob >= 50)
            }
    except Exception as e:
        # Offline fallback if sandbox network egress is disabled
        return {
            "city": city,
            "source": "open-meteo-offline-fallback",
            "next_6h_rain_chance_pct": [10, 15, 20, 15, 10, 5],
            "max_rain_chance_pct": 20,
            "rain_alert": False,
            "note": f"Fallback used ({type(e).__name__})"
        }


if __name__ == "__main__":
    init_data()
    test_ids = ["STU-001", "STU-003", "STU-005"]
    for sid in test_ids:
        marks_info = read_marks_csv(sid)
        fees_info = query_fees_db(sid)
        weather_info = get_rain_forecast(marks_info["city"])
        print(f"=== Test {sid} ===")
        print("Marks  :", marks_info)
        print("Fees   :", fees_info)
        print("Weather:", weather_info)
