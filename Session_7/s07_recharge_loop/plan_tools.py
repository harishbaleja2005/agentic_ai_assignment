import os
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
USAGE_CSV = os.path.join(BASE_DIR, "recharge_usage.csv")


PLANS = [
    {"plan_inr": 199, "name": "Basic 199", "max_data_gb": 5.0, "max_calls_min": 300},
    {"plan_inr": 299, "name": "Value 299", "max_data_gb": 15.0, "max_calls_min": 800},
    {"plan_inr": 479, "name": "Plus 479", "max_data_gb": 35.0, "max_calls_min": 2000},
    {"plan_inr": 719, "name": "Ultra 719", "max_data_gb": 60.0, "max_calls_min": 5000},
]


def init_usage_data():
    """Generate 'recharge_usage.csv' with 80 fictional mobile subscribers using np.random.seed(42)."""
    np.random.seed(42)
    os.makedirs(BASE_DIR, exist_ok=True)

    rows = []
    plan_prices = [199, 299, 479, 719]
    for idx in range(1, 81):
        sub_id = f"SUB{idx:03d}"
        data_gb = round(float(np.random.uniform(0.5, 60.0)), 2)
        calls_min = int(np.random.randint(50, 4501))
        current_plan = int(np.random.choice(plan_prices))
        rows.append({
            "subscriber_id": sub_id,
            "data_gb": data_gb,
            "calls_min": calls_min,
            "current_plan_inr": current_plan
        })

    df = pd.DataFrame(rows)
    df.to_csv(USAGE_CSV, index=False)
    return df


if not os.path.exists(USAGE_CSV):
    init_usage_data()


def usage_of(subscriber_id: str) -> dict:
    """Return subscriber usage record from 'recharge_usage.csv'."""
    if not os.path.exists(USAGE_CSV):
        init_usage_data()
    df = pd.read_csv(USAGE_CSV)
    match = df[df["subscriber_id"] == subscriber_id.upper().strip()]
    if match.empty:
        return {"subscriber_id": subscriber_id, "found": False, "error": "Subscriber not found"}
    rec = match.iloc[0].to_dict()
    return {
        "subscriber_id": rec["subscriber_id"],
        "data_gb": float(rec["data_gb"]),
        "calls_min": int(rec["calls_min"]),
        "current_plan_inr": int(rec["current_plan_inr"]),
        "found": True
    }


def recommend_plan(data_gb: float, calls_min: int) -> dict:
    """Return the cheapest of the four plans (Rs 199, 299, 479, 719) that covers data_gb and calls_min."""
    for p in PLANS:
        if float(data_gb) <= p["max_data_gb"] and int(calls_min) <= p["max_calls_min"]:
            return {
                "recommended_plan_inr": p["plan_inr"],
                "plan_name": p["name"],
                "allowance_data_gb": p["max_data_gb"],
                "allowance_calls_min": p["max_calls_min"],
                "requested_data_gb": float(data_gb),
                "requested_calls_min": int(calls_min)
            }
    top = PLANS[-1]
    return {
        "recommended_plan_inr": top["plan_inr"],
        "plan_name": top["name"],
        "allowance_data_gb": top["max_data_gb"],
        "allowance_calls_min": top["max_calls_min"],
        "requested_data_gb": float(data_gb),
        "requested_calls_min": int(calls_min)
    }


if __name__ == "__main__":
    init_usage_data()
    test_cases = [
        ("SUB001", usage_of("SUB001")),
        ("SUB010", usage_of("SUB010")),
        ("Low Usage (3.2 GB, 180 min)", recommend_plan(3.2, 180)),
        ("Mid Usage (14.5 GB, 750 min)", recommend_plan(14.5, 750)),
        ("Heavy Usage (48.0 GB, 3200 min)", recommend_plan(48.0, 3200)),
    ]
    for label, res in test_cases:
        print(f"Test [{label}] -> {res}")
