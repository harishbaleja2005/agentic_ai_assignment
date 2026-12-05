import os
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TICKETS_CSV = os.path.join(BASE_DIR, "fest_tickets.csv")


def init_fest_data():
    """
    Generate 'fest_tickets.csv' for fictional college fest 'TechnoUtsav 2026':
    3 days (1, 2, 3) by 3 categories (Student, Alumni, Guest) with price_inr, seats_total, seats_sold
    using np.random.seed(42).
    """
    np.random.seed(42)
    os.makedirs(BASE_DIR, exist_ok=True)

    days = [1, 2, 3]
    categories = ["Student", "Alumni", "Guest"]
    base_prices = {"Student": 250, "Alumni": 600, "Guest": 1000}
    total_caps = {"Student": 300, "Alumni": 120, "Guest": 80}

    rows = []
    for day in days:
        day_surcharge = (day - 1) * 50
        for cat in categories:
            price_inr = int(base_prices[cat] + day_surcharge + int(np.random.choice([0, 50])))
            seats_total = int(total_caps[cat])
            seats_sold = int(np.random.randint(int(seats_total * 0.4), seats_total - 5))
            rows.append({
                "fest_name": "TechnoUtsav 2026",
                "day": day,
                "category": cat,
                "price_inr": price_inr,
                "seats_total": seats_total,
                "seats_sold": seats_sold
            })

    df = pd.DataFrame(rows)
    df.to_csv(TICKETS_CSV, index=False)
    return df


if not os.path.exists(TICKETS_CSV):
    init_fest_data()


def seats_left(day: int, category: str) -> int:
    """Return remaining available seats (seats_total - seats_sold) for (day, category)."""
    if not os.path.exists(TICKETS_CSV):
        init_fest_data()
    df = pd.read_csv(TICKETS_CSV)
    d = int(day)
    c = category.strip().title()
    match = df[(df["day"] == d) & (df["category"].str.lower() == c.lower())]
    if match.empty:
        raise ValueError(f"No ticket entry for day={day}, category={category}")
    row = match.iloc[0]
    return int(row["seats_total"] - row["seats_sold"])


def ticket_price(day: int, category: str) -> int:
    """Return price_inr for a single ticket of (day, category)."""
    if not os.path.exists(TICKETS_CSV):
        init_fest_data()
    df = pd.read_csv(TICKETS_CSV)
    d = int(day)
    c = category.strip().title()
    match = df[(df["day"] == d) & (df["category"].str.lower() == c.lower())]
    if match.empty:
        raise ValueError(f"No ticket entry for day={day}, category={category}")
    row = match.iloc[0]
    return int(row["price_inr"])


if __name__ == "__main__":
    df = init_fest_data()
    print("Generated 'fest_tickets.csv' for TechnoUtsav 2026:")
    print(df.to_string(index=False))
    print(f"\nSample seats_left(2, 'Alumni') = {seats_left(2, 'Alumni')}")
    print(f"Sample ticket_price(2, 'Alumni') = {ticket_price(2, 'Alumni')}")
