import os
import numpy as np
import pandas as pd

try:
    from langchain_core.tools import tool
except ImportError:
    # Lightweight compatible decorator if langchain_core is not installed in runtime
    def tool(func):
        func.invoke = lambda args: func(**args) if isinstance(args, dict) else func(args)
        func.name = func.__name__
        return func


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LISTINGS_CSV = os.path.join(BASE_DIR, "bike_listings.csv")


def init_bike_data():
    """
    Generate 'bike_listings.csv' with 300 fictional used two-wheeler listings
    (listing_id, invented brand, model_year 2012 to 2023, km_driven, price_inr, city)
    using np.random.seed(42).
    """
    np.random.seed(42)
    os.makedirs(BASE_DIR, exist_ok=True)

    invented_brands = ["Veloce", "AetherMoto", "Garuda", "NarmadaX", "SuryaRide", "KaveriEV"]
    cities = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]
    brand_base_price = {
        "Veloce": 52000,
        "AetherMoto": 78000,
        "Garuda": 46000,
        "NarmadaX": 58000,
        "SuryaRide": 42000,
        "KaveriEV": 85000,
    }

    rows = []
    for idx in range(1, 301):
        listing_id = f"BK{idx:04d}"
        brand = str(np.random.choice(invented_brands))
        model_year = int(np.random.randint(2012, 2024))  # 2012 to 2023 inclusive
        age = 2026 - model_year
        km_driven = int(np.clip(age * np.random.randint(3500, 7500) + np.random.randint(500, 4000), 1200, 95000))
        city = str(np.random.choice(cities))

        raw_price = brand_base_price[brand] + (model_year - 2012) * 3200 - (km_driven * 0.18) + np.random.normal(0, 3500)
        price_inr = int(max(18000, round(raw_price / 500.0) * 500))

        rows.append({
            "listing_id": listing_id,
            "brand": brand,
            "model_year": model_year,
            "km_driven": km_driven,
            "price_inr": price_inr,
            "city": city
        })

    df = pd.DataFrame(rows)
    df.to_csv(LISTINGS_CSV, index=False)
    return df


if not os.path.exists(LISTINGS_CSV):
    init_bike_data()


@tool
def search_listings(city: str, max_price: int) -> list:
    """Search used two-wheeler listings in a given Gujarat city priced at or below max_price (INR), sorted cheapest first."""
    if not os.path.exists(LISTINGS_CSV):
        init_bike_data()
    df = pd.read_csv(LISTINGS_CSV)
    filtered = df[
        (df["city"].str.lower() == city.strip().lower()) &
        (df["price_inr"] <= int(max_price))
    ].sort_values(by=["price_inr", "km_driven"], ascending=[True, True])
    return filtered.head(10).to_dict(orient="records")


@tool
def average_price(brand: str) -> dict:
    """Calculate the average price in INR and listing count for an invented two-wheeler brand."""
    if not os.path.exists(LISTINGS_CSV):
        init_bike_data()
    df = pd.read_csv(LISTINGS_CSV)
    subset = df[df["brand"].str.lower() == brand.strip().lower()]
    if subset.empty:
        return {"brand": brand, "count": 0, "average_price_inr": None, "error": "Brand not found"}
    return {
        "brand": subset.iloc[0]["brand"],
        "count": int(len(subset)),
        "average_price_inr": round(float(subset["price_inr"].mean()), 2),
        "min_price_inr": int(subset["price_inr"].min()),
        "max_price_inr": int(subset["price_inr"].max()),
    }


if __name__ == "__main__":
    df = init_bike_data()
    print(f"Saved '{LISTINGS_CSV}' with {len(df)} listings.")

    res_search = search_listings.invoke({"city": "Surat", "max_price": 60000})
    print(f"\nsearch_listings.invoke({{'city': 'Surat', 'max_price': 60000}}) -> {len(res_search)} matches (top 3):")
    for item in res_search[:3]:
        print(" ", item)

    res_avg = average_price.invoke({"brand": "Veloce"})
    print(f"\naverage_price.invoke({{'brand': 'Veloce'}}) -> {res_avg}")
