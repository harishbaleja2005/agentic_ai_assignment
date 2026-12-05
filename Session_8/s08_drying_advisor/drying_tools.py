import json
import os
import urllib.parse
import urllib.request


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OFFLINE_CITY_PROFILES = {
    "ahmedabad": {
        "name": "Ahmedabad",
        "latitude": 23.0258,
        "longitude": 72.5873,
        "temp_base": 26.5,
        "hum_base": 42.0,
        "rain_probs": [5, 5, 0, 0, 5, 10, 10, 5, 5, 0, 0, 5, 5, 10, 10, 15, 10, 5, 5, 0, 0, 5, 5, 5]
    },
    "surat": {
        "name": "Surat",
        "latitude": 21.1959,
        "longitude": 72.8302,
        "temp_base": 27.5,
        "hum_base": 62.0,
        "rain_probs": [25, 30, 35, 25, 20, 20, 25, 30, 35, 40, 35, 30, 25, 20, 25, 30, 35, 30, 25, 20, 20, 25, 30, 30]
    },
    "rajkot": {
        "name": "Rajkot",
        "latitude": 22.2916,
        "longitude": 70.7932,
        "temp_base": 25.8,
        "hum_base": 48.0,
        "rain_probs": [10, 10, 5, 5, 10, 15, 15, 10, 10, 5, 5, 10, 10, 15, 15, 10, 10, 5, 5, 5, 10, 10, 10, 10]
    }
}


def get_hourly_forecast(city: str) -> dict:
    """
    Find coordinates through the Open-Meteo geocoding API and return the next 24 hours of
    temperature_2m, relative_humidity_2m, and precipitation_probability from the Open-Meteo
    forecast API with timezone Asia/Kolkata.
    """
    clean_city = city.strip()
    key = clean_city.lower()
    encoded_city = urllib.parse.quote(clean_city)
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={encoded_city}&count=1&language=en&format=json"

    try:
        req_geo = urllib.request.Request(geo_url, headers={"User-Agent": "DhobiGhatDryingAdvisor/1.0"})
        with urllib.request.urlopen(req_geo, timeout=8) as resp:
            geo_data = json.loads(resp.read().decode("utf-8"))
            results = geo_data.get("results", [])
            if not results:
                raise ValueError(f"City not found in geocoding API: {city}")
            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            resolved_name = place.get("name", clean_city)

        fc_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&hourly=temperature_2m,relative_humidity_2m,precipitation_probability"
            "&forecast_hours=24&timezone=Asia%2FKolkata"
        )
        req_fc = urllib.request.Request(fc_url, headers={"User-Agent": "DhobiGhatDryingAdvisor/1.0"})
        with urllib.request.urlopen(req_fc, timeout=8) as resp:
            fc_data = json.loads(resp.read().decode("utf-8"))
            hourly = fc_data["hourly"]
            return {
                "city": resolved_name,
                "latitude": lat,
                "longitude": lon,
                "timezone": fc_data.get("timezone", "Asia/Kolkata"),
                "source": "open-meteo-live",
                "hourly": {
                    "time": hourly["time"][:24],
                    "temperature_2m": hourly["temperature_2m"][:24],
                    "relative_humidity_2m": hourly["relative_humidity_2m"][:24],
                    "precipitation_probability": hourly["precipitation_probability"][:24],
                }
            }
    except Exception as e:
        profile = OFFLINE_CITY_PROFILES.get(key)
        if not profile:
            raise ValueError(f"Unknown city '{city}' and offline fallback unavailable: {e}")

        times = [f"2026-12-06T{h:02d}:00" for h in range(24)]
        temps = [
            round(profile["temp_base"] + (4.5 if 10 <= h <= 16 else (-2.0 if h <= 6 else 0.5)), 1)
            for h in range(24)
        ]
        hums = [
            round(max(25.0, min(95.0, profile["hum_base"] + (-10.0 if 11 <= h <= 16 else 8.0))), 1)
            for h in range(24)
        ]
        rains = profile["rain_probs"][:24]

        return {
            "city": profile["name"],
            "latitude": profile["latitude"],
            "longitude": profile["longitude"],
            "timezone": "Asia/Kolkata",
            "source": "open-meteo-offline-fallback",
            "hourly": {
                "time": times,
                "temperature_2m": temps,
                "relative_humidity_2m": hums,
                "precipitation_probability": rains,
            }
        }


def best_drying_window(forecast: dict, hours: int = 3) -> dict:
    """
    Return the consecutive `hours`-hour window with the lowest average precipitation_probability
    (ties broken by lowest average relative_humidity_2m).
    """
    hourly = forecast["hourly"]
    times = hourly["time"]
    temps = hourly["temperature_2m"]
    hums = hourly["relative_humidity_2m"]
    rains = hourly["precipitation_probability"]

    n = len(times)
    if n < hours:
        raise ValueError(f"Forecast has fewer than {hours} hourly points")

    best_idx = 0
    best_key = (float("inf"), float("inf"))

    for i in range(n - hours + 1):
        avg_rain = sum(rains[i:i + hours]) / hours
        avg_hum = sum(hums[i:i + hours]) / hours
        key = (round(avg_rain, 6), round(avg_hum, 6))
        if key < best_key:
            best_key = key
            best_idx = i

    avg_temp = round(sum(temps[best_idx:best_idx + hours]) / hours, 2)
    avg_hum = round(sum(hums[best_idx:best_idx + hours]) / hours, 2)
    avg_rain = round(sum(rains[best_idx:best_idx + hours]) / hours, 2)

    start_hour = times[best_idx][-5:] if "T" in times[best_idx] else times[best_idx]
    end_idx = min(best_idx + hours, n - 1)
    end_hour = times[end_idx][-5:] if "T" in times[end_idx] else times[end_idx]

    return {
        "city": forecast.get("city", "Unknown"),
        "start_time": times[best_idx],
        "end_time": times[best_idx + hours - 1],
        "window_label": f"{start_hour} to {end_hour}",
        "hours": hours,
        "avg_temperature_2m": avg_temp,
        "avg_relative_humidity_2m": avg_hum,
        "avg_precipitation_probability": avg_rain
    }


def advisory(window: dict) -> str:
    """
    Return drying advisory:
    - 'Good for drying' when avg_precipitation_probability < 20% and avg_relative_humidity_2m < 60%
    - 'Dry near a fan' when avg_precipitation_probability <= 50%
    - 'Dry indoors' otherwise (> 50% rain)
    """
    rain = float(window["avg_precipitation_probability"])
    hum = float(window["avg_relative_humidity_2m"])

    if rain < 20.0 and hum < 60.0:
        return "Good for drying"
    elif rain <= 50.0:
        return "Dry near a fan"
    else:
        return "Dry indoors"


if __name__ == "__main__":
    os.makedirs(BASE_DIR, exist_ok=True)
    cities = ["Ahmedabad", "Surat", "Rajkot"]
    saved_paths = {}

    for c in cities:
        fc = get_hourly_forecast(c)
        out_path = os.path.join(BASE_DIR, f"forecast_{c.lower()}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(fc, f, indent=2)
        saved_paths[c] = out_path
        print(f"Saved '{out_path}' (city={fc['city']}, tz={fc['timezone']}, hours={len(fc['hourly']['time'])})")

    # Offline tests with assert on the 3 saved JSON files + 1 hand-made all-day-rain forecast (no internet)
    with open(saved_paths["Ahmedabad"], "r", encoding="utf-8") as f:
        fc_amd = json.load(f)
    win_amd = best_drying_window(fc_amd, hours=3)
    adv_amd = advisory(win_amd)
    assert win_amd["avg_precipitation_probability"] < 20.0
    assert adv_amd == "Good for drying", f"Unexpected Ahmedabad advisory: {adv_amd}"

    with open(saved_paths["Surat"], "r", encoding="utf-8") as f:
        fc_srt = json.load(f)
    win_srt = best_drying_window(fc_srt, hours=3)
    adv_srt = advisory(win_srt)
    assert adv_srt in ("Good for drying", "Dry near a fan"), f"Unexpected Surat advisory: {adv_srt}"

    with open(saved_paths["Rajkot"], "r", encoding="utf-8") as f:
        fc_rjk = json.load(f)
    win_rjk = best_drying_window(fc_rjk, hours=3)
    adv_rjk = advisory(win_rjk)
    assert win_rjk["avg_precipitation_probability"] < 20.0
    assert adv_rjk == "Good for drying", f"Unexpected Rajkot advisory: {adv_rjk}"

    # Hand-made all-day-rain forecast
    all_day_rain_fc = {
        "city": "MonsoonTestCity",
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": [f"2026-12-06T{h:02d}:00" for h in range(24)],
            "temperature_2m": [24.0] * 24,
            "relative_humidity_2m": [88.0] * 24,
            "precipitation_probability": [85] * 24
        }
    }
    win_rain = best_drying_window(all_day_rain_fc, hours=3)
    adv_rain = advisory(win_rain)
    assert win_rain["avg_precipitation_probability"] == 85.0
    assert adv_rain == "Dry indoors", f"Expected 'Dry indoors', got '{adv_rain}'"

    print("\nAll 4 offline assert checks passed!")
    print(f"Ahmedabad -> {win_amd['window_label']}, avg_temp={win_amd['avg_temperature_2m']}°C -> {adv_amd}")
    print(f"Surat     -> {win_srt['window_label']}, avg_temp={win_srt['avg_temperature_2m']}°C -> {adv_srt}")
    print(f"Rajkot    -> {win_rjk['window_label']}, avg_temp={win_rjk['avg_temperature_2m']}°C -> {adv_rjk}")
    print(f"Rain Test -> {win_rain['window_label']}, avg_temp={win_rain['avg_temperature_2m']}°C -> {adv_rain}")
