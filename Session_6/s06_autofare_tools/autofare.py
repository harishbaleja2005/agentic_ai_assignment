import math


def estimate_fare(distance_km: float, waiting_minutes: int = 0, is_night: bool = False) -> int:
    """
    Estimate Ahmedabad auto-rickshaw fare in INR:
    - Base fare: Rs 30 for the first 1.5 km
    - Extra distance: Rs 14 per km beyond 1.5 km
    - Waiting charge: Rs 2 per waiting minute
    - Night surcharge: +25% on subtotal if is_night is True
    - Rounded to the nearest rupee
    """
    if distance_km < 0 or waiting_minutes < 0:
        raise ValueError("distance_km and waiting_minutes must be non-negative")

    extra_km = max(0.0, float(distance_km) - 1.5)
    subtotal = 30.0 + (14.0 * extra_km) + (2.0 * int(waiting_minutes))
    if is_night:
        subtotal *= 1.25
    # Standard half-up rounding to nearest rupee
    return int(math.floor(subtotal + 0.5))


def split_fare(total: float, riders: int) -> float:
    """Split a total auto-rickshaw fare equally among `riders` passengers."""
    if riders <= 0:
        raise ValueError("riders must be at least 1")
    return round(float(total) / int(riders), 2)


def tip_suggestion(total: float) -> int:
    """Suggest a driver tip of 5% of total fare, with a minimum of Rs 5."""
    if total < 0:
        raise ValueError("total must be non-negative")
    return max(5, int(math.floor(float(total) * 0.05 + 0.5)))


if __name__ == "__main__":
    # Verify 6 cases with assert
    # Case 1: Minimum distance (<= 1.5 km), daytime, no waiting -> Rs 30
    assert estimate_fare(1.2, 0, False) == 30, "Case 1 failed"

    # Case 2: 7.2 km, 6 min waiting, night -> (30 + 5.7*14 + 12) * 1.25 = 121.8 * 1.25 = 152.25 -> 152
    assert estimate_fare(7.2, 6, True) == 152, "Case 2 failed"

    # Case 3: 5.0 km, 3 min waiting, daytime -> 30 + 3.5*14 + 6 = 85
    assert estimate_fare(5.0, 3, False) == 85, "Case 3 failed"

    # Case 4: Split fare among 3 riders -> 152 / 3 = 50.67
    assert split_fare(152, 3) == 50.67, "Case 4 failed"

    # Case 5: Tip suggestion on small fare (Rs 60 -> 5% is 3 -> minimum Rs 5)
    assert tip_suggestion(60) == 5, "Case 5 failed"

    # Case 6: Tip suggestion on larger fare (Rs 240 -> 5% is Rs 12)
    assert tip_suggestion(240) == 12, "Case 6 failed"

    print("All 6 assert test cases passed successfully!")
    print(f"Sample 7.2 km night ride (6 min wait): Rs {estimate_fare(7.2, 6, True)}")
    print(f"Split Rs 152 among 3 riders: Rs {split_fare(152, 3)} each")
    print(f"Tip on Rs 60: Rs {tip_suggestion(60)} | Tip on Rs 240: Rs {tip_suggestion(240)}")
