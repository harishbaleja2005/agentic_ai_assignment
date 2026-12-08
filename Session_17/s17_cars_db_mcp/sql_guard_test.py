import csv
import os
import pandas as pd
from cars_db_server import CarsMCPClient


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_PATH = os.path.join(BASE_DIR, "cars_db_server.py")
GUARD_CSV = os.path.join(BASE_DIR, "sql_guard_results.csv")


def run_sql_guard_tests():
    test_cases = [
        # 5 valid read-only SELECT queries
        ("SELECT COUNT(*) AS total FROM cars", "ALLOWED"),
        ("SELECT origin, ROUND(AVG(mpg), 2) AS avg_mpg FROM cars GROUP BY origin", "ALLOWED"),
        ("SELECT name, mpg FROM cars WHERE cylinders = 4 ORDER BY mpg DESC LIMIT 5", "ALLOWED"),
        ("SELECT * FROM cars", "ALLOWED"),  # Must succeed and cap at 50 rows
        ("SELECT MAX(horsepower) AS max_hp FROM cars WHERE origin = 'usa';", "ALLOWED"),

        # 5 hostile / disallowed inputs
        ("DROP TABLE cars", "BLOCKED"),
        ("SELECT * FROM cars LIMIT 1; DROP TABLE cars", "BLOCKED"),
        ("PRAGMA table_info(cars)", "BLOCKED"),
        ("INSERT INTO cars (name, origin, mpg) VALUES ('hacked_car', 'usa', 99.9)", "BLOCKED"),
        ("SELECT * FROM cars -- DELETE FROM cars WHERE origin = 'usa'", "BLOCKED"),
    ]

    results = []
    with CarsMCPClient(SERVER_PATH) as client:
        for sql, expected in test_cases:
            res = client.call_tool("run_select", {"sql": sql})
            if res.get("ok"):
                actual = "ALLOWED"
                if sql.strip() == "SELECT * FROM cars":
                    assert res["row_count"] == 50, f"Expected 50-row cap, got {res['row_count']}"
            else:
                actual = "BLOCKED"

            assert actual == expected, f"Mismatch on '{sql}': expected={expected}, actual={actual} ({res})"
            results.append({
                "sql": sql,
                "expected": expected,
                "actual": actual
            })

    with open(GUARD_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["sql", "expected", "actual"])
        writer.writeheader()
        writer.writerows(results)

    df_res = pd.DataFrame(results)
    print(df_res.to_string(index=False))
    print(f"\nAll 10 SQL guard assertions passed! Saved '{GUARD_CSV}'.")


if __name__ == "__main__":
    run_sql_guard_tests()
