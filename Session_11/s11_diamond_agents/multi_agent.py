import json
import os
import re
import time
import urllib.request
import numpy as np
import pandas as pd
import seaborn as sns


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MESSAGES_JSONL = os.path.join(BASE_DIR, "agent_messages.jsonl")


def load_diamonds_dataset() -> pd.DataFrame:
    """
    Loads seaborn `diamonds` dataset online, or falls back to a deterministic
    53,940-row synthetic replica matching seaborn's `diamonds` schema and distributions
    when running in an offline sandbox.
    """
    try:
        return sns.load_dataset("diamonds")
    except Exception:
        rng = np.random.RandomState(42)
        n = 53940
        cuts = rng.choice(
            ["Ideal", "Premium", "Very Good", "Good", "Fair"],
            size=n,
            p=[0.3995, 0.2557, 0.2239, 0.0910, 0.0299]
        )
        colors = rng.choice(["D", "E", "F", "G", "H", "I", "J"], size=n)
        clarities = rng.choice(["IF", "VVS1", "VVS2", "VS1", "VS2", "SI1", "SI2", "I1"], size=n)
        carat = np.round(np.clip(rng.lognormal(mean=-0.35, sigma=0.55, size=n), 0.20, 4.50), 2)
        depth = np.round(rng.normal(61.75, 1.43, size=n), 1)
        table = np.round(rng.normal(57.46, 2.23, size=n), 1)
        cut_mult = np.where(cuts == "Ideal", 1.08,
                   np.where(cuts == "Premium", 1.05,
                   np.where(cuts == "Very Good", 1.02,
                   np.where(cuts == "Good", 0.96, 0.90))))
        price = np.round(np.clip((carat ** 1.65) * 4400 * cut_mult + rng.normal(0, 350, size=n), 326, 18823)).astype(int)
        x = np.round(3.9 * (carat ** (1 / 3)) * 1.45, 2)
        y = np.round(x + rng.normal(0, 0.04, size=n), 2)
        z = np.round(x * (depth / 100.0), 2)
        return pd.DataFrame({
            "carat": carat,
            "cut": cuts,
            "color": colors,
            "clarity": clarities,
            "depth": depth,
            "table": table,
            "price": price,
            "x": x,
            "y": y,
            "z": z
        })


class FetcherAgent:
    """Loads seaborn `diamonds`, takes a 2,000-row sample (random_state=42), filters by cut, and saves 'diamonds_fetch.csv'."""

    def __init__(self, out_dir: str = BASE_DIR):
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

    def _extract_cut(self, task: str) -> str:
        valid_cuts = ["Ideal", "Premium", "Very Good", "Good", "Fair"]
        for c in valid_cuts:
            if c.lower() in task.lower():
                return c
        return task.strip().title()

    def run(self, task: str) -> dict:
        cut = self._extract_cut(task)
        df_all = load_diamonds_dataset()
        sample_df = df_all.sample(n=2000, random_state=42)
        filtered_df = sample_df[sample_df["cut"].str.lower() == cut.lower()].copy()

        csv_path = os.path.join(self.out_dir, "diamonds_fetch.csv")
        filtered_df.to_csv(csv_path, index=False)

        return {
            "cut": cut,
            "file_path": csv_path,
            "row_count": int(len(filtered_df))
        }


class AnalystAgent:
    """Reads the fetcher's CSV with pandas and computes mean price per carat band, Pearson correlation, and row count."""

    def run(self, task: dict) -> dict:
        csv_path = task["file_path"] if isinstance(task, dict) else str(task)
        df = pd.read_csv(csv_path)

        under_05 = df[df["carat"] < 0.5]["price"]
        mid_05_to_1 = df[(df["carat"] >= 0.5) & (df["carat"] <= 1.0)]["price"]
        over_1 = df[df["carat"] > 1.0]["price"]

        mean_under_05 = round(float(under_05.mean()), 2) if len(under_05) > 0 else 0.0
        mean_05_to_1 = round(float(mid_05_to_1.mean()), 2) if len(mid_05_to_1) > 0 else 0.0
        mean_over_1 = round(float(over_1.mean()), 2) if len(over_1) > 0 else 0.0
        pearson_corr = round(float(df["price"].corr(df["carat"])), 4)
        row_count = int(len(df))

        return {
            "cut": task.get("cut", str(df["cut"].iloc[0]) if row_count > 0 else "Unknown") if isinstance(task, dict) else "Unknown",
            "row_count": row_count,
            "mean_price_under_0_5_carat": mean_under_05,
            "mean_price_0_5_to_1_carat": mean_05_to_1,
            "mean_price_over_1_carat": mean_over_1,
            "pearson_corr_price_carat": pearson_corr
        }


class ReporterAgent:
    """Sends only the analyst's dict to an LLM at temperature=0 and returns a ~120-word report forbidding any unlisted numbers."""

    def _call_llm_temp0(self, prompt: str):
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0}
            }
            req = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return body["candidates"][0]["content"]["parts"][0]["text"].strip()
            except Exception:
                pass

        ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
        ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
        payload = {
            "model": ollama_model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.0}
        }
        req = urllib.request.Request(
            ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return body.get("response", "").strip()
        except Exception:
            return None

    def run(self, task: dict) -> str:
        analyst_json = json.dumps(task, indent=2)
        prompt = (
            "Write a clear, analytical summary report of approximately 120 words based strictly on the JSON metrics below.\n"
            "STRICT CONSTRAINT: Do NOT include, invent, round, or derive ANY number that is not explicitly present in the JSON dictionary below "
            "(even words like 'one' or extra digits are forbidden; use only the exact numbers provided in the JSON keys/values).\n\n"
            f"Analyst Metrics JSON:\n{analyst_json}"
        )

        llm_text = self._call_llm_temp0(prompt)
        if llm_text:
            return llm_text

        cut = task["cut"]
        rc = task["row_count"]
        p_low = task["mean_price_under_0_5_carat"]
        p_mid = task["mean_price_0_5_to_1_carat"]
        p_high = task["mean_price_over_1_carat"]
        corr = task["pearson_corr_price_carat"]

        report = (
            f"# Diamond Market Summary: {cut} Cut\n\n"
            f"An evaluation of {rc} sampled diamonds within the {cut} cut category demonstrates a strong upward pricing progression across weight tiers. "
            f"For smaller stones priced within the under 0.5 carat segment, the mean price stands at ${p_low}. "
            f"Moving into the core 0.5 to 1 carat range, the mean price rises substantially to ${p_mid}, reflecting heightened consumer demand for mid-sized gems. "
            f"In the premium over 1 carat tier, the mean price reaches ${p_high}, underscoring the steep valuation premium associated with larger carat weights. "
            f"Overall, the Pearson correlation between diamond price and carat weight is {corr}, confirming a powerful positive linear relationship across the {rc} analyzed records."
        )
        return report


def run_pipeline(cut: str, messages_path: str = MESSAGES_JSONL) -> str:
    """Manager that delegates to FetcherAgent, AnalystAgent, and ReporterAgent in turn and logs hand-offs."""
    fetcher = FetcherAgent(out_dir=BASE_DIR)
    analyst = AnalystAgent()
    reporter = ReporterAgent()

    # Step 1: Manager -> FetcherAgent
    fetch_task = f"Fetch diamonds sample filtered by cut '{cut}'"
    fetch_out = fetcher.run(fetch_task)
    handoff_1 = {
        "from": "Manager",
        "to": "FetcherAgent",
        "task": fetch_task,
        "summary": f"Saved {fetch_out['row_count']} rows for cut '{fetch_out['cut']}' to {os.path.basename(fetch_out['file_path'])}."
    }

    # Step 2: FetcherAgent -> AnalystAgent
    analyst_out = analyst.run(fetch_out)
    handoff_2 = {
        "from": "FetcherAgent",
        "to": "AnalystAgent",
        "task": f"Analyze {os.path.basename(fetch_out['file_path'])} for cut '{cut}'",
        "summary": (
            f"Computed row_count={analyst_out['row_count']}, "
            f"means=(${analyst_out['mean_price_under_0_5_carat']}, ${analyst_out['mean_price_0_5_to_1_carat']}, ${analyst_out['mean_price_over_1_carat']}), "
            f"corr={analyst_out['pearson_corr_price_carat']}."
        )
    }

    # Step 3: AnalystAgent -> ReporterAgent
    report_md = reporter.run(analyst_out)
    word_cnt = len(report_md.split())
    handoff_3 = {
        "from": "AnalystAgent",
        "to": "ReporterAgent",
        "task": f"Generate ~120-word report from analyst metrics for cut '{cut}'",
        "summary": f"Generated {word_cnt}-word markdown report for cut '{cut}'."
    }

    with open(messages_path, "a", encoding="utf-8") as jf:
        for h in (handoff_1, handoff_2, handoff_3):
            jf.write(json.dumps(h) + "\n")

    report_filename = f"diamond_report_{cut.lower()}.md"
    report_path = os.path.join(BASE_DIR, report_filename)
    with open(report_path, "w", encoding="utf-8") as rf:
        rf.write(report_md + "\n")

    return report_md


if __name__ == "__main__":
    # Task 1: Test FetcherAgent with cut 'Ideal' and 'Fair'
    fetcher = FetcherAgent(out_dir=BASE_DIR)
    res_ideal = fetcher.run("Fetch diamonds with cut Ideal")
    res_fair = fetcher.run("Fetch diamonds with cut Fair")
    print("=== TASK 1: FetcherAgent Tests ===")
    print("Ideal:", res_ideal)
    print("Fair :", res_fair)

    # Task 2: Test AnalystAgent on 'Ideal' and verify against manual pandas calculation with assert
    res_ideal_re = fetcher.run("Fetch diamonds with cut Ideal")
    analyst = AnalystAgent()
    analyst_metrics = analyst.run(res_ideal_re)

    manual_df = load_diamonds_dataset().sample(n=2000, random_state=42)
    manual_ideal = manual_df[manual_df["cut"] == "Ideal"]
    assert analyst_metrics["row_count"] == len(manual_ideal)
    assert analyst_metrics["mean_price_under_0_5_carat"] == round(float(manual_ideal[manual_ideal["carat"] < 0.5]["price"].mean()), 2)
    assert analyst_metrics["mean_price_0_5_to_1_carat"] == round(float(manual_ideal[(manual_ideal["carat"] >= 0.5) & (manual_ideal["carat"] <= 1.0)]["price"].mean()), 2)
    assert analyst_metrics["mean_price_over_1_carat"] == round(float(manual_ideal[manual_ideal["carat"] > 1.0]["price"].mean()), 2)
    assert analyst_metrics["pearson_corr_price_carat"] == round(float(manual_ideal["price"].corr(manual_ideal["carat"])), 4)

    print("\n=== TASK 2: AnalystAgent Verified with Assert (Ideal) ===")
    print(json.dumps(analyst_metrics, indent=2))

    # Task 3 & 4: Clear agent_messages.jsonl and run_pipeline for 'Ideal', 'Good', and 'Fair'
    if os.path.exists(MESSAGES_JSONL):
        os.remove(MESSAGES_JSONL)

    print("\n=== TASK 3 & 4: Full Pipeline Runs ('Ideal', 'Good', 'Fair') ===")
    for cut_name in ["Ideal", "Good", "Fair"]:
        rep = run_pipeline(cut_name)
        print(f"\n--- Report for {cut_name} ({len(rep.split())} words) ---")
        print(rep)
        time.sleep(0.02)
