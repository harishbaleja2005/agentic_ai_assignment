import csv
import json
import os
import pandas as pd
from expense_agent import process_expense, start_mock_zap_background, EXPENSES_CSV, SHEET_CSV


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_CASES_CSV = os.path.join(BASE_DIR, "eval_cases.csv")
TRACES_JSONL = os.path.join(BASE_DIR, "traces.jsonl")
EVAL_SUMMARY_CSV = os.path.join(BASE_DIR, "eval_summary.csv")


def create_eval_cases():
    cases = [
        {"case_id": "TC01", "input_type": "image", "input_value": "bill_01.jpg", "expected_total_inr": 1125.0},
        {"case_id": "TC02", "input_type": "image", "input_value": "bill_02.jpg", "expected_total_inr": 650.0},
        {"case_id": "TC03", "input_type": "image", "input_value": "bill_03.jpg", "expected_total_inr": 590.0},
        {"case_id": "TC04", "input_type": "audio", "input_value": "voice_01.wav", "expected_total_inr": 120.0},
        {"case_id": "TC05", "input_type": "audio", "input_value": "voice_02.wav", "expected_total_inr": 450.0},
        {"case_id": "TC06", "input_type": "audio", "input_value": "voice_03.wav", "expected_total_inr": 280.0},
        {"case_id": "TC07", "input_type": "text", "input_value": "spent 120 rupees on auto yesterday", "expected_total_inr": 120.0},
        {"case_id": "TC08", "input_type": "text", "input_value": "Paid 340 rupees at Apna Kirana for milk and groceries", "expected_total_inr": 340.0},
        {"case_id": "TC09", "input_type": "text", "input_value": "Spent 799 rupees for broadband wifi bill recharge", "expected_total_inr": 799.0},
        {"case_id": "TC10", "input_type": "text", "input_value": "Lunch thali at Gordhan Thal cost 420 rupees", "expected_total_inr": 420.0},
    ]
    with open(EVAL_CASES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "input_type", "input_value", "expected_total_inr"])
        writer.writeheader()
        writer.writerows(cases)
    return cases


if __name__ == "__main__":
    cases = create_eval_cases()

    # Reset logs for clean 10-case evaluation run
    for p in (EXPENSES_CSV, SHEET_CSV, TRACES_JSONL):
        if os.path.exists(p):
            os.remove(p)

    hook_url = start_mock_zap_background(port=5056)

    exact_matches = 0
    completed_runs = 0
    total_tool_calls = 0

    with open(TRACES_JSONL, "w", encoding="utf-8") as tf:
        for c in cases:
            inp_type = c["input_type"]
            inp_val = os.path.join(BASE_DIR, c["input_value"]) if inp_type in ("image", "audio") else c["input_value"]

            res = process_expense(inp_type, inp_val, post_to_zap=True, webhook_url=hook_url)
            pred_total = float(res["extracted"]["total_inr"])
            exp_total = float(c["expected_total_inr"])
            is_exact = abs(pred_total - exp_total) < 1e-6

            if is_exact:
                exact_matches += 1
            if res["reached_sheet"]:
                completed_runs += 1
            total_tool_calls += res["tool_call_count"]

            trace_record = {
                "case_id": c["case_id"],
                "input_type": inp_type,
                "input_value": c["input_value"],
                "expected_total_inr": exp_total,
                "predicted_total_inr": pred_total,
                "exact_match": is_exact,
                "reached_sheet": res["reached_sheet"],
                "tool_call_count": res["tool_call_count"],
                "tool_calls": res["tool_calls"]
            }
            tf.write(json.dumps(trace_record) + "\n")

    # Verify rows actually landed in 'sheet_rows.csv'
    df_sheet = pd.read_csv(SHEET_CSV)
    n_cases = len(cases)
    accuracy = round(exact_matches / n_cases, 4)
    completion_rate = round(min(len(df_sheet), completed_runs) / n_cases, 4)
    avg_tool_calls = round(total_tool_calls / n_cases, 2)

    summary_row = {
        "accuracy": accuracy,
        "task_completion_rate": completion_rate,
        "avg_tool_calls_per_case": avg_tool_calls
    }
    with open(EVAL_SUMMARY_CSV, "w", newline="", encoding="utf-8") as sf:
        writer = csv.DictWriter(sf, fieldnames=["accuracy", "task_completion_rate", "avg_tool_calls_per_case"])
        writer.writeheader()
        writer.writerow(summary_row)

    print("=== TASK 4: 10-Case Multimodal Evaluation Summary ===")
    print(f"Accuracy (exact total match)            : {accuracy * 100:.1f}% ({exact_matches}/{n_cases})")
    print(f"Task Completion Rate (in sheet_rows.csv): {completion_rate * 100:.1f}% ({len(df_sheet)}/{n_cases})")
    print(f"Average Tool Calls per Case             : {avg_tool_calls}")
    print(f"Saved '{EVAL_CASES_CSV}', '{TRACES_JSONL}', and '{EVAL_SUMMARY_CSV}'.")
