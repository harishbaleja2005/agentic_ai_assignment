import csv
import json
import os
import pandas as pd
from vision_agent import (
    LABELS_CSV,
    HOME_INVENTORY_CSV,
    TRACES_JSONL,
    VISION_RESULTS_CSV,
    run_vision_pipeline,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_TABLE_CSV = os.path.join(BASE_DIR, "agent_eval_table.csv")


def compute_metrics_from_files(labels_csv: str, inventory_csv: str, traces_jsonl: str, variant_name: str) -> dict:
    """
    Reads 'labels.csv', 'home_inventory.csv', and 'traces.jsonl' to compute:
    - accuracy
    - task_completion_rate (a row logged in home_inventory.csv with the correct object)
    - mean_steps_per_run
    - runs_with_repeated_tool_call
    """
    df_labels = pd.read_csv(labels_csv)
    df_inv = pd.read_csv(inventory_csv)

    traces = []
    with open(traces_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                traces.append(json.loads(line))

    total_cases = len(df_labels)

    # Accuracy from trace predictions vs ground-truth labels
    gt_map = dict(zip(df_labels["filename"].str.strip(), df_labels["true_object"].str.strip()))
    pred_map = {t["photo_name"]: t["predicted_object"] for t in traces}
    correct_preds = sum(1 for fn, true_o in gt_map.items() if pred_map.get(fn) == true_o)
    accuracy = round(correct_preds / max(total_cases, 1), 4)

    # Task completion rate: row logged in home_inventory.csv matching photo_name AND true_object
    logged_pairs = set(zip(df_inv["photo_name"].str.strip(), df_inv["object"].str.strip()))
    completed_tasks = sum(1 for fn, true_o in gt_map.items() if (fn, true_o) in logged_pairs)
    task_completion_rate = round(completed_tasks / max(total_cases, 1), 4)

    # Trace metrics: mean steps per run & runs with a repeated tool call
    step_counts = [len(t.get("steps", [])) for t in traces]
    mean_steps = round(sum(step_counts) / max(len(step_counts), 1), 2)

    repeated_runs = 0
    for t in traces:
        tools_used = [s["tool"] for s in t.get("steps", [])]
        if len(tools_used) != len(set(tools_used)):
            repeated_runs += 1

    return {
        "prompt_variant": variant_name,
        "total_runs": total_cases,
        "accuracy": accuracy,
        "task_completion_rate": task_completion_rate,
        "mean_steps_per_run": mean_steps,
        "runs_with_repeated_tool_call": repeated_runs
    }


if __name__ == "__main__":
    eval_rows = []

    # Run Variant 1 ('v1_concise') and evaluate
    run_vision_pipeline(prompt_variant="v1_concise", pause_sec=0.01)
    metrics_v1 = compute_metrics_from_files(LABELS_CSV, HOME_INVENTORY_CSV, TRACES_JSONL, "v1_concise")
    eval_rows.append(metrics_v1)

    # Run Variant 2 ('v2_detailed') and evaluate (leaves final CSVs/traces with v2_detailed)
    run_vision_pipeline(prompt_variant="v2_detailed", pause_sec=0.01)
    metrics_v2 = compute_metrics_from_files(LABELS_CSV, HOME_INVENTORY_CSV, TRACES_JSONL, "v2_detailed")
    eval_rows.append(metrics_v2)

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(EVAL_TABLE_CSV, index=False)

    print("\n=== TASK 3: Agent Evaluation Comparison Table ===")
    print(df_eval.to_string(index=False))
    print(f"\nSaved '{EVAL_TABLE_CSV}'.")
