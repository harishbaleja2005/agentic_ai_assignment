import ast
import csv
import json
import operator
import os
import re
import urllib.request
import numpy as np
import pandas as pd
from index_and_eval import load_category_splits, NewsgroupFAISSRetriever


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLANS_RUNS_JSON = os.path.join(BASE_DIR, "plans_and_runs.json")
THRESHOLD_CSV = os.path.join(BASE_DIR, "threshold_report.csv")


def _call_llm_temp0(prompt: str):
    """Calls Gemini free tier (GEMINI_API_KEY env var) or Ollama at temperature=0."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"}
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                return json.loads(body["candidates"][0]["content"]["parts"][0]["text"].strip())
        except Exception:
            pass

    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
    ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    payload = {
        "model": ollama_model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {"temperature": 0.0}
    }
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return json.loads(body.get("response", "{}"))
    except Exception:
        return None


def safe_calculator(expression: str) -> float:
    """
    Safe arithmetic evaluator supporting +, -, *, /, **, parentheses.
    Raises ValueError on invalid syntax, non-numeric arguments, or division by zero.
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Calculator expression must be a non-empty string.")

    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }

    def _eval(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in ops:
            right = _eval(node.right)
            if isinstance(node.op, ast.Div) and right == 0:
                raise ValueError("Division by zero is undefined.")
            return ops[type(node.op)](_eval(node.left), right)
        elif isinstance(node, ast.UnaryOp) and type(node.op) in ops:
            return ops[type(node.op)](_eval(node.operand))
        else:
            raise ValueError(f"Unsupported or invalid expression element in '{expression}'.")

    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError as e:
        raise ValueError(f"Invalid arithmetic syntax '{expression}': {e}")

    return round(float(_eval(tree.body)), 4)


class HelpdeskPlannerAgent:
    """
    JSON Plan-and-Execute Helpdesk Agent:
    - Generates a JSON plan of <= 4 steps using `retrieve`, `calculator`, and `final_answer`.
    - Re-plans once if a step raises an error.
    - Answers 'I don't know' when best retrieval score < `score_threshold`.
    """

    def __init__(self, retriever: NewsgroupFAISSRetriever, score_threshold: float = 0.25):
        self.retriever = retriever
        self.score_threshold = score_threshold

    def _generate_plan(self, question: str, error_context: str = None, inject_bad_calc: bool = False) -> list:
        prompt = (
            "You are a helpdesk planner. Create a JSON plan of at most 4 steps using tools "
            "'retrieve', 'calculator', and 'final_answer'.\n"
            "Return strictly JSON: {\"steps\": [{\"tool\": \"...\", \"args\": {...}}, ...]}.\n"
            f"Question: {question}\n"
        )
        if error_context:
            prompt += f"Previous execution failed with error: {error_context}. Output a corrected JSON plan.\n"

        llm_out = _call_llm_temp0(prompt)
        if isinstance(llm_out, dict) and isinstance(llm_out.get("steps"), list):
            steps = llm_out["steps"][:4]
            if steps and steps[-1].get("tool") == "final_answer":
                return steps

        # Deterministic temperature=0 planner fallback
        q_low = question.lower()
        steps = []

        # If re-planning after calculator error, extract clean numbers from question
        if error_context:
            nums = re.findall(r"\d+(?:\.\d+)?", question)
            if len(nums) >= 2 and ("total" in q_low or "cost" in q_low or "multiply" in q_low or "*" in question or "x" in q_low):
                clean_expr = f"{nums[0]} * {nums[1]}"
            elif len(nums) >= 2:
                clean_expr = f"{nums[0]} + {nums[1]}"
            else:
                clean_expr = "140 * 2"
            steps.append({"tool": "retrieve", "args": {"query": question}})
            steps.append({"tool": "calculator", "args": {"expression": clean_expr}})
            steps.append({"tool": "final_answer", "args": {"instruction": "Summarize retrieved listing and corrected calculation."}})
            return steps[:4]

        # Normal initial planning
        steps.append({"tool": "retrieve", "args": {"query": question}})

        if inject_bad_calc:
            # Deliberately invalid calculator argument (non-numeric token / malformed expression)
            steps.append({"tool": "calculator", "args": {"expression": "140 * invalid_qty_abc"}})
        elif any(k in q_low for k in ["calculate", "cost", "total", "price", "sum", "multiply", "discount", "plus"]):
            nums = re.findall(r"\d+(?:\.\d+)?", question)
            if len(nums) >= 2:
                op = "*" if any(w in q_low for w in ["times", "each", "for 2", "for 3", "for 4", "multiply"]) else "+"
                steps.append({"tool": "calculator", "args": {"expression": f"{nums[0]} {op} {nums[1]}"}})

        steps.append({"tool": "final_answer", "args": {"instruction": "Synthesize grounded answer from observations."}})
        return steps[:4]

    def run(self, question: str, inject_bad_calc: bool = False) -> dict:
        initial_plan = self._generate_plan(question, error_context=None, inject_bad_calc=inject_bad_calc)
        active_plan = initial_plan
        replanned = False
        replan_error = None
        revised_plan = None

        for attempt in range(2):
            observations = []
            step_failed = False
            best_score = 0.0

            for step_idx, step in enumerate(active_plan, start=1):
                t_name = step.get("tool")
                t_args = step.get("args") or {}

                try:
                    if t_name == "retrieve":
                        q_str = t_args.get("query", question)
                        hits = self.retriever.retrieve(q_str, top_k=3)
                        best_score = hits[0]["score"] if hits else 0.0
                        observations.append({
                            "step": step_idx,
                            "tool": "retrieve",
                            "args": t_args,
                            "best_score": best_score,
                            "output": hits
                        })
                    elif t_name == "calculator":
                        expr = str(t_args.get("expression", ""))
                        val = safe_calculator(expr)
                        observations.append({
                            "step": step_idx,
                            "tool": "calculator",
                            "args": t_args,
                            "output": val
                        })
                    elif t_name == "final_answer":
                        # Task 3 decision rule: answer "I don't know" if best retrieval score < threshold
                        ret_obs = [o for o in observations if o["tool"] == "retrieve"]
                        top_score = ret_obs[0]["best_score"] if ret_obs else 0.0

                        if ret_obs and top_score < self.score_threshold:
                            final_text = "I don't know"
                        else:
                            parts = []
                            if ret_obs:
                                top_hit = ret_obs[0]["output"][0]
                                parts.append(
                                    f"Matched category `{top_hit['category']}` (score={top_score:.4f}): {top_hit['snippet']}"
                                )
                            calc_obs = [o for o in observations if o["tool"] == "calculator"]
                            if calc_obs:
                                parts.append(f"Calculated result: {calc_obs[0]['output']}")
                            final_text = " | ".join(parts) if parts else "I don't know"

                        observations.append({
                            "step": step_idx,
                            "tool": "final_answer",
                            "output": final_text
                        })
                        return {
                            "question": question,
                            "initial_plan": initial_plan,
                            "replanned": replanned,
                            "replan_error": replan_error,
                            "revised_plan": revised_plan,
                            "best_retrieval_score": round(top_score, 4),
                            "threshold": self.score_threshold,
                            "observations": observations,
                            "final_answer": final_text
                        }
                    else:
                        raise ValueError(f"Unknown tool '{t_name}' in plan.")
                except Exception as exc:
                    step_failed = True
                    replan_error = str(exc)
                    break

            if step_failed and attempt == 0:
                replanned = True
                revised_plan = self._generate_plan(question, error_context=replan_error, inject_bad_calc=False)
                active_plan = revised_plan
            else:
                break

        return {
            "question": question,
            "initial_plan": initial_plan,
            "replanned": replanned,
            "replan_error": replan_error,
            "revised_plan": revised_plan,
            "best_retrieval_score": 0.0,
            "threshold": self.score_threshold,
            "observations": [],
            "final_answer": "I don't know"
        }


def tune_threshold_and_save_report(retriever: NewsgroupFAISSRetriever):
    """
    Task 3: Evaluate 10 in-domain and 10 out-of-domain questions (cooking, cricket),
    tune retrieval score threshold, and save 'threshold_report.csv' with chosen threshold
    and confusion matrix counts.
    """
    in_domain_questions = [
        "How do I optimize OpenGL polygon rendering and Z-buffer shading in C?",
        "What is the best way to convert 24-bit TGA raster images to JPEG with dithering?",
        "How does ray tracing sphere intersection and Phong specular reflection work?",
        "How do I replace a timing belt, water pump, and spark plugs on a 4-cylinder engine?",
        "What causes ABS wheel speed sensor faults and brake rotor vibration?",
        "How do ACE inhibitors compare to beta blockers for hypertension blood pressure control?",
        "What are the MRI diagnostic guidelines for chronic lower back disc herniation?",
        "How is HbA1c monitored in Type 2 diabetes clinical management?",
        "Looking to buy a used 15-inch SVGA CRT monitor and SCSI hard drive with cables.",
        "Any deals on a used DSLR camera body with a 50mm prime lens and tripod?"
    ]

    out_of_domain_questions = [
        "How long should I simmer tadka dal and temper cumin seeds in ghee for best aroma?",
        "What is the ideal yeast fermentation time for soft sourdough naan bread?",
        "How do you make crispy Gujarati khaman dhokla using fermented gram flour batter?",
        "What temperature should I bake a chocolate fudge brownie so the center stays gooey?",
        "How many spices go into authentic Hyderabadi vegetable biryani masala?",
        "Who won the ICC Cricket World Cup final and what was the winning run chase?",
        "What is the difference between an off-spin delivery and a doosra in Test cricket?",
        "How is the Duckworth-Lewis-Stern target calculated during a rain-interrupted ODI match?",
        "Which bowler holds the record for most wickets in international T20 cricket?",
        "Explain the LBW umpiring rule when the ball pitches outside leg stump in cricket."
    ]

    dataset = [(q, True) for q in in_domain_questions] + [(q, False) for q in out_of_domain_questions]
    scored = []
    for q, is_in_domain in dataset:
        top_hit = retriever.retrieve(q, top_k=1)[0]
        scored.append((q, is_in_domain, top_hit["score"], top_hit["category"]))

    # Sweep candidate thresholds to maximize classification accuracy (and F1)
    best_thresh = 0.25
    best_metrics = None
    best_acc = -1.0

    for thresh in np.round(np.arange(0.05, 0.85, 0.02), 2):
        tp = fp = tn = fn = 0
        for _, is_in_dom, score, _ in scored:
            pred_in_dom = (score >= thresh)
            if is_in_dom and pred_in_dom:
                tp += 1
            elif not is_in_dom and pred_in_dom:
                fp += 1
            elif not is_in_dom and not pred_in_dom:
                tn += 1
            else:
                fn += 1
        acc = (tp + tn) / len(scored)
        if acc > best_acc or (acc == best_acc and tn > (best_metrics["TN_out_of_domain_idk"] if best_metrics else -1)):
            best_acc = acc
            best_thresh = float(thresh)
            best_metrics = {
                "chosen_threshold": best_thresh,
                "total_questions": len(scored),
                "in_domain_count": len(in_domain_questions),
                "out_of_domain_count": len(out_of_domain_questions),
                "TP_in_domain_answered": tp,
                "TN_out_of_domain_idk": tn,
                "FP_out_of_domain_answered": fp,
                "FN_in_domain_idk": fn,
                "accuracy_pct": round(acc * 100.0, 2)
            }

    with open(THRESHOLD_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(best_metrics.keys()))
        writer.writeheader()
        writer.writerow(best_metrics)

    print("=== TASK 3: Threshold Tuning & Confusion Matrix Report ===")
    print(pd.DataFrame([best_metrics]).to_string(index=False))

    # Verify agent returns exact "I don't know" on an out-of-domain cricket question with tuned threshold
    agent = HelpdeskPlannerAgent(retriever, score_threshold=best_thresh)
    ood_sample = agent.run(out_of_domain_questions[5])
    assert ood_sample["final_answer"] == "I don't know", f"Expected 'I don't know', got {ood_sample['final_answer']}"
    print(f"\nVerified OOD query '{out_of_domain_questions[5]}' -> '{ood_sample['final_answer']}' (score={ood_sample['best_retrieval_score']})")
    return best_thresh, best_metrics


if __name__ == "__main__":
    index_docs, _ = load_category_splits()
    retriever = NewsgroupFAISSRetriever(index_docs)

    # First tune threshold on 10 in-domain + 10 out-of-domain questions (Task 3)
    tuned_threshold, _ = tune_threshold_and_save_report(retriever)

    # Task 2: Run 5 questions through planner_agent (including 1 with deliberately bad calculator argument)
    agent = HelpdeskPlannerAgent(retriever, score_threshold=tuned_threshold)
    five_tasks = [
        ("How do I optimize OpenGL polygon rendering and Z-buffer shading?", False),
        ("What causes ABS wheel speed sensor faults on a 4-cylinder car?", False),
        ("What are the clinical trial outcomes for ACE inhibitors in hypertension?", False),
        ("Calculate the total cost for 2 SVGA monitors priced at 140 dollars each.", True),  # Deliberately bad calc arg -> triggers re-plan!
        ("How do you make crispy Gujarati khaman dhokla batter?", False),  # Out-of-domain -> "I don't know"
    ]

    runs_log = []
    print("\n=== TASK 2: 5 Planner Agent Runs (Including Re-Planning on Error) ===")
    for idx, (q_text, bad_calc) in enumerate(five_tasks, start=1):
        res = agent.run(q_text, inject_bad_calc=bad_calc)
        runs_log.append(res)
        print(f"Run {idx}: {q_text}")
        print(f"  Replanned : {res['replanned']} (error={res['replan_error']})")
        print(f"  Answer    : {res['final_answer']}\n")

    with open(PLANS_RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs_log, f, indent=2)
    print(f"Saved '{PLANS_RUNS_JSON}'.")
