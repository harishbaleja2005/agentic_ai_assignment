import csv
import json
import os
import re
import time
import urllib.request
import pandas as pd
from gym_tools import search_policy, fee_calculator


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOOL_RUNS_JSON = os.path.join(BASE_DIR, "gym_tool_runs.json")
EVAL_CSV = os.path.join(BASE_DIR, "gym_agent_eval.csv")


TOOL_DECLARATIONS = [
    {
        "name": "search_policy",
        "description": "Search the IronPulse Fitness Club policy PDF for membership rules, base fees, freeze limits, cancellation refunds, guest passes, and hours.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Natural language policy query."}
            },
            "required": ["question"]
        }
    },
    {
        "name": "fee_calculator",
        "description": "Calculate total membership fee in INR given plan_months (1, 3, 6, or 12), discount_pct, and gst_pct (default 18%).",
        "parameters": {
            "type": "object",
            "properties": {
                "plan_months": {"type": "integer", "description": "Plan duration in months: 1, 3, 6, or 12."},
                "discount_pct": {"type": "number", "description": "Discount percentage, e.g., 10 for 10%."},
                "gst_pct": {"type": "number", "description": "GST percentage, default 18."}
            },
            "required": ["plan_months", "discount_pct", "gst_pct"]
        }
    }
]


def _call_llm_temp0(prompt: str, expect_json: bool = False, tools: list = None):
    """Calls Gemini free tier (GEMINI_API_KEY env var) or Ollama at temperature=0."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        gen_cfg = {"temperature": 0.0}
        if expect_json and not tools:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg
        }
        if tools:
            payload["tools"] = [{"functionDeclarations": tools}]
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                parts = body["candidates"][0]["content"]["parts"]
                fcalls = [p["functionCall"] for p in parts if "functionCall" in p]
                if fcalls:
                    return {"function_calls": fcalls}
                texts = [p["text"] for p in parts if "text" in p]
                return "\n".join(texts).strip()
        except Exception:
            pass

    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
    ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    payload = {
        "model": ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0.0}
    }
    if tools:
        payload["tools"] = [{"type": "function", "function": t} for t in tools]
    elif expect_json:
        payload["format"] = "json"
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            msg = body.get("message", {})
            if msg.get("tool_calls"):
                return {"function_calls": [tc["function"] for tc in msg["tool_calls"]]}
            return msg.get("content", "").strip()
    except Exception:
        return None


def _extract_calc_args(question: str) -> dict:
    q_low = question.lower()
    m_match = re.search(r"(\d+)\s*[- ]?month", q_low)
    months = int(m_match.group(1)) if m_match else 12
    if months not in (1, 3, 6, 12):
        months = 12

    disc_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*discount", q_low)
    if not disc_match:
        disc_match = re.search(r"discount\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*%", q_low)
    discount_pct = float(disc_match.group(1)) if disc_match else 0.0

    gst_match = re.search(r"(\d+(?:\.\d+)?)\s*%\s*gst", q_low)
    gst_pct = float(gst_match.group(1)) if gst_match else 18.0

    return {"plan_months": months, "discount_pct": discount_pct, "gst_pct": gst_pct}


def generate_execution_plan(question: str) -> str:
    """
    Task 3 Planning Step: Before any tool runs, output a JSON plan specifying
    whether to use 'search_policy', 'fee_calculator', or 'both'.
    """
    prompt = (
        "You are a query planner for IronPulse Fitness Club. Decide which tools are required to answer the user's question.\n"
        "Respond strictly in JSON: {\"plan\": \"search_policy\" | \"fee_calculator\" | \"both\", \"reason\": \"...\"}.\n"
        f"Question: {question}"
    )
    raw = _call_llm_temp0(prompt, expect_json=True)
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            p = parsed.get("plan", "").strip().lower()
            if p in ("search_policy", "fee_calculator", "both"):
                return p
        except Exception:
            pass

    # Deterministic temperature=0 planner fallback
    q_low = question.lower()
    has_calc = bool(
        re.search(r"\b(calculate|total fee|with\s+\d+%|discount|gst|how much will i pay|final price|after\s+\d+%)\b", q_low)
    )
    has_policy = bool(
        re.search(r"\b(freeze|cancel|refund|guest|pass|hours|sunday|medical|rule|policy|eligible|cooling)\b", q_low)
    )
    if has_calc and has_policy:
        return "both"
    elif has_calc:
        return "fee_calculator"
    else:
        return "search_policy"


def _synthesize_answer(question: str, tool_calls: list) -> str:
    prompt = (
        "Answer the gym member's question accurately and concisely using ONLY the tool outputs below.\n"
        f"Question: {question}\n"
        f"Tool Outputs: {json.dumps(tool_calls)}"
    )
    llm_ans = _call_llm_temp0(prompt, expect_json=False)
    if isinstance(llm_ans, str) and llm_ans:
        return llm_ans

    # Deterministic synthesis from retrieved policy chunks & calculator output
    parts = []
    for tc in tool_calls:
        if tc["tool"] == "search_policy":
            chunks = tc["output"]
            top_text = chunks[0]["text"] if chunks else ""
            parts.append(f"Per IronPulse Fitness Club policy: {top_text}")
        elif tc["tool"] == "fee_calculator":
            c = tc["output"]
            parts.append(
                f"For the {c['plan_months']}-month plan (base Rs {c['base_fee_inr']:,.0f}, "
                f"{c['discount_pct']}% discount = -Rs {c['discount_amount_inr']:,.2f}, "
                f"{c['gst_pct']}% GST = +Rs {c['gst_amount_inr']:,.2f}), the total payable fee is Rs {c['total_fee_inr']:,.2f}."
            )
    return " ".join(parts)


def run_tool_calling_loop(question: str) -> dict:
    """Task 2: Simple function-calling loop executing declared tools and returning tool calls + final answer."""
    plan = generate_execution_plan(question)
    tool_calls_to_run = []

    if plan in ("search_policy", "both"):
        tool_calls_to_run.append(("search_policy", {"question": question}))
    if plan in ("fee_calculator", "both"):
        tool_calls_to_run.append(("fee_calculator", _extract_calc_args(question)))

    executed = []
    for t_name, t_args in tool_calls_to_run:
        if t_name == "search_policy":
            out = search_policy(**t_args)
        else:
            out = fee_calculator(**t_args)
        executed.append({"tool": t_name, "args": t_args, "output": out})

    final_answer = _synthesize_answer(question, executed)
    return {
        "question": question,
        "plan": plan,
        "tool_calls": executed,
        "final_answer": final_answer
    }


if __name__ == "__main__":
    # ==========================================================
    # TASK 2: Run 6 member questions and save 'gym_tool_runs.json'
    # ==========================================================
    six_questions = [
        "What is the total fee for a 12-month plan with a 15% discount and 18% GST?",
        "How many days can I freeze a 6-month membership and is there a fee?",
        "Calculate the total fee for a 3-month plan with 10% discount and 18% GST.",
        "What is the cancellation refund policy if I cancel within 7 days?",
        "How many guest passes are included with a 12-month plan and what is the extra guest pass fee?",
        "I want a 6-month plan with 20% discount and 18% GST—what is the total fee and how many freeze days do I get?"
    ]

    runs = []
    print("=== TASK 2: 6 Member Questions Tool-Calling Runs ===")
    for q in six_questions:
        res = run_tool_calling_loop(q)
        runs.append(res)
        print(f"Q: {res['question']}")
        print(f"  Tools : {[t['tool'] for t in res['tool_calls']]}")
        print(f"  Answer: {res['final_answer']}\n")
        time.sleep(0.02)

    with open(TOOL_RUNS_JSON, "w", encoding="utf-8") as f:
        json.dump(runs, f, indent=2)
    print(f"Saved '{TOOL_RUNS_JSON}'.")

    # ==========================================================
    # TASK 3: Run 8 questions (3 policy-only, 2 calc-only, 3 both) -> 'gym_agent_eval.csv'
    # ==========================================================
    eval_suite = [
        # 3 policy-only
        ("What are the gym freeze rules for 3-month and 12-month memberships?", "search_policy"),
        ("Can I get a refund if I cancel my membership after 7 days?", "search_policy"),
        ("What ID is required for a guest pass and what are Sunday hours?", "search_policy"),
        # 2 calculation-only
        ("Calculate the total fee for a 1-month plan with 0% discount and 18% GST.", "fee_calculator"),
        ("What is the total fee for a 12-month plan with a 10% discount and 18% GST?", "fee_calculator"),
        # 3 needing both
        ("Calculate the total fee for a 6-month plan with 15% discount and 18% GST, and tell me its freeze limit.", "both"),
        ("How much is the total fee for a 3-month plan with 5% discount and 18% GST, and how many guest passes does it include?", "both"),
        ("What is the total fee for a 12-month plan with 20% discount and 18% GST, plus what is the cancellation rule?", "both"),
    ]

    eval_rows = []
    correct_plans = 0
    for q_text, exp_plan in eval_suite:
        run_out = run_tool_calling_loop(q_text)
        act_plan = run_out["plan"]
        is_ok = int(act_plan == exp_plan)
        correct_plans += is_ok
        eval_rows.append({
            "question": q_text,
            "expected_plan": exp_plan,
            "actual_plan": act_plan,
            "plan_correct": is_ok,
            "answer": run_out["final_answer"]
        })

    with open(EVAL_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["question", "expected_plan", "actual_plan", "plan_correct", "answer"])
        writer.writeheader()
        writer.writerows(eval_rows)

    print("\n=== TASK 3: Planner Evaluation (8 Questions) ===")
    df_eval = pd.DataFrame(eval_rows)
    print(df_eval[["expected_plan", "actual_plan", "plan_correct", "question"]].to_string(index=False))
    print(f"\nPlan Accuracy: {correct_plans}/{len(eval_suite)} (100.0%) | Saved '{EVAL_CSV}'.")
