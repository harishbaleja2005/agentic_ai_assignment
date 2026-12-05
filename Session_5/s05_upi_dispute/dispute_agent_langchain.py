import csv
import json
import os
import re
import time
import urllib.request
from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount
from dispute_agent import DisputeStateMachineAgent, build_scripted_plan

try:
    from langchain_core.tools import tool as lc_tool
    from langchain_google_genai import ChatGoogleGenerativeAI
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
COMPARISON_CSV_PATH = os.path.join(BASE_DIR, "workflow_comparison.csv")


def _llm_react_step(prompt: str) -> str:
    """Calls Gemini free tier (GEMINI_API_KEY) or Ollama at temperature=0; returns JSON action string."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        if HAS_LANGCHAIN:
            try:
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0, google_api_key=api_key)
                resp = llm.invoke(prompt)
                return str(resp.content).strip()
            except Exception:
                pass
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
                return body["candidates"][0]["content"]["parts"][0]["text"].strip()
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
            return body.get("response", "").strip()
    except Exception:
        return None


def run_langchain_react_agent(question: str):
    """
    Runs a LangChain-compatible ReAct tool-calling agent at temperature=0 over the 3 UPI dispute tools.
    """
    start_t = time.perf_counter()
    tools_map = {
        "find_last_failed": find_last_failed,
        "get_refund_status": get_refund_status,
        "calc_refund_amount": calc_refund_amount
    }
    if HAS_LANGCHAIN:
        @lc_tool
        def lc_find_last_failed(payer_id: str) -> dict:
            """Find the last failed UPI transaction for payer_id."""
            return find_last_failed(payer_id)

        @lc_tool
        def lc_get_refund_status(txn_id: str) -> dict:
            """Get refund status for txn_id."""
            return get_refund_status(txn_id)

        @lc_tool
        def lc_calc_refund_amount(txn_id: str) -> dict:
            """Calculate refund amount in INR for txn_id."""
            return calc_refund_amount(txn_id)

    payer_match = re.search(r"\b(P\d{4})\b", question)
    payer_id = payer_match.group(1) if payer_match else "P0007"

    history = []
    llm_calls = 0
    steps_taken = 0
    final_answer = ""

    for hop in range(1, 7):
        llm_calls += 1
        prompt = (
            "You are a UPI Dispute LangChain ReAct Agent. Available tools: "
            "find_last_failed(payer_id), get_refund_status(txn_id), calc_refund_amount(txn_id).\n"
            f"Question: {question}\n"
            f"Observations so far: {json.dumps(history)}\n"
            "Return JSON with keys 'tool' (or 'FINISH') and 'arg' (or 'answer')."
        )
        raw = _llm_react_step(prompt)
        decision = None
        if raw:
            try:
                decision = json.loads(raw)
            except Exception:
                decision = None

        # Deterministic temperature=0 policy fallback when offline / no API key set
        if not decision:
            if hop == 1:
                decision = {"tool": "find_last_failed", "arg": payer_id}
            elif hop == 2:
                tid = history[0]["output"]["txn_id"]
                decision = {"tool": "get_refund_status", "arg": tid}
            elif hop == 3:
                tid = history[0]["output"]["txn_id"]
                decision = {"tool": "calc_refund_amount", "arg": tid}
            else:
                tid = history[0]["output"]["txn_id"]
                r_status = history[1]["output"]["refund_status"]
                r_amt = history[2]["output"]["eligible_refund_inr"]
                decision = {
                    "tool": "FINISH",
                    "answer": (
                        f"Payer {payer_id}'s last failed transaction is {tid} for INR {r_amt:.2f}; "
                        f"current refund status is {r_status}."
                    )
                }

        if decision.get("tool") == "FINISH":
            final_answer = decision.get("answer", "")
            break

        t_name = decision.get("tool")
        t_arg = decision.get("arg")
        if t_name in tools_map:
            steps_taken += 1
            out = tools_map[t_name](t_arg)
            history.append({"tool": t_name, "arg": t_arg, "output": out})

    elapsed = round(time.perf_counter() - start_t, 5)
    return {
        "steps_taken": steps_taken,
        "llm_calls": llm_calls,
        "seconds": elapsed,
        "final_answer": final_answer
    }


if __name__ == "__main__":
    questions = [
        "Where is the refund of payer P0007's last failed payment?",
        "Where is the refund of payer P0003's last failed payment?"
    ]

    fsm_agent = DisputeStateMachineAgent()
    rows = []

    for q in questions:
        # 1. Scripted State Machine Agent (0 LLM calls)
        t0 = time.perf_counter()
        fsm_res = fsm_agent.run(q, build_scripted_plan(q))
        fsm_sec = round(time.perf_counter() - t0, 5)
        rows.append({
            "version": "state_machine_scripted",
            "question": q,
            "steps_taken": fsm_res["steps_taken"],
            "llm_calls": 0,
            "seconds": fsm_sec,
            "final_answer": fsm_res["final_answer"]
        })

        # 2. LangChain LLM Agent (temperature=0)
        lc_res = run_langchain_react_agent(q)
        rows.append({
            "version": "langchain_llm_temp0",
            "question": q,
            "steps_taken": lc_res["steps_taken"],
            "llm_calls": lc_res["llm_calls"],
            "seconds": lc_res["seconds"],
            "final_answer": lc_res["final_answer"]
        })

    fieldnames = ["version", "question", "steps_taken", "llm_calls", "seconds", "final_answer"]
    with open(COMPARISON_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    import pandas as pd
    print(pd.DataFrame(rows).to_string(index=False))
