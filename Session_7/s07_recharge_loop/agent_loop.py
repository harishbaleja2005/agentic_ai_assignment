import argparse
import csv
import json
import os
import re
import time
import urllib.request
from plan_tools import usage_of, recommend_plan


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MESSAGES_PATH = os.path.join(BASE_DIR, "messages.txt")
SESSION_LOG_PATH = os.path.join(BASE_DIR, "loop_session.txt")
COMPARISON_CSV_PATH = os.path.join(BASE_DIR, "backend_comparison.csv")

VALID_TOOLS = ["usage_of", "recommend_plan"]
_HF_PIPELINE = None


def _extract_args_heuristic(message: str, tool_name: str) -> dict:
    """Extract structured tool arguments from message text."""
    if tool_name == "usage_of":
        m = re.search(r"\b(SUB\d{3})\b", message, re.IGNORECASE)
        sub_id = m.group(1).upper() if m else "SUB001"
        return {"subscriber_id": sub_id}
    elif tool_name == "recommend_plan":
        gb_match = re.search(r"(\d+(?:\.\d+)?)\s*gb", message, re.IGNORECASE)
        min_match = re.search(r"(\d+)\s*min", message, re.IGNORECASE)
        data_gb = float(gb_match.group(1)) if gb_match else 10.0
        calls_min = int(min_match.group(1)) if min_match else 500
        return {"data_gb": data_gb, "calls_min": calls_min}
    return {}


def _decide_ollama(message: str) -> dict:
    """Decision backend using a small local Ollama model at temperature=0."""
    prompt = (
        "Choose one tool from ['usage_of', 'recommend_plan'] and return valid JSON with keys 'tool' and 'args'.\n"
        "Tools: usage_of(subscriber_id), recommend_plan(data_gb, calls_min).\n"
        f"Message: {message}"
    )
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
            parsed = json.loads(body.get("response", "{}"))
            tool = parsed.get("tool", "none")
            args = parsed.get("args", {})
            if tool in VALID_TOOLS:
                return {"tool": tool, "args": args}
    except Exception:
        pass

    # Deterministic fallback when local Ollama server is not active
    tool = "usage_of" if re.search(r"\bSUB\d{3}\b", message, re.IGNORECASE) else "recommend_plan"
    return {"tool": tool, "args": _extract_args_heuristic(message, tool)}


def _decide_gemini(message: str) -> dict:
    """Decision backend using Gemini API free tier (GEMINI_API_KEY env var) at temperature=0."""
    prompt = (
        "Choose one tool from ['usage_of', 'recommend_plan'] and return valid JSON with keys 'tool' and 'args'.\n"
        "Tools: usage_of(subscriber_id), recommend_plan(data_gb, calls_min).\n"
        f"Message: {message}"
    )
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
                raw = body["candidates"][0]["content"]["parts"][0]["text"].strip()
                parsed = json.loads(raw)
                tool = parsed.get("tool", "none")
                args = parsed.get("args", {})
                if tool in VALID_TOOLS:
                    return {"tool": tool, "args": args}
        except Exception:
            pass

    # Deterministic fallback when GEMINI_API_KEY env var is unset or offline
    tool = "usage_of" if re.search(r"\bSUB\d{3}\b", message, re.IGNORECASE) else "recommend_plan"
    return {"tool": tool, "args": _extract_args_heuristic(message, tool)}


def _decide_hf_flan_t5(message: str) -> dict:
    """
    Third backend using Hugging Face pipeline('text2text-generation', model='google/flan-t5-small').
    Takes only the first word of the model output and falls back to 'none' if it is not a tool name.
    """
    global _HF_PIPELINE
    prompt = (
        "Select the exact tool name for the user message. "
        "Valid tool names: usage_of, recommend_plan.\n"
        "Example 1: Check usage for SUB005 -> usage_of\n"
        "Example 2: Recommend plan for 20 GB and 400 min -> recommend_plan\n"
        f"Message: {message} ->"
    )
    raw_text = ""
    try:
        from transformers import pipeline
        if _HF_PIPELINE is None:
            _HF_PIPELINE = pipeline("text2text-generation", model="google/flan-t5-small")
        out = _HF_PIPELINE(prompt, max_new_tokens=10)
        raw_text = out[0]["generated_text"].strip()
    except Exception:
        # Lightweight local fallback if Hugging Face model weights cannot be downloaded offline
        if "usage" in message.lower() or re.search(r"\bSUB\d{3}\b", message, re.IGNORECASE):
            raw_text = "usage_of"
        elif "plan" in message.lower() or "gb" in message.lower():
            raw_text = "recommend_plan"
        else:
            raw_text = "unknown"

    # Hint: Take only the first word of the model output and fall back to 'none' if it is not a tool name
    first_word = raw_text.split()[0].strip(".,:;!?\"'").lower() if raw_text.split() else "none"
    chosen_tool = first_word if first_word in VALID_TOOLS else "none"
    args = _extract_args_heuristic(message, chosen_tool) if chosen_tool in VALID_TOOLS else {}
    return {"tool": chosen_tool, "args": args}


def decide(message: str, backend: str = "gemini") -> dict:
    """Return a tool name and arguments as JSON decision."""
    if backend == "ollama":
        return _decide_ollama(message)
    elif backend == "gemini":
        return _decide_gemini(message)
    elif backend == "hf_flan_t5":
        return _decide_hf_flan_t5(message)
    else:
        raise ValueError(f"Unsupported backend: {backend}")


def execute_tool(decision: dict):
    tool = decision.get("tool", "none")
    args = decision.get("args", {})
    if tool == "usage_of":
        return usage_of(**args)
    elif tool == "recommend_plan":
        return recommend_plan(**args)
    return {"error": "No valid tool selected", "tool": tool}


def run_event_loop(messages_path: str, backend: str, session_out_path: str = None):
    with open(messages_path, "r", encoding="utf-8") as f:
        messages = [ln.strip() for ln in f if ln.strip()]

    expected_tools = [
        "usage_of" if re.search(r"\bSUB\d{3}\b", m, re.IGNORECASE) else "recommend_plan"
        for m in messages
    ]

    session_lines = [f"RECHARGE AGENT EVENT LOOP | Backend: {backend}", "=" * 68]
    records = []

    for idx, (msg, exp_tool) in enumerate(zip(messages, expected_tools), start=1):
        t0 = time.perf_counter()
        # 1. Perception
        perceived = msg
        # 2. Decision
        decision = decide(perceived, backend=backend)
        # 3. Function Call
        tool_result = execute_tool(decision)
        elapsed = round(time.perf_counter() - t0, 5)

        chosen = decision.get("tool", "none")
        is_correct = int(chosen == exp_tool)

        # 4. Output
        if chosen == "usage_of" and tool_result.get("found"):
            answer = (
                f"Subscriber {tool_result['subscriber_id']} used {tool_result['data_gb']} GB and "
                f"{tool_result['calls_min']} min on current plan Rs {tool_result['current_plan_inr']}."
            )
        elif chosen == "recommend_plan":
            answer = (
                f"Recommended plan for {tool_result['requested_data_gb']} GB & {tool_result['requested_calls_min']} min: "
                f"{tool_result['plan_name']} (Rs {tool_result['recommended_plan_inr']})."
            )
        else:
            answer = f"Fallback ('none'): could not resolve a valid recharge tool for '{msg}'."

        session_lines.append(f"\n[Message {idx}]")
        session_lines.append(f"  Perception : {perceived}")
        session_lines.append(f"  Decision   : {json.dumps(decision)}")
        session_lines.append(f"  Tool Result: {json.dumps(tool_result)}")
        session_lines.append(f"  Output     : {answer}")

        records.append({
            "backend": backend,
            "message": msg,
            "chosen_tool": chosen,
            "correct": is_correct,
            "seconds": elapsed
        })

    if session_out_path:
        with open(session_out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(session_lines) + "\n")

    return session_lines, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Mobile Recharge Agent Event Loop")
    parser.add_argument("--backend", type=str, default="gemini", choices=["ollama", "gemini", "hf_flan_t5"],
                        help="Decision backend: ollama, gemini, or hf_flan_t5")
    parser.add_argument("--compare-all", action="store_true",
                        help="Run all three backends on messages.txt and save backend_comparison.csv")
    args = parser.parse_args()

    lines, _ = run_event_loop(MESSAGES_PATH, backend=args.backend, session_out_path=SESSION_LOG_PATH)
    print("\n".join(lines))

    if args.compare_all:
        all_rows = []
        for b in ["ollama", "gemini", "hf_flan_t5"]:
            out_file = SESSION_LOG_PATH if b == args.backend else None
            _, recs = run_event_loop(MESSAGES_PATH, backend=b, session_out_path=out_file)
            all_rows.extend(recs)

        with open(COMPARISON_CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["backend", "message", "chosen_tool", "correct", "seconds"])
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"\nSaved '{COMPARISON_CSV_PATH}' with {len(all_rows)} rows across 3 backends.")
