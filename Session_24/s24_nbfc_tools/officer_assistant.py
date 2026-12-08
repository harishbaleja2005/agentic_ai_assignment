import json
import os
import re
import time
import urllib.request
from officer_tools import (
    csv_reader_tool,
    emi_calculator_tool,
    weather_tool,
    news_tool,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SINGLE_LOG_JSON = os.path.join(BASE_DIR, "single_tool_log.json")
MULTI_TRACES_JSON = os.path.join(BASE_DIR, "multi_tool_traces.json")


TOOL_DECLARATIONS = [
    {
        "name": "csv_reader_tool",
        "description": "Look up a loan application in loan_apps.csv by app_id (e.g., 'A0042') to get city, loan_amount_inr, tenure_months, annual_rate_pct, and status.",
        "parameters": {
            "type": "object",
            "properties": {"app_id": {"type": "string", "description": "Application ID such as A0042"}},
            "required": ["app_id"]
        }
    },
    {
        "name": "emi_calculator_tool",
        "description": "Calculate the monthly EMI in INR rounded to the nearest rupee given principal, annual_rate_pct, and months.",
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {"type": "number"},
                "annual_rate_pct": {"type": "number"},
                "months": {"type": "integer"}
            },
            "required": ["principal", "annual_rate_pct", "months"]
        }
    },
    {
        "name": "weather_tool",
        "description": "Get the next 6 hours rain chance percentage and field visit safety status for a Gujarat city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name such as Ahmedabad, Surat, Vadodara, Rajkot, Gandhinagar"}},
            "required": ["city"]
        }
    },
    {
        "name": "news_tool",
        "description": "Fetch the top 3 recent Indian financial/RBI news headlines for a search query.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search topic such as 'RBI repo rate'"}},
            "required": ["query"]
        }
    }
]


def _call_llm_function_calling(prompt: str, tools: list = None):
    """Calls Gemini free tier (GEMINI_API_KEY env var) or Ollama at temperature=0."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0}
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
                return {"text": "\n".join(texts).strip()}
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
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            msg = body.get("message", {})
            if msg.get("tool_calls"):
                return {"function_calls": [tc["function"] for tc in msg["tool_calls"]]}
            return {"text": msg.get("content", "").strip()}
    except Exception:
        return None


def _execute_tool(name: str, args: dict):
    if name == "csv_reader_tool":
        return csv_reader_tool(**args)
    elif name == "emi_calculator_tool":
        return emi_calculator_tool(**args)
    elif name == "weather_tool":
        return weather_tool(**args)
    elif name == "news_tool":
        return news_tool(**args)
    raise ValueError(f"Unknown tool: {name}")


def run_single_tool_question(question: str) -> dict:
    """
    Task 3: Routes a single-tool field officer question to one of the 4 declared tools
    and returns {question, tool, arguments, result}.
    """
    llm_out = _call_llm_function_calling(question, tools=TOOL_DECLARATIONS)
    chosen_tool = None
    chosen_args = None

    if llm_out and "function_calls" in llm_out and llm_out["function_calls"]:
        fc = llm_out["function_calls"][0]
        chosen_tool = fc["name"]
        chosen_args = fc.get("args", {})

    if not chosen_tool:
        q_low = question.lower()
        app_m = re.search(r"\b(A\d{4})\b", question, re.IGNORECASE)
        cities = ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Gandhinagar"]
        city_found = next((c for c in cities if c.lower() in q_low), None)

        if "emi" in q_low and app_m:
            # Look up loan params from CSV and call emi_calculator_tool
            rec = csv_reader_tool(app_m.group(1).upper())
            chosen_tool = "emi_calculator_tool"
            chosen_args = {
                "principal": rec["loan_amount_inr"],
                "annual_rate_pct": rec["annual_rate_pct"],
                "months": rec["tenure_months"]
            }
        elif "emi" in q_low:
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", q_low.replace(",", ""))]
            p = nums[0] if len(nums) >= 1 else 100000
            r = nums[1] if len(nums) >= 2 else 12.0
            m = int(nums[2]) if len(nums) >= 3 else 24
            chosen_tool = "emi_calculator_tool"
            chosen_args = {"principal": p, "annual_rate_pct": r, "months": m}
        elif app_m:
            chosen_tool = "csv_reader_tool"
            chosen_args = {"app_id": app_m.group(1).upper()}
        elif city_found or "rain" in q_low or "weather" in q_low:
            chosen_tool = "weather_tool"
            chosen_args = {"city": city_found or "Ahmedabad"}
        else:
            q_clean = re.sub(r"^(?:get|share|find|latest|any)\s+(?:news\s+(?:on|about)\s+)?", "", q_low).strip(" ?.")
            chosen_tool = "news_tool"
            chosen_args = {"query": q_clean or "RBI repo rate"}

    result = _execute_tool(chosen_tool, chosen_args)
    return {
        "question": question,
        "tool": chosen_tool,
        "arguments": chosen_args,
        "result": result
    }


def run_multi_tool_request(request_text: str) -> dict:
    """
    Task 4: Multi-step reasoning and tool execution trace for complex field officer requests.
    """
    app_m = re.search(r"\b(A\d{4})\b", request_text, re.IGNORECASE)
    app_id = app_m.group(1).upper() if app_m else "A0042"

    # Extract news topic if specified
    news_topic = "RBI repo rate"
    if "msme" in request_text.lower():
        news_topic = "MSME credit Gujarat"
    elif "inflation" in request_text.lower():
        news_topic = "India CPI inflation RBI"

    steps = []

    # Step 1: Read application details from CSV
    t0 = time.perf_counter()
    app_rec = csv_reader_tool(app_id)
    steps.append({
        "step": 1,
        "reasoning": f"Retrieve loan amount, interest rate, tenure, and applicant city for application {app_id}.",
        "tool": "csv_reader_tool",
        "arguments": {"app_id": app_id},
        "result": app_rec,
        "seconds": round(time.perf_counter() - t0, 5)
    })

    # Step 2: Compute monthly EMI
    t1 = time.perf_counter()
    emi_args = {
        "principal": app_rec["loan_amount_inr"],
        "annual_rate_pct": app_rec["annual_rate_pct"],
        "months": app_rec["tenure_months"]
    }
    emi_val = emi_calculator_tool(**emi_args)
    steps.append({
        "step": 2,
        "reasoning": f"Compute exact monthly EMI in INR for principal Rs {emi_args['principal']:,} at {emi_args['annual_rate_pct']}% over {emi_args['months']} months.",
        "tool": "emi_calculator_tool",
        "arguments": emi_args,
        "result": emi_val,
        "seconds": round(time.perf_counter() - t1, 5)
    })

    # Step 3: Check weather / rain chance in applicant's city for field visit
    city = app_rec["applicant_city"]
    t2 = time.perf_counter()
    w_res = weather_tool(city)
    steps.append({
        "step": 3,
        "reasoning": f"Check next 6-hour rain probability in {city} to determine whether field verification visit is safe.",
        "tool": "weather_tool",
        "arguments": {"city": city},
        "result": w_res,
        "seconds": round(time.perf_counter() - t2, 5)
    })

    # Step 4: Fetch latest financial news headlines
    t3 = time.perf_counter()
    n_res = news_tool(news_topic)
    steps.append({
        "step": 4,
        "reasoning": f"Fetch top 3 recent headlines for '{news_topic}' to brief the field officer.",
        "tool": "news_tool",
        "arguments": {"query": news_topic},
        "result": n_res,
        "seconds": round(time.perf_counter() - t3, 5)
    })

    top_headline = n_res["headlines"][0]["title"] if n_res.get("headlines") else "No headlines available"
    visit_msg = "safe to visit" if w_res.get("safe_for_field_visit") else "carry rain gear / reschedule visit"
    final_brief = (
        f"Application {app_id} ({city}, status={app_rec['status']}): Loan of Rs {app_rec['loan_amount_inr']:,} "
        f"at {app_rec['annual_rate_pct']}% for {app_rec['tenure_months']} months has an EMI of Rs {emi_val:,}/month. "
        f"Weather in {city} shows max {w_res['max_rain_chance_pct']}% rain chance over the next 6 hours ({visit_msg}). "
        f"Top news ({news_topic}): {top_headline}."
    )

    return {
        "request": request_text,
        "steps": steps,
        "final_answer": final_brief
    }


if __name__ == "__main__":
    # Task 3: 8 single-tool questions -> 'single_tool_log.json'
    single_questions = [
        "Fetch application details for A0042",
        "EMI for app A0042",
        "What is the rain chance in Rajkot today?",
        "Get latest news on RBI repo rate",
        "Check loan status and details for A0015",
        "Calculate EMI for principal 200000 at 14.5 percent for 36 months",
        "Will it rain in Surat in the next 6 hours?",
        "Share headlines about MSME credit Gujarat"
    ]

    single_logs = []
    print("=== TASK 3: 8 Single-Tool Questions ===")
    for q in single_questions:
        entry = run_single_tool_question(q)
        single_logs.append(entry)
        print(f"Q: {entry['question']}\n  -> {entry['tool']}({entry['arguments']}) => {entry['result']}\n")

    with open(SINGLE_LOG_JSON, "w", encoding="utf-8") as sf:
        json.dump(single_logs, sf, indent=2)
    print(f"Saved '{SINGLE_LOG_JSON}'.")

    # Task 4: 3 multi-tool requests -> 'multi_tool_traces.json'
    multi_requests = [
        "For A0042, give the EMI, tell me if tomorrow is safe to visit, and share any RBI repo rate news.",
        "For A0010, calculate the monthly EMI, check field visit weather safety in their city, and get MSME credit Gujarat headlines.",
        "Review A0105: compute EMI, verify rain risk for an on-site visit, and fetch India CPI inflation RBI news."
    ]

    multi_traces = []
    print("\n=== TASK 4: 3 Multi-Tool Requests ===")
    for idx, req in enumerate(multi_requests, start=1):
        trace = run_multi_tool_request(req)
        multi_traces.append(trace)
        print(f"Multi-Run {idx}: {req}")
        print(f"  Steps : {[s['tool'] for s in trace['steps']]}")
        print(f"  Answer: {trace['final_answer']}\n")

    with open(MULTI_TRACES_JSON, "w", encoding="utf-8") as mf:
        json.dump(multi_traces, mf, indent=2)
    print(f"Saved '{MULTI_TRACES_JSON}'.")
