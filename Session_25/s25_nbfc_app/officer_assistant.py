import argparse
import csv
import json
import os
import re
import time
import urllib.request
import pandas as pd
from officer_tools import (
    csv_reader_tool,
    emi_calculator_tool,
    weather_tool,
    news_tool,
    init_loan_apps,
    LOANS_CSV,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORY_JSON = os.path.join(BASE_DIR, "assistant_memory.json")
INTENT_TESTS_CSV = os.path.join(BASE_DIR, "intent_tests.csv")
MEMORY_RUNS_TXT = os.path.join(BASE_DIR, "memory_runs.txt")

ALLOWED_INTENTS = ["loan_lookup", "emi", "weather", "news", "multi", "chitchat"]
GUJARAT_CITIES = ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Gandhinagar"]


def _call_llm_temp0(prompt: str, expect_json: bool = False):
    """Calls Gemini free tier (GEMINI_API_KEY env var) or Ollama at temperature=0."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        gen_cfg = {"temperature": 0.0}
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": gen_cfg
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
    if expect_json:
        payload["format"] = "json"
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body.get("response", "").strip()
    except Exception:
        return None


class OfficerAssistant:
    """
    NBFC Field Officer Assistant with:
      1) JSON Intent Classification (`loan_lookup`, `emi`, `weather`, `news`, `multi`, `chitchat`)
      2) Tool Routing & Execution (`csv_reader_tool`, `emi_calculator_tool`, `weather_tool`, `news_tool`)
      3) Persistent Memory (`assistant_memory.json`: looked_up_app_ids, preferred_city, last_5_questions)
    """

    def __init__(self, memory_path: str = MEMORY_JSON):
        self.memory_path = memory_path
        if not os.path.exists(LOANS_CSV):
            init_loan_apps()
        self.memory = self._load_memory()

    def _load_memory(self) -> dict:
        if os.path.exists(self.memory_path):
            try:
                with open(self.memory_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return {
                        "looked_up_app_ids": list(data.get("looked_up_app_ids", [])),
                        "preferred_city": data.get("preferred_city", None),
                        "last_5_questions": list(data.get("last_5_questions", []))[-5:]
                    }
            except Exception:
                pass
        return {
            "looked_up_app_ids": [],
            "preferred_city": None,
            "last_5_questions": []
        }

    def _save_memory(self):
        self.memory["last_5_questions"] = self.memory["last_5_questions"][-5:]
        with open(self.memory_path, "w", encoding="utf-8") as f:
            json.dump(self.memory, f, indent=2)

    def classify_intent(self, user_message: str) -> dict:
        """
        Step 1: LLM intent step at temperature=0 returning JSON with `intent`
        in {'loan_lookup', 'emi', 'weather', 'news', 'multi', 'chitchat'}.
        """
        prompt = (
            "Classify the NBFC field officer message into exactly one intent from: "
            "['loan_lookup', 'emi', 'weather', 'news', 'multi', 'chitchat'].\n"
            "Rules:\n"
            "- 'multi': asks for 2 or more distinct tasks (e.g., EMI + weather + news, or loan details + rain).\n"
            "- 'loan_lookup': asks for loan status, applicant city, amount, or details of an app ID.\n"
            "- 'emi': asks to calculate or retrieve monthly EMI.\n"
            "- 'weather': asks about rain, forecast, temperature, or visit weather safety in a city.\n"
            "- 'news': asks for headlines, RBI repo rate, or financial news.\n"
            "- 'chitchat': greetings, thanks, or general conversation needing no tools.\n"
            f"Message: {user_message}\n"
            "Respond strictly in JSON: {\"intent\": \"<intent>\", \"reason\": \"...\"}"
        )
        raw = _call_llm_temp0(prompt, expect_json=True)
        if raw:
            try:
                parsed = json.loads(raw)
                intent = str(parsed.get("intent", "")).strip().lower()
                if intent in ALLOWED_INTENTS:
                    return {"intent": intent, "reason": parsed.get("reason", "llm_classified")}
            except Exception:
                pass

        # Deterministic temperature=0 intent classifier fallback
        low = user_message.lower().strip()
        has_loan = bool(re.search(r"\b(a\d{4}|application|loan|status|applicant|details)\b", low))
        has_emi = bool(re.search(r"\b(emi|installment|monthly payment)\b", low))
        has_weather = bool(re.search(r"\b(rain|weather|forecast|safe to visit|umbrella|climate)\b", low))
        has_news = bool(re.search(r"\b(news|headlines|rbi|repo rate|inflation|market update)\b", low))

        # Count distinct domains requested
        domain_signals = sum([has_emi, has_weather, has_news])
        if domain_signals >= 2 or (has_loan and (has_weather or has_news)):
            return {"intent": "multi", "reason": "Multiple tool domains detected"}
        if has_emi:
            return {"intent": "emi", "reason": "EMI calculation/lookup requested"}
        if has_loan:
            return {"intent": "loan_lookup", "reason": "Application record lookup requested"}
        if has_weather:
            return {"intent": "weather", "reason": "City weather/rain forecast requested"}
        if has_news:
            return {"intent": "news", "reason": "Financial/RBI news headlines requested"}
        return {"intent": "chitchat", "reason": "Conversational greeting/chitchat"}

    def _resolve_app_id(self, message: str) -> str:
        """Extract explicit A#### ID, or resolve 'that applicant' / 'that loan' from persistent memory."""
        m = re.search(r"\b(A\d{4})\b", message, re.IGNORECASE)
        if m:
            return m.group(1).upper()

        low = message.lower()
        if any(ref in low for ref in ["that applicant", "that loan", "same applicant", "the applicant", "his loan", "her loan", "their loan"]):
            if self.memory["looked_up_app_ids"]:
                return self.memory["looked_up_app_ids"][-1]

        return self.memory["looked_up_app_ids"][-1] if self.memory["looked_up_app_ids"] else "A0042"

    def _resolve_city(self, message: str, fallback_city: str = None) -> str:
        low = message.lower()
        for c in GUJARAT_CITIES:
            if c.lower() in low:
                return c
        if fallback_city:
            return fallback_city
        if self.memory.get("preferred_city"):
            return self.memory["preferred_city"]
        return "Ahmedabad"

    def handle_message(self, user_message: str) -> dict:
        """
        Full turn execution:
          1) Classify intent
          2) Select & execute tools based on intent + memory
          3) Update `assistant_memory.json` (looked_up_app_ids, preferred_city, last_5_questions)
        """
        intent_info = self.classify_intent(user_message)
        intent = intent_info["intent"]
        tool_calls = []
        low = user_message.lower()

        resolved_app_id = None
        resolved_city = None

        if intent == "chitchat":
            if "hello" in low or "hi" in low or "hey" in low:
                reply = (
                    "Hello Officer! I am the Sabarmati FinServe NBFC Field Assistant. "
                    "I can look up loan applications, calculate EMIs, check city rain forecasts, or fetch RBI news."
                )
            elif "thank" in low:
                reply = "You're welcome! Let me know if you need another application check or field visit weather update."
            else:
                reply = (
                    "I'm ready to assist with your field visits—just share an application ID (like A0042), "
                    "a Gujarat city for weather, or an RBI news topic."
                )

        elif intent == "loan_lookup":
            app_id = self._resolve_app_id(user_message)
            resolved_app_id = app_id
            rec = csv_reader_tool(app_id)
            tool_calls.append({"tool": "csv_reader_tool", "args": {"app_id": app_id}, "output": rec})
            if rec.get("ok"):
                resolved_city = rec["applicant_city"]
                reply = (
                    f"Application **{rec['app_id']}** ({rec['applicant_city']}): "
                    f"Loan amount **Rs {rec['loan_amount_inr']:,}** for **{rec['tenure_months']} months** "
                    f"at **{rec['annual_rate_pct']}%** annual interest (Status: **{rec['status']}**)."
                )
            else:
                reply = rec.get("error", f"Could not find application {app_id}.")

        elif intent == "emi":
            # Check if explicit principal/rate/months given, else resolve app_id (including 'that applicant')
            has_app_ref = bool(
                re.search(r"\bA\d{4}\b", user_message, re.IGNORECASE)
                or any(k in low for k in ["that applicant", "that loan", "same applicant", "the applicant", "his", "her", "their"])
            )
            nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", low.replace(",", ""))]

            if not has_app_ref and len(nums) >= 3:
                p, r, m = nums[0], nums[1], int(nums[2])
                emi_val = emi_calculator_tool(p, r, m)
                tool_calls.append({
                    "tool": "emi_calculator_tool",
                    "args": {"principal": p, "annual_rate_pct": r, "months": m},
                    "output": emi_val
                })
                reply = f"For Rs {p:,.0f} at {r}% over {m} months, the monthly EMI is **Rs {emi_val:,}**."
            else:
                app_id = self._resolve_app_id(user_message)
                resolved_app_id = app_id
                rec = csv_reader_tool(app_id)
                tool_calls.append({"tool": "csv_reader_tool", "args": {"app_id": app_id}, "output": rec})
                if rec.get("ok"):
                    resolved_city = rec["applicant_city"]
                    emi_args = {
                        "principal": rec["loan_amount_inr"],
                        "annual_rate_pct": rec["annual_rate_pct"],
                        "months": rec["tenure_months"]
                    }
                    emi_val = emi_calculator_tool(**emi_args)
                    tool_calls.append({"tool": "emi_calculator_tool", "args": emi_args, "output": emi_val})
                    reply = (
                        f"For applicant **{app_id}** ({rec['applicant_city']}, Rs {rec['loan_amount_inr']:,} at "
                        f"{rec['annual_rate_pct']}% for {rec['tenure_months']} months), the monthly EMI is **Rs {emi_val:,}**."
                    )
                else:
                    reply = rec.get("error", f"Application {app_id} not found.")

        elif intent == "weather":
            city = self._resolve_city(user_message)
            resolved_city = city
            w_res = weather_tool(city)
            tool_calls.append({"tool": "weather_tool", "args": {"city": city}, "output": w_res})
            safety = "safe for a field visit" if w_res.get("safe_for_field_visit") else "high rain risk—carry gear"
            reply = (
                f"Weather in **{w_res['city']}**: Max rain probability over the next 6 hours is "
                f"**{w_res['max_rain_chance_pct']}%** ({safety})."
            )

        elif intent == "news":
            topic = "RBI repo rate" if ("rbi" in low or "repo" in low) else (
                "MSME credit Gujarat" if "msme" in low else user_message.strip(" ?.")
            )
            n_res = news_tool(topic)
            tool_calls.append({"tool": "news_tool", "args": {"query": topic}, "output": n_res})
            headlines = [f"- {h['title']} ({h['source']})" for h in n_res.get("headlines", [])]
            reply = f"Top headlines for **{topic}**:\n" + "\n".join(headlines)

        else:  # intent == "multi"
            app_id = self._resolve_app_id(user_message)
            resolved_app_id = app_id
            rec = csv_reader_tool(app_id)
            tool_calls.append({"tool": "csv_reader_tool", "args": {"app_id": app_id}, "output": rec})

            parts = []
            city = self._resolve_city(user_message, fallback_city=rec.get("applicant_city") if rec.get("ok") else None)
            if rec.get("ok"):
                resolved_city = city
                emi_args = {
                    "principal": rec["loan_amount_inr"],
                    "annual_rate_pct": rec["annual_rate_pct"],
                    "months": rec["tenure_months"]
                }
                emi_val = emi_calculator_tool(**emi_args)
                tool_calls.append({"tool": "emi_calculator_tool", "args": emi_args, "output": emi_val})
                parts.append(
                    f"**{app_id}** ({rec['applicant_city']}, {rec['status']}): Rs {rec['loan_amount_inr']:,} "
                    f"@ {rec['annual_rate_pct']}% for {rec['tenure_months']}m -> EMI **Rs {emi_val:,}/mo**"
                )

            if any(k in low for k in ["rain", "weather", "visit", "forecast"]) or city:
                w_res = weather_tool(city)
                tool_calls.append({"tool": "weather_tool", "args": {"city": city}, "output": w_res})
                visit_ok = "safe to visit" if w_res.get("safe_for_field_visit") else "rain risk"
                parts.append(f"**{city} Weather**: max {w_res['max_rain_chance_pct']}% rain ({visit_ok})")

            if any(k in low for k in ["news", "rbi", "repo", "headline", "msme"]):
                topic = "RBI repo rate" if ("rbi" in low or "repo" in low) else "MSME credit Gujarat"
                n_res = news_tool(topic)
                tool_calls.append({"tool": "news_tool", "args": {"query": topic}, "output": n_res})
                top_h = n_res["headlines"][0]["title"] if n_res.get("headlines") else "No headlines"
                parts.append(f"**News ({topic})**: {top_h}")

            reply = " | ".join(parts)

        # Update persistent memory after each answer
        if resolved_app_id:
            if not self.memory["looked_up_app_ids"] or self.memory["looked_up_app_ids"][-1] != resolved_app_id:
                self.memory["looked_up_app_ids"].append(resolved_app_id)
        if resolved_city:
            self.memory["preferred_city"] = resolved_city
        self.memory["last_5_questions"].append(user_message)
        self.memory["last_5_questions"] = self.memory["last_5_questions"][-5:]
        self._save_memory()

        return {
            "question": user_message,
            "intent": intent,
            "tool_calls": tool_calls,
            "answer": reply,
            "memory_snapshot": json.loads(json.dumps(self.memory))
        }


def run_intent_tests():
    """Task 1: Test 12 messages with expected intents in 'intent_tests.csv' and print accuracy."""
    temp_mem = os.path.join(BASE_DIR, "_tmp_intent_mem.json")
    if os.path.exists(temp_mem):
        os.remove(temp_mem)

    assistant = OfficerAssistant(memory_path=temp_mem)
    test_cases = [
        ("Show me the loan application details for A0042", "loan_lookup"),
        ("What is the status of applicant A0105?", "loan_lookup"),
        ("Calculate the monthly EMI for A0042", "emi"),
        ("What would the EMI be on 300000 at 14 percent for 36 months?", "emi"),
        ("Will it rain in Rajkot today?", "weather"),
        ("Check the weather forecast for Surat before my field visit", "weather"),
        ("Share the latest RBI repo rate news headlines", "news"),
        ("Get financial news on MSME credit Gujarat", "news"),
        ("For A0042, give the EMI, tell me if tomorrow is safe to visit, and share RBI repo rate news", "multi"),
        ("Check A0015 loan status and tell me the rain chance in Gandhinagar", "multi"),
        ("Hello! Good morning.", "chitchat"),
        ("Thanks a lot for the quick help!", "chitchat"),
    ]

    rows = []
    correct = 0
    for msg, exp_intent in test_cases:
        pred = assistant.classify_intent(msg)["intent"]
        is_ok = int(pred == exp_intent)
        correct += is_ok
        rows.append({
            "message": msg,
            "expected_intent": exp_intent,
            "predicted_intent": pred,
            "correct": is_ok
        })

    with open(INTENT_TESTS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["message", "expected_intent", "predicted_intent", "correct"])
        writer.writeheader()
        writer.writerows(rows)

    if os.path.exists(temp_mem):
        os.remove(temp_mem)

    acc_pct = round((correct / len(test_cases)) * 100.0, 2)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nIntent Classification Accuracy: {correct}/{len(test_cases)} ({acc_pct}%) | Saved '{INTENT_TESTS_CSV}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NBFC Officer Assistant with Intent & Memory")
    parser.add_argument("--run-intent-tests", action="store_true", help="Run 12-message intent test suite")
    parser.add_argument("--message", type=str, default=None, help="Run a single message turn using persistent memory")
    parser.add_argument("--reset-memory", action="store_true", help="Reset assistant_memory.json before running")
    args = parser.parse_args()

    if args.reset_memory and os.path.exists(MEMORY_JSON):
        os.remove(MEMORY_JSON)

    if args.run_intent_tests:
        run_intent_tests()
    elif args.message:
        bot = OfficerAssistant(memory_path=MEMORY_JSON)
        res = bot.handle_message(args.message)
        print(f"User   : {res['question']}")
        print(f"Intent : {res['intent']}")
        print(f"Tools  : {[t['tool'] for t in res['tool_calls']]}")
        print(f"Answer : {res['answer']}")
        print(f"Memory : {json.dumps(res['memory_snapshot'])}")
    else:
        run_intent_tests()
