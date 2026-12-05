import difflib
import json
import os
import re
import time
import urllib.request
from drying_tools import get_hourly_forecast, best_drying_window, advisory


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AGENT_OUTPUTS_PATH = os.path.join(BASE_DIR, "drying_agent_outputs.json")
KNOWN_CITIES = ["Ahmedabad", "Surat", "Rajkot"]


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


def extract_city_with_llm(user_message: str):
    """Extract and spell-correct city name from free text at temperature=0."""
    prompt = (
        "Extract the Indian city name from the user's laundry drying message and correct minor spelling mistakes "
        "(e.g., 'Ahmedabd' -> 'Ahmedabad'). If no city is mentioned, return null.\n"
        "Respond strictly in JSON: {\"city\": <string or null>}.\n"
        f"Message: {user_message}"
    )
    raw = _call_llm_temp0(prompt, expect_json=True)
    if raw:
        try:
            parsed = json.loads(raw)
            city = parsed.get("city")
            return city.strip() if isinstance(city, str) and city.strip() else None
        except Exception:
            pass

    tokens = re.findall(r"[A-Za-z]+", user_message)
    for tok in tokens:
        if tok.lower() in {c.lower() for c in KNOWN_CITIES}:
            for c in KNOWN_CITIES:
                if c.lower() == tok.lower():
                    return c
        matches = difflib.get_close_matches(tok.lower(), [c.lower() for c in KNOWN_CITIES], n=1, cutoff=0.78)
        if matches:
            for c in KNOWN_CITIES:
                if c.lower() == matches[0]:
                    return c
    return None


def run_drying_advisor(user_message: str) -> dict:
    """
    Pull city from free text, call drying tools, and generate a two-sentence reply quoting
    the window, average temperature, and advisory (or ask for the city if missing).
    """
    extracted_city = extract_city_with_llm(user_message)
    if not extracted_city:
        clarification = (
            "I would be happy to check the best laundry drying window for you, but your message did not mention a city. "
            "Could you please tell me which city (such as Ahmedabad, Surat, or Rajkot) you want the forecast for?"
        )
        return {
            "user_message": user_message,
            "extracted_city": None,
            "tool_calls": [],
            "window": None,
            "advisory": None,
            "reply": clarification
        }

    saved_json = os.path.join(BASE_DIR, f"forecast_{extracted_city.lower()}.json")
    if os.path.exists(saved_json):
        with open(saved_json, "r", encoding="utf-8") as f:
            forecast = json.load(f)
    else:
        forecast = get_hourly_forecast(extracted_city)

    window = best_drying_window(forecast, hours=3)
    adv = advisory(window)

    synth_prompt = (
        "Write an exact two-sentence reply for a laundry customer quoting the best 3-hour drying window, "
        "the average temperature in °C, and the drying advisory.\n"
        f"Data: {json.dumps({'city': forecast['city'], 'window': window['window_label'], 'avg_temp_c': window['avg_temperature_2m'], 'advisory': adv})}"
    )
    llm_reply = _call_llm_temp0(synth_prompt, expect_json=False)
    if llm_reply and len([s for s in llm_reply.split(".") if s.strip()]) == 2:
        reply = llm_reply
    else:
        reply = (
            f"For {forecast['city']}, the best 3-hour laundry drying window is {window['window_label']} "
            f"with an average temperature of {window['avg_temperature_2m']}°C. "
            f"Based on the rain and humidity forecast, our recommendation is: {adv}."
        )

    return {
        "user_message": user_message,
        "extracted_city": forecast["city"],
        "tool_calls": ["get_hourly_forecast", "best_drying_window", "advisory"],
        "window": window,
        "advisory": adv,
        "reply": reply
    }


if __name__ == "__main__":
    messages = [
        "When should I hang my bedsheets out to dry in Ahmedabad today?",
        "Can you check laundry drying conditions for Ahmedabd right now?",
        "What is the best 3-hour slot to dry clothes in Surat?",
        "Will my washed clothes dry outside in Rajkot today?",
        "When is the best time to dry my laundry outside today?"
    ]

    outputs = []
    for msg in messages:
        res = run_drying_advisor(msg)
        outputs.append(res)
        print(f"User : {msg}")
        print(f"City : {res['extracted_city']} | Advisory: {res['advisory']}")
        print(f"Reply: {res['reply']}\n")
        time.sleep(0.02)

    with open(AGENT_OUTPUTS_PATH, "w", encoding="utf-8") as f:
        json.dump(outputs, f, indent=2)
    print(f"Saved '{AGENT_OUTPUTS_PATH}' with {len(outputs)} conversation outputs.")
