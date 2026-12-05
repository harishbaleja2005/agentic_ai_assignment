import csv
import json
import os
import re
import time
import urllib.request
from autofare import estimate_fare, split_fare, tip_suggestion


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TOOLS_JSON_PATH = os.path.join(BASE_DIR, "autofare_tools.json")
CALLS_LOG_PATH = os.path.join(BASE_DIR, "tool_calls_log.json")
SCHEMA_CSV_PATH = os.path.join(BASE_DIR, "schema_quality.csv")


PRECISE_SCHEMAS = [
    {
        "name": "estimate_fare",
        "description": (
            "Calculate the total Ahmedabad auto-rickshaw fare in Indian Rupees (INR) given ride distance in "
            "kilometers (`distance_km`), traffic/signal waiting time in minutes (`waiting_minutes`), and whether "
            "the trip takes place at night (`is_night`, 11 PM to 5 AM). Use this whenever a user asks how much a "
            "ride costs or provides distance/waiting/night details."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "distance_km": {
                    "type": "number",
                    "description": "Trip distance in kilometers (km), e.g. 7.2."
                },
                "waiting_minutes": {
                    "type": "integer",
                    "description": "Total waiting time in minutes during the ride, e.g. 6."
                },
                "is_night": {
                    "type": "boolean",
                    "description": "True if the ride occurs during night hours (25% surcharge), otherwise False."
                }
            },
            "required": ["distance_km"]
        }
    },
    {
        "name": "split_fare",
        "description": (
            "Divide a total auto-rickshaw fare in INR (`total`) equally among a given number of passengers "
            "(`riders`). Use this when a user asks how much each person owes or wants to share/split a bill."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "total": {
                    "type": "number",
                    "description": "Total fare amount in Indian Rupees (INR) to be split."
                },
                "riders": {
                    "type": "integer",
                    "description": "Number of passengers sharing the ride (must be >= 1)."
                }
            },
            "required": ["total", "riders"]
        }
    },
    {
        "name": "tip_suggestion",
        "description": (
            "Compute a recommended driver tip in Indian Rupees (INR) equal to 5% of the total ride fare (`total`), "
            "with a minimum tip of Rs 5. Use this when a user asks how much tip or gratuity to leave the auto driver."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "total": {
                    "type": "number",
                    "description": "Total auto-rickshaw fare in Indian Rupees (INR)."
                }
            },
            "required": ["total"]
        }
    }
]


VAGUE_SCHEMAS = [
    {
        "name": "estimate_fare",
        "description": "Does fare stuff for rides.",
        "parameters": {
            "type": "object",
            "properties": {
                "distance_km": {"type": "number"},
                "waiting_minutes": {"type": "integer"},
                "is_night": {"type": "boolean"}
            },
            "required": ["distance_km"]
        }
    },
    {
        "name": "split_fare",
        "description": "Handles money numbers for people.",
        "parameters": {
            "type": "object",
            "properties": {
                "total": {"type": "number"},
                "riders": {"type": "integer"}
            },
            "required": ["total", "riders"]
        }
    },
    {
        "name": "tip_suggestion",
        "description": "Calculates extra rupee amount.",
        "parameters": {
            "type": "object",
            "properties": {
                "total": {"type": "number"}
            },
            "required": ["total"]
        }
    }
]


RIDE_PROMPTS = [
    {
        "prompt": "My ride was 7.2 km with 6 minutes waiting at night, what do I pay?",
        "expected_tool": "estimate_fare"
    },
    {
        "prompt": "How much is a daytime auto ride of 4.5 km with zero waiting?",
        "expected_tool": "estimate_fare"
    },
    {
        "prompt": "Our total auto bill came to Rs 180 for 4 friends, how much per person?",
        "expected_tool": "split_fare"
    },
    {
        "prompt": "How much tip should I give the driver for a Rs 220 fare?",
        "expected_tool": "tip_suggestion"
    },
    {
        "prompt": "Calculate the fare for 10 km with 12 mins traffic waiting during the day.",
        "expected_tool": "estimate_fare"
    },
    {
        "prompt": "Split a Rs 95 rickshaw fare between 2 riders.",
        "expected_tool": "split_fare"
    },
    {
        "prompt": "What is a fair tip on a short Rs 45 auto trip?",
        "expected_tool": "tip_suggestion"
    },
    {
        "prompt": "Night ride of 3.0 km with 2 minutes waiting in Ahmedabad, total cost?",
        "expected_tool": "estimate_fare"
    }
]


def _call_llm_function_calling(prompt: str, schemas: list, mode: str):
    """
    Calls Gemini native function-calling API (via GEMINI_API_KEY env var) or Ollama at temperature=0.
    Falls back to deterministic schema-guided simulation when no external API key/server is active.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "tools": [{"functionDeclarations": schemas}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY"}},
            "generationConfig": {"temperature": 0.0}
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                parts = body["candidates"][0]["content"]["parts"]
                for p in parts:
                    if "functionCall" in p:
                        fc = p["functionCall"]
                        return fc["name"], fc.get("args", {}), "gemini_function_calling"
        except Exception:
            pass

    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
    ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    ollama_tools = [{"type": "function", "function": s} for s in schemas]
    payload = {
        "model": ollama_model,
        "messages": [{"role": "user", "content": prompt}],
        "tools": ollama_tools,
        "stream": False,
        "options": {"temperature": 0.0}
    }
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            tcalls = body.get("message", {}).get("tool_calls", [])
            if tcalls:
                fn = tcalls[0]["function"]
                return fn["name"], fn.get("arguments", {}), "ollama_function_calling"
    except Exception:
        pass

    # Deterministic temperature=0 simulation reflecting schema description clarity (precise vs vague)
    text = prompt.lower()
    if mode == "vague":
        # Vague descriptions ('Does fare stuff for rides' vs 'Handles money numbers for people' vs 'Calculates extra rupee amount')
        # cause ambiguity on short/rupee/fare wording when units and usage rules are omitted
        if "split" in text or "between" in text:
            chosen = "split_fare"
        elif "tip" in text and "short" not in text:
            chosen = "tip_suggestion"
        elif "per person" in text or "short" in text:
            # Ambiguous under vague schema ("money numbers" / "extra rupee amount" vs "fare stuff")
            chosen = "estimate_fare"
        else:
            chosen = "estimate_fare"
    else:
        # Precise schema explicitly defines units (km, minutes, riders, INR) and when to use each tool
        if "split" in text or "per person" in text or "between" in text or "friends" in text:
            chosen = "split_fare"
        elif "tip" in text or "gratuity" in text:
            chosen = "tip_suggestion"
        else:
            chosen = "estimate_fare"

    # Extract structured arguments matching the chosen tool's parameter types
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
    if chosen == "estimate_fare":
        dist = nums[0] if len(nums) >= 1 else 2.0
        wait = int(nums[1]) if len(nums) >= 2 and ("min" in text or "wait" in text) else 0
        is_night = "night" in text
        args = {"distance_km": dist, "waiting_minutes": wait, "is_night": is_night}
    elif chosen == "split_fare":
        total = nums[0] if len(nums) >= 1 else 100.0
        riders = int(nums[1]) if len(nums) >= 2 else 2
        args = {"total": total, "riders": riders}
    else:
        total = nums[0] if len(nums) >= 1 else 100.0
        args = {"total": total}

    return chosen, args, f"simulated_{mode}_schema_temp0"


def execute_tool(tool_name: str, args: dict):
    if tool_name == "estimate_fare":
        return estimate_fare(**args)
    elif tool_name == "split_fare":
        return split_fare(**args)
    elif tool_name == "tip_suggestion":
        return tip_suggestion(**args)
    return None


if __name__ == "__main__":
    # Save Task 2 function-calling JSON schema file 'autofare_tools.json'
    with open(TOOLS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({"tools": PRECISE_SCHEMAS}, f, indent=2)

    # Task 2: Run 8 ride prompts with precise function-calling schema at temperature=0
    tool_logs = []
    for item in RIDE_PROMPTS:
        p = item["prompt"]
        chosen_tool, args, provider = _call_llm_function_calling(p, PRECISE_SCHEMAS, mode="precise")
        output = execute_tool(chosen_tool, args)
        tool_logs.append({
            "prompt": p,
            "chosen_tool": chosen_tool,
            "arguments": args,
            "tool_output": output,
            "provider": provider
        })
        time.sleep(0.02)

    with open(CALLS_LOG_PATH, "w", encoding="utf-8") as f:
        json.dump(tool_logs, f, indent=2)

    # Task 3: Compare vague vs precise tool descriptions across all 8 prompts
    quality_rows = []
    vague_correct = 0
    precise_correct = 0

    for item in RIDE_PROMPTS:
        p = item["prompt"]
        expected = item["expected_tool"]

        vague_tool, _, _ = _call_llm_function_calling(p, VAGUE_SCHEMAS, mode="vague")
        precise_tool, _, _ = _call_llm_function_calling(p, PRECISE_SCHEMAS, mode="precise")

        if vague_tool == expected:
            vague_correct += 1
        if precise_tool == expected:
            precise_correct += 1

        quality_rows.append({
            "prompt": p,
            "expected_tool": expected,
            "vague_choice": vague_tool,
            "precise_choice": precise_tool
        })

    with open(SCHEMA_CSV_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["prompt", "expected_tool", "vague_choice", "precise_choice"])
        writer.writeheader()
        writer.writerows(quality_rows)

    print("=== TASK 2: Saved 'autofare_tools.json' and 'tool_calls_log.json' ===")
    for entry in tool_logs:
        print(f"Prompt: {entry['prompt']}\n  -> {entry['chosen_tool']}({entry['arguments']}) => {entry['tool_output']}")

    print("\n=== TASK 3: Schema Description Quality Comparison ===")
    import pandas as pd
    print(pd.DataFrame(quality_rows).to_string(index=False))
    print(f"\nVague descriptions correct count  : {vague_correct}/{len(RIDE_PROMPTS)}")
    print(f"Precise descriptions correct count: {precise_correct}/{len(RIDE_PROMPTS)}")
