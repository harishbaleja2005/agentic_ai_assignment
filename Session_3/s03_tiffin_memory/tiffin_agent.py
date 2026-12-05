import argparse
import collections
import csv
import json
import os
import re
import time
import urllib.request


SERVICE_NAME = "Annapurna Ghar-Ka-Tiffin"


class TiffinAgent:
    def __init__(self, customer="guest", memory_file="customer_memory.json", use_contextual_memory=True):
        self.customer = customer.lower().strip()
        self.memory_file = memory_file
        self.use_contextual_memory = use_contextual_memory
        self.short_term_memory = collections.deque(maxlen=5)
        self.long_term_memory = self._load_long_term_memory()
        self.last_prompt_chars = 0
        self.last_provider = "offline"

    def _load_long_term_memory(self):
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        else:
            data = {}
        if self.customer not in data:
            data[self.customer] = {
                "meal_type": None,
                "spice_level": None,
                "allergies": []
            }
        return data

    def _save_long_term_memory(self):
        with open(self.memory_file, "w", encoding="utf-8") as f:
            json.dump(self.long_term_memory, f, indent=2)

    def perceive(self, user_text):
        """Extract order intent, meal type, spice level, and allergies from user_text."""
        text = user_text.lower()
        extracted = {
            "raw_text": user_text,
            "meal_type": None,
            "spice_level": None,
            "allergies": [],
            "is_usual_request": any(w in text for w in ["usual", "same as", "regular", "repeat"])
        }

        if any(w in text for w in ["jain", "no onion", "no garlic"]):
            extracted["meal_type"] = "Jain Veg"
        elif any(w in text for w in ["keto", "low carb", "high protein"]):
            extracted["meal_type"] = "High-Protein Low-Carb"
        elif any(w in text for w in ["non-veg", "non veg", "chicken", "egg"]):
            extracted["meal_type"] = "Non-Veg"
        elif any(w in text for w in ["veg", "vegetarian", "dal", "roti", "sabzi", "thali"]):
            extracted["meal_type"] = "Pure Veg"

        if any(w in text for w in ["extra spicy", "very spicy", "hot"]):
            extracted["spice_level"] = "high"
        elif any(w in text for w in ["mild", "less spicy", "low spice", "no chili"]):
            extracted["spice_level"] = "mild"
        elif any(w in text for w in ["medium spice", "medium spicy", "moderate"]):
            extracted["spice_level"] = "medium"

        allergy_patterns = [
            (r"peanut|groundnut", "peanuts"),
            (r"dairy|milk|paneer|lactose|curd|ghee", "dairy"),
            (r"gluten|wheat|maida", "gluten"),
            (r"soy|soya", "soy"),
            (r"nut|almond|cashew", "tree_nuts"),
            (r"mushroom", "mushrooms")
        ]
        for pattern, label in allergy_patterns:
            if re.search(pattern, text):
                if any(neg in text for neg in ["allergic", "allergy", "no ", "avoid", "without", "intolerant"]):
                    extracted["allergies"].append(label)

        return extracted

    def _select_contextual_memory(self, user_text):
        """Include only stored memory items that share a keyword with the current message."""
        cust_mem = self.long_term_memory.get(self.customer, {})
        if not self.use_contextual_memory:
            return cust_mem

        msg_tokens = set(re.findall(r"[a-z]+", user_text.lower()))
        # Trigger keywords per memory attribute
        attribute_keywords = {
            "meal_type": {"meal", "tiffin", "thali", "veg", "jain", "food", "lunch", "dinner", "usual", "order", "send", "eat"},
            "spice_level": {"spice", "spicy", "mild", "hot", "chili", "flavour", "flavor", "taste", "usual", "order", "send"},
            "allergies": {"allergy", "allergic", "allergies", "peanut", "dairy", "milk", "gluten", "nut", "safe", "avoid", "usual", "order", "send"}
        }

        filtered = {}
        for key, val in cust_mem.items():
            if not val:
                continue
            val_tokens = set(re.findall(r"[a-z]+", str(val).lower()))
            shared = msg_tokens & (attribute_keywords.get(key, set()) | val_tokens)
            if shared:
                filtered[key] = val
        return filtered

    def _call_llm(self, prompt):
        """Call Gemini free tier (GEMINI_API_KEY) or Ollama at temperature=0, with deterministic offline fallback."""
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if api_key:
            self.last_provider = "gemini"
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.0}
            }
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"}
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
        req = urllib.request.Request(
            ollama_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                self.last_provider = "ollama"
                return body.get("response", "").strip()
        except Exception:
            self.last_provider = "offline_temperature_0"
            return None

    def think(self, perceived_state):
        """Build prompt with short-term + selected long-term memory and generate response at temperature=0."""
        user_text = perceived_state["raw_text"]
        selected_mem = self._select_contextual_memory(user_text)
        recent_turns = list(self.short_term_memory)

        prompt = (
            f"You are the order assistant for {SERVICE_NAME}.\n"
            f"Customer: {self.customer}\n"
            f"Relevant Long-Term Memory: {json.dumps(selected_mem)}\n"
            f"Recent Conversation (last 5 turns): {json.dumps(recent_turns)}\n"
            f"Current Message: {user_text}\n"
            "Respond concisely confirming the tiffin order/query using any relevant preferences and allergy constraints."
        )
        self.last_prompt_chars = len(prompt)

        llm_reply = self._call_llm(prompt)
        if llm_reply:
            return llm_reply

        # Deterministic temperature=0 synthesis when no external API key/Ollama daemon is active
        cust_mem = self.long_term_memory.get(self.customer, {})
        effective_meal = perceived_state["meal_type"] or selected_mem.get("meal_type") or cust_mem.get("meal_type") or "Standard Veg"
        effective_spice = perceived_state["spice_level"] or selected_mem.get("spice_level") or cust_mem.get("spice_level") or "medium"
        effective_allergies = sorted(set((selected_mem.get("allergies") or []) + perceived_state["allergies"]))

        allergy_note = f" | Strictly avoiding: {', '.join(effective_allergies)}" if effective_allergies else ""
        if "menu" in user_text.lower() or "options" in user_text.lower():
            return f"[{SERVICE_NAME}] Today's menu has Pure Veg, Jain Veg, High-Protein, and Non-Veg tiffins. Customizing for {self.customer}: {effective_meal}, {effective_spice} spice{allergy_note}."
        elif "allergy" in user_text.lower() or "allergies" in user_text.lower() or "safe" in user_text.lower():
            known_a = selected_mem.get("allergies") or effective_allergies
            return f"[{SERVICE_NAME}] Allergy check for {self.customer}: kitchen flagged to exclude {', '.join(known_a) if known_a else 'no recorded allergens'}."
        elif "spice" in user_text.lower():
            known_s = selected_mem.get("spice_level") or effective_spice
            return f"[{SERVICE_NAME}] Spice preference on file for {self.customer}: {known_s} spice."
        elif "time" in user_text.lower() or "delivery" in user_text.lower():
            return f"[{SERVICE_NAME}] Lunch tiffins dispatch at 12:15 PM and dinner at 7:45 PM for {self.customer}."
        else:
            return f"[{SERVICE_NAME}] Order confirmed for {self.customer}: {effective_meal} tiffin ({effective_spice} spice){allergy_note}."

    def act(self, user_text, reply_text):
        """Record turn in short-term memory deque(maxlen=5)."""
        self.short_term_memory.append({"user": user_text, "agent": reply_text})
        return reply_text

    def learn(self, perceived_state):
        """Update long-term memory in customer_memory.json after every order message."""
        cust_mem = self.long_term_memory[self.customer]
        if perceived_state["meal_type"]:
            cust_mem["meal_type"] = perceived_state["meal_type"]
        if perceived_state["spice_level"]:
            cust_mem["spice_level"] = perceived_state["spice_level"]
        if perceived_state["allergies"]:
            existing = set(cust_mem.get("allergies") or [])
            existing.update(perceived_state["allergies"])
            cust_mem["allergies"] = sorted(existing)
        self._save_long_term_memory()

    def run_turn(self, user_text):
        state = self.perceive(user_text)
        reply = self.think(state)
        self.act(user_text, reply)
        self.learn(state)
        return reply


def run_short_term_demo(base_dir):
    """Task 3: Run a scripted 7-message chat with deque(maxlen=5) and save memory after every turn."""
    mem_path = os.path.join(base_dir, "_demo_short_term_mem.json")
    if os.path.exists(mem_path):
        os.remove(mem_path)

    agent = TiffinAgent(customer="rohan", memory_file=mem_path, use_contextual_memory=True)
    scripted_messages = [
        "Hi, I want to start a lunch tiffin subscription.",
        "I prefer a Pure Veg meal.",
        "Keep the spice level mild please.",
        "Also I am allergic to peanuts, strictly no peanuts.",
        "What time does lunch delivery arrive?",
        "Great, book my tiffin for tomorrow.",
        "Send my usual tiffin again on Friday."
    ]

    log_lines = [f"Service: {SERVICE_NAME} | Short-Term Memory Limit: deque(maxlen=5)\n" + "=" * 72]
    for idx, msg in enumerate(scripted_messages, start=1):
        reply = agent.run_turn(msg)
        log_lines.append(f"\nTurn {idx}:")
        log_lines.append(f"  User : {msg}")
        log_lines.append(f"  Agent: {reply}")
        log_lines.append(f"  Short-Term Memory (len={len(agent.short_term_memory)}/5):")
        for m_idx, item in enumerate(agent.short_term_memory, start=1):
            log_lines.append(f"    [{m_idx}] U: {item['user']} -> A: {item['agent']}")

    out_path = os.path.join(base_dir, "short_term_log.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")

    if os.path.exists(mem_path):
        os.remove(mem_path)
    print(f"Saved 7-turn short-term memory log to '{out_path}'.")


def run_context_memory_benchmark(base_dir):
    """Task 2: Test 5 queries comparing full memory vs keyword-filtered contextual memory."""
    mem_path = os.path.join(base_dir, "customer_memory.json")
    queries = [
        "Send my usual",
        "What time is lunch delivery?",
        "Check my peanut allergy safety before cooking",
        "Keep my spice level mild today",
        "Show today's tiffin menu options"
    ]

    rows = []
    for q in queries:
        agent_full = TiffinAgent(customer="meera", memory_file=mem_path, use_contextual_memory=False)
        ans_full = agent_full.run_turn(q)
        chars_full = agent_full.last_prompt_chars

        agent_ctx = TiffinAgent(customer="meera", memory_file=mem_path, use_contextual_memory=True)
        ans_ctx = agent_ctx.run_turn(q)
        chars_ctx = agent_ctx.last_prompt_chars

        rows.append({
            "query": q,
            "full_memory_prompt_chars": chars_full,
            "full_memory_answer": ans_full,
            "contextual_memory_prompt_chars": chars_ctx,
            "contextual_memory_answer": ans_ctx,
            "chars_saved": chars_full - chars_ctx
        })
        time.sleep(0.02)

    csv_path = os.path.join(base_dir, "context_memory_test.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved contextual memory test results to '{csv_path}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Annapurna Ghar-Ka-Tiffin Agent")
    parser.add_argument("--customer", type=str, default=None, help="Customer name (e.g., meera)")
    parser.add_argument("--message", type=str, default=None, help="Single order message to process")
    parser.add_argument("--run-demo", action="store_true", help="Run 7-turn short-term memory demo")
    parser.add_argument("--run-context-test", action="store_true", help="Run 5-query contextual memory benchmark")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    mem_file = os.path.join(base_dir, "customer_memory.json")

    if args.customer and args.message:
        agent = TiffinAgent(customer=args.customer, memory_file=mem_file, use_contextual_memory=True)
        response = agent.run_turn(args.message)
        print(f"Customer: {args.customer}")
        print(f"Message : {args.message}")
        print(f"Reply   : {response}")
        print(f"Stored Long-Term Memory ({args.customer}): {json.dumps(agent.long_term_memory[agent.customer])}")
    elif args.run_demo:
        run_short_term_demo(base_dir)
    elif args.run_context_test:
        run_context_memory_benchmark(base_dir)
    else:
        run_short_term_demo(base_dir)
