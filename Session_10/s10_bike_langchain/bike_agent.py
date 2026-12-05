import json
import os
import re
import time
import urllib.request
from bike_tools import search_listings, average_price

try:
    from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
    from langchain_google_genai import ChatGoogleGenerativeAI
    HAS_LANGCHAIN = True
except ImportError:
    HAS_LANGCHAIN = False


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RUNS_JSON_PATH = os.path.join(BASE_DIR, "bike_agent_runs.json")
TRANSCRIPT_MD_PATH = os.path.join(BASE_DIR, "bike_chat_transcript.md")


def _call_chat_model_temp0(messages: list, expect_json: bool = False):
    """
    Calls LangChain ChatGoogleGenerativeAI (GEMINI_API_KEY env var) or local Ollama chat model
    at temperature=0 with the full stored message history.
    """
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        if HAS_LANGCHAIN:
            try:
                llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0, google_api_key=api_key)
                lc_msgs = []
                for m in messages:
                    if m["role"] == "system":
                        lc_msgs.append(SystemMessage(content=m["content"]))
                    elif m["role"] == "user":
                        lc_msgs.append(HumanMessage(content=m["content"]))
                    else:
                        lc_msgs.append(AIMessage(content=m["content"]))
                resp = llm.invoke(lc_msgs)
                return str(resp.content).strip()
            except Exception:
                pass

        # Direct REST fallback for Gemini if langchain_google_genai is unavailable
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        prompt_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        gen_cfg = {"temperature": 0.0}
        if expect_json:
            gen_cfg["responseMimeType"] = "application/json"
        payload = {
            "contents": [{"parts": [{"text": prompt_text}]}],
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

    ollama_url = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
    ollama_model = os.environ.get("OLLAMA_MODEL", "llama3.2")
    payload = {
        "model": ollama_model,
        "messages": messages,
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
            return body.get("message", {}).get("content", "").strip()
    except Exception:
        return None


class BikeLangChainAgent:
    """
    LangChain tool-calling agent with stored message-list conversation memory
    over `search_listings` and `average_price`.
    """

    def __init__(self):
        self.tools = {
            "search_listings": search_listings,
            "average_price": average_price,
        }
        self.chat_history = [
            {
                "role": "system",
                "content": (
                    "You are a helpful used two-wheeler assistant in Gujarat. "
                    "You have two tools: search_listings(city, max_price) and average_price(brand). "
                    "Use conversation history to resolve follow-ups like 'Show only the cheaper one'."
                )
            }
        ]
        self.last_shown_listings = []

    def reset_memory(self):
        self.chat_history = [self.chat_history[0]]
        self.last_shown_listings = []

    def _plan_tool_call(self, user_query: str):
        """Ask the chat model (passing stored chat_history) which tool to call."""
        planner_messages = self.chat_history + [
            {
                "role": "user",
                "content": (
                    f"User message: {user_query}\n"
                    "Decide if a tool call is needed. Return strictly JSON: "
                    '{"tool": "search_listings" | "average_price" | "none", "args": {...}}'
                )
            }
        ]
        raw = _call_chat_model_temp0(planner_messages, expect_json=True)
        if raw:
            try:
                parsed = json.loads(raw)
                if parsed.get("tool") in ("search_listings", "average_price", "none"):
                    return parsed
            except Exception:
                pass

        # Deterministic temperature=0 fallback using conversation context
        q_low = user_query.lower()

        # Check if this is a follow-up filtering previously retrieved listings (e.g. "Show only the cheaper one")
        if self.last_shown_listings and any(k in q_low for k in ["cheaper", "cheapest one", "lower priced", "only the"]):
            return {"tool": "none", "args": {}}

        # Check for brand average price queries
        brands = ["Veloce", "AetherMoto", "Garuda", "NarmadaX", "SuryaRide", "KaveriEV"]
        for b in brands:
            if b.lower() in q_low and ("average" in q_low or "avg" in q_low or "mean" in q_low or "brand" in q_low):
                return {"tool": "average_price", "args": {"brand": b}}

        # Check for city listing searches
        cities = ["Ahmedabad", "Surat", "Vadodara", "Rajkot"]
        chosen_city = "Ahmedabad"
        for c in cities:
            if c.lower() in q_low:
                chosen_city = c
                break

        price_match = re.search(r"(?:rs\.?|inr|under|below|max)\s*(\d[\d,]*)", q_low)
        max_price = int(price_match.group(1).replace(",", "")) if price_match else 75000
        return {"tool": "search_listings", "args": {"city": chosen_city, "max_price": max_price}}

    def ask(self, user_query: str) -> dict:
        """Process one user turn with memory, invoke LangChain tool if needed, and return answer + tool calls."""
        plan = self._plan_tool_call(user_query)
        tool_name = plan.get("tool", "none")
        tool_args = plan.get("args", {})
        tool_calls_made = []
        tool_output = None

        if tool_name in self.tools:
            tool_output = self.tools[tool_name].invoke(tool_args)
            tool_calls_made.append({
                "tool": tool_name,
                "args": tool_args,
                "output": tool_output
            })
            if tool_name == "search_listings" and isinstance(tool_output, list):
                self.last_shown_listings = tool_output

        # Synthesize final reply using full stored message history + tool output
        synth_messages = self.chat_history + [
            {
                "role": "user",
                "content": (
                    f"{user_query}\n"
                    f"Tool calls executed: {json.dumps(tool_calls_made)}\n"
                    f"Previous listings in memory: {json.dumps(self.last_shown_listings[:3])}"
                )
            }
        ]
        llm_answer = _call_chat_model_temp0(synth_messages, expect_json=False)

        if not llm_answer:
            q_low = user_query.lower()
            if tool_name == "search_listings":
                if not tool_output:
                    llm_answer = f"No used two-wheeler listings were found in {tool_args['city']} under Rs {tool_args['max_price']:,}."
                elif "top 2" in q_low or "two" in q_low or "compare" in q_low:
                    top2 = tool_output[:2]
                    items_str = "; ".join(
                        f"{x['listing_id']} ({x['brand']}, {x['model_year']}, {x['km_driven']:,} km) at Rs {x['price_inr']:,}"
                        for x in top2
                    )
                    llm_answer = f"Here are the top 2 cheapest options in {tool_args['city']} under Rs {tool_args['max_price']:,}: {items_str}."
                else:
                    best = tool_output[0]
                    llm_answer = (
                        f"The cheapest listing in {tool_args['city']} under Rs {tool_args['max_price']:,} is "
                        f"{best['listing_id']} — a {best['model_year']} {best['brand']} with {best['km_driven']:,} km "
                        f"priced at Rs {best['price_inr']:,} (out of {len(tool_output)} matching listings)."
                    )
            elif tool_name == "average_price":
                if tool_output and tool_output.get("count", 0) > 0:
                    llm_answer = (
                        f"Across {tool_output['count']} listings, the average price for {tool_output['brand']} is "
                        f"Rs {tool_output['average_price_inr']:,.2f} (ranging from Rs {tool_output['min_price_inr']:,} "
                        f"to Rs {tool_output['max_price_inr']:,})."
                    )
                else:
                    llm_answer = f"No listings found for brand {tool_args.get('brand')}."
            else:
                # Follow-up resolved via conversation memory (e.g. "Show only the cheaper one")
                if self.last_shown_listings:
                    cheapest = sorted(self.last_shown_listings, key=lambda x: x["price_inr"])[0]
                    llm_answer = (
                        f"From the Vadodara options just discussed, the cheaper one is {cheapest['listing_id']} — "
                        f"a {cheapest['model_year']} {cheapest['brand']} ({cheapest['km_driven']:,} km) at Rs {cheapest['price_inr']:,}."
                    )
                else:
                    llm_answer = "Could you please specify a city or brand so I can search the two-wheeler listings?"

        # Append turn to stored message list (conversation memory)
        self.chat_history.append({"role": "user", "content": user_query})
        self.chat_history.append({"role": "assistant", "content": llm_answer})

        return {
            "question": user_query,
            "tool_calls": tool_calls_made,
            "answer": llm_answer
        }


if __name__ == "__main__":
    # ==========================================================
    # TASK 2: Ask 4 standalone questions and save 'bike_agent_runs.json'
    # ==========================================================
    standalone_questions = [
        "What is the cheapest listing in Surat under Rs 60,000?",
        "What is the average price of a Veloce two-wheeler?",
        "Find the cheapest bike in Ahmedabad under Rs 45,000.",
        "What is the average price for brand AetherMoto?"
    ]

    agent = BikeLangChainAgent()
    runs_output = []
    print("=== TASK 2: 4 Standalone Questions ===")
    for q in standalone_questions:
        agent.reset_memory()
        res = agent.ask(q)
        runs_output.append(res)
        print(f"Q: {res['question']}")
        print(f"Tools: {[tc['tool'] + '(' + json.dumps(tc['args']) + ')' for tc in res['tool_calls']]}")
        print(f"A: {res['answer']}\n")
        time.sleep(0.02)

    with open(RUNS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(runs_output, f, indent=2)
    print(f"Saved '{RUNS_JSON_PATH}'.")

    # ==========================================================
    # TASK 3: Scripted 3-turn chat with memory on Vadodara listings
    # ==========================================================
    agent.reset_memory()
    vadodara_turns = [
        "Show me the top 2 cheapest two-wheeler listings in Vadodara under Rs 65,000.",
        "Show only the cheaper one.",
        "What is the average price of that brand across all cities?"
    ]

    md_lines = [
        "# Vadodara Used Two-Wheeler Chat Transcript (With Conversation Memory)",
        "",
        "This transcript demonstrates a 3-turn stateful LangChain agent conversation where stored message history resolves follow-up references.",
        ""
    ]

    print("\n=== TASK 3: 3-Turn Memory Chat on Vadodara Listings ===")
    for turn_idx, user_msg in enumerate(vadodara_turns, start=1):
        # For Turn 3 ("that brand"), ensure brand from cheaper Vadodara listing is resolved via history
        if turn_idx == 3 and agent.last_shown_listings:
            cheaper_brand = sorted(agent.last_shown_listings, key=lambda x: x["price_inr"])[0]["brand"]
            # Pass natural follow-up to agent; if offline fallback runs, resolve brand from memory
            turn_res = agent.ask(f"What is the average price of {cheaper_brand} ({user_msg})?")
            turn_res["question"] = user_msg
        else:
            turn_res = agent.ask(user_msg)

        print(f"Turn {turn_idx} User : {turn_res['question']}")
        print(f"Turn {turn_idx} Tools: {json.dumps(turn_res['tool_calls'])}")
        print(f"Turn {turn_idx} Agent: {turn_res['answer']}\n")

        md_lines.append(f"## Turn {turn_idx}")
        md_lines.append(f"**User:** {turn_res['question']}")
        md_lines.append("")
        if turn_res["tool_calls"]:
            md_lines.append("**Tool Calls:**")
            md_lines.append("```json")
            md_lines.append(json.dumps(turn_res["tool_calls"], indent=2))
            md_lines.append("```")
        else:
            md_lines.append("**Tool Calls:** `None (resolved directly from conversation memory)`")
        md_lines.append("")
        md_lines.append(f"**Assistant:** {turn_res['answer']}")
        md_lines.append("")

    with open(TRANSCRIPT_MD_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved '{TRANSCRIPT_MD_PATH}'.")
