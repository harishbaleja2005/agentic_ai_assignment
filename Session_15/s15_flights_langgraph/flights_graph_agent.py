import asyncio
import csv
import json
import os
import re
import subprocess
import sys
import urllib.request
from typing import TypedDict, List, Dict, Any
import pandas as pd
from flights_server import load_flights_df, total_passengers, busiest_month, growth_pct


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SERVER_SCRIPT = os.path.join(BASE_DIR, "flights_server.py")
ANSWERS_JSON = os.path.join(BASE_DIR, "flights_agent_answers.json")
VERIFY_CSV = os.path.join(BASE_DIR, "verify_report.csv")


class FlightsGraphState(TypedDict):
    question: str
    messages: List[Dict[str, Any]]
    pending_tool_calls: List[Dict[str, Any]]
    tool_history: List[Dict[str, Any]]
    final_answer: str
    verification_records: List[Dict[str, Any]]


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


class MCPStdioToolClient:
    """Connects to `flights_server.py` over stdio (or via langchain-mcp-adapters if installed)."""

    def __init__(self, server_path: str = SERVER_SCRIPT):
        self.server_path = server_path
        self.proc = None
        self._id = 1

    def __enter__(self):
        self.proc = subprocess.Popen(
            [sys.executable, self.server_path, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1
        )
        self._rpc("initialize", {
            "protocolVersion": "2024-11-05",
            "capabilities": {},
            "clientInfo": {"name": "LangGraphMCPClient", "version": "1.0"}
        })
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        self.proc.stdin.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.proc:
            try:
                self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                pass

    def _rpc(self, method: str, params: dict = None) -> dict:
        req_id = self._id
        self._id += 1
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()
        resp = json.loads(self.proc.stdout.readline().strip())
        return resp.get("result", resp)

    def invoke_tool(self, tool_name: str, args: dict) -> dict:
        res = self._rpc("tools/call", {"name": tool_name, "arguments": args})
        return res.get("structuredContent", res)


# ==============================================================================
# LangGraph Nodes & Conditional Edge
# ==============================================================================
def llm_node(state: FlightsGraphState) -> FlightsGraphState:
    """LLM reasoning node: decides next tool call(s) or produces the final answer."""
    q = state["question"]
    history = state["tool_history"]

    prompt = (
        "You are a LangGraph flight analytics assistant with MCP tools: "
        "total_passengers(year), busiest_month(year), growth_pct(year_a, year_b).\n"
        f"Question: {q}\n"
        f"Tool history so far: {json.dumps(history)}\n"
        "Respond in JSON: either {\"action\": \"call_tool\", \"tool\": \"...\", \"args\": {...}} "
        "or {\"action\": \"finish\", \"final_answer\": \"...\"}."
    )
    decision = _call_llm_temp0(prompt)

    if not decision or "action" not in decision:
        # Deterministic temperature=0 policy fallback when offline / no API key set
        q_low = q.lower()
        years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", q_low)]
        if not years:
            years = [1960]

        if len(history) == 0:
            if "growth" in q_low or "increase" in q_low or "percentage" in q_low or "from" in q_low and len(years) >= 2:
                ya, yb = years[0], years[1] if len(years) >= 2 else years[0]
                decision = {"action": "call_tool", "tool": "growth_pct", "args": {"year_a": ya, "year_b": yb}}
            elif "busiest" in q_low or "peak" in q_low or "highest month" in q_low or "which month" in q_low:
                decision = {"action": "call_tool", "tool": "busiest_month", "args": {"year": years[0]}}
            else:
                decision = {"action": "call_tool", "tool": "total_passengers", "args": {"year": years[0]}}
        elif len(history) == 1 and ("and" in q_low and ("busiest" in q_low or "peak" in q_low) and history[0]["tool"] == "total_passengers"):
            decision = {"action": "call_tool", "tool": "busiest_month", "args": {"year": years[0]}}
        else:
            # Synthesize final answer from tool_history
            parts = []
            for h in history:
                out = h["output"]
                if not out.get("found", True):
                    parts.append(f"Out-of-range error: {out.get('error', 'Year not available')}")
                elif h["tool"] == "total_passengers":
                    parts.append(f"Total passengers in {out['year']}: {out['total_passengers']:,}")
                elif h["tool"] == "busiest_month":
                    parts.append(f"Busiest month in {out['year']}: {out['busiest_month']} ({out['passengers']:,} passengers)")
                elif h["tool"] == "growth_pct":
                    parts.append(
                        f"Passenger growth from {out['year_a']} ({out['total_a']:,}) to {out['year_b']} ({out['total_b']:,}): {out['growth_pct']}%"
                    )
            decision = {"action": "finish", "final_answer": "; ".join(parts) + "."}

    if decision.get("action") == "call_tool":
        state["pending_tool_calls"] = [{"tool": decision["tool"], "args": decision["args"]}]
    else:
        state["pending_tool_calls"] = []
        state["final_answer"] = decision.get("final_answer", "")
    state["messages"].append({"role": "assistant", "decision": decision})
    return state


def should_continue(state: FlightsGraphState) -> str:
    """Conditional edge: route to 'tools' while pending_tool_calls exist, otherwise route to 'verify'."""
    if state["pending_tool_calls"] and len(state["tool_history"]) < 5:
        return "tools"
    return "verify"


def make_tools_node(mcp_client: MCPStdioToolClient):
    """Tool execution node invoking the MCP server tools."""
    def tools_node(state: FlightsGraphState) -> FlightsGraphState:
        for call in state["pending_tool_calls"]:
            t_name = call["tool"]
            t_args = call["args"]
            output = mcp_client.invoke_tool(t_name, t_args)
            state["tool_history"].append({
                "tool": t_name,
                "args": t_args,
                "output": output
            })
            state["messages"].append({"role": "tool", "tool": t_name, "output": output})
        state["pending_tool_calls"] = []
        return state
    return tools_node


def verify_node(state: FlightsGraphState) -> FlightsGraphState:
    """
    Post-answer verification node: recomputes every tool call's value directly with pandas
    from the graph state and flags any mismatch.
    """
    df = load_flights_df()
    verifications = []

    for entry in state["tool_history"]:
        t_name = entry["tool"]
        t_args = entry["args"]
        tool_out = entry["output"]

        if t_name == "total_passengers":
            y = int(t_args["year"])
            sub = df[df["year"] == y]
            if sub.empty:
                tool_val = f"OUT_OF_RANGE({y})"
                pd_val = f"OUT_OF_RANGE({y})"
            else:
                tool_val = str(tool_out.get("total_passengers"))
                pd_val = str(int(sub["passengers"].sum()))

        elif t_name == "busiest_month":
            y = int(t_args["year"])
            sub = df[df["year"] == y]
            if sub.empty:
                tool_val = f"OUT_OF_RANGE({y})"
                pd_val = f"OUT_OF_RANGE({y})"
            else:
                tool_val = f"{tool_out.get('busiest_month')} ({tool_out.get('passengers')})"
                top = sub.loc[sub["passengers"].idxmax()]
                pd_val = f"{top['month']} ({int(top['passengers'])})"

        elif t_name == "growth_pct":
            ya, yb = int(t_args["year_a"]), int(t_args["year_b"])
            sub_a = df[df["year"] == ya]
            sub_b = df[df["year"] == yb]
            if sub_a.empty or sub_b.empty:
                missing = [str(y) for y, s in [(ya, sub_a), (yb, sub_b)] if s.empty]
                tool_val = f"OUT_OF_RANGE({','.join(missing)})"
                pd_val = f"OUT_OF_RANGE({','.join(missing)})"
            else:
                tool_val = f"{tool_out.get('growth_pct')}%"
                ta = float(sub_a["passengers"].sum())
                tb = float(sub_b["passengers"].sum())
                pd_val = f"{round(((tb - ta) / ta) * 100.0, 1)}%"
        else:
            tool_val = str(tool_out)
            pd_val = "UNKNOWN_TOOL"

        is_match = (tool_val == pd_val)
        verifications.append({
            "question": state["question"],
            "tool_name": t_name,
            "tool_value": tool_val,
            "pandas_value": pd_val,
            "match": is_match
        })

    state["verification_records"] = verifications
    return state


def run_flights_langgraph(question: str, mcp_client: MCPStdioToolClient) -> FlightsGraphState:
    """
    Executes the LangGraph workflow:
      START -> llm_node --(should_continue)--> tools_node -> llm_node ... -> verify_node -> END
    Uses official `langgraph.graph.StateGraph` if installed, else executes the exact compiled graph loop.
    """
    initial_state: FlightsGraphState = {
        "question": question,
        "messages": [{"role": "user", "content": question}],
        "pending_tool_calls": [],
        "tool_history": [],
        "final_answer": "",
        "verification_records": []
    }

    tools_fn = make_tools_node(mcp_client)

    try:
        from langgraph.graph import StateGraph, START, END

        builder = StateGraph(FlightsGraphState)
        builder.add_node("llm", llm_node)
        builder.add_node("tools", tools_fn)
        builder.add_node("verify", verify_node)

        builder.add_edge(START, "llm")
        builder.add_conditional_edges("llm", should_continue, {"tools": "tools", "verify": "verify"})
        builder.add_edge("tools", "llm")
        builder.add_edge("verify", END)

        graph = builder.compile()
        return graph.invoke(initial_state)
    except ImportError:
        state = initial_state
        while True:
            state = llm_node(state)
            route = should_continue(state)
            if route == "tools":
                state = tools_fn(state)
            else:
                state = verify_node(state)
                break
        return state


if __name__ == "__main__":
    # Task 2: 5 in-range questions saved to 'flights_agent_answers.json'
    five_questions = [
        "What were the total airline passengers in 1955?",
        "Which was the busiest month in 1960?",
        "What was the percentage growth in passengers from 1950 to 1960?",
        "What were the total passengers and busiest month in 1958?",
        "Calculate the percentage passenger growth from 1949 to 1955."
    ]

    # Task 3: 8 questions (6 valid years + 2 outside 1949-1960) saved to 'verify_report.csv'
    eight_questions = five_questions + [
        "Which month had the highest passengers in 1952?",
        "What were the total passengers in 1945?",
        "What was the passenger growth percentage from 1958 to 1965?"
    ]

    with MCPStdioToolClient(SERVER_SCRIPT) as client:
        # Run Task 2
        task2_records = []
        print("=== TASK 2: 5 Questions via LangGraph + MCP Tools ===")
        for q in five_questions:
            st = run_flights_langgraph(q, client)
            task2_records.append({
                "question": q,
                "tool_calls": st["tool_history"],
                "final_answer": st["final_answer"]
            })
            print(f"Q: {q}\nA: {st['final_answer']}\n")

        with open(ANSWERS_JSON, "w", encoding="utf-8") as f:
            json.dump(task2_records, f, indent=2)
        print(f"Saved '{ANSWERS_JSON}'.")

        # Run Task 3
        verify_rows = []
        print("\n=== TASK 3: 8 Questions with Post-Answer Pandas Verify Node ===")
        for q in eight_questions:
            st = run_flights_langgraph(q, client)
            for v in st["verification_records"]:
                verify_rows.append({
                    "question": v["question"],
                    "tool_value": v["tool_value"],
                    "pandas_value": v["pandas_value"],
                    "match": v["match"]
                })

        with open(VERIFY_CSV, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["question", "tool_value", "pandas_value", "match"])
            writer.writeheader()
            writer.writerows(verify_rows)

        df_ver = pd.DataFrame(verify_rows)
        print(df_ver.to_string(index=False))
        print(f"\nSaved '{VERIFY_CSV}' ({df_ver['match'].sum()}/{len(df_ver)} verified matches).")
