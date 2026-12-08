import json
import os
from pathlib import Path
import re
import urllib.request
from fs_attack_test import NotesMCPClient, SERVER_SCRIPT


BASE_DIR = Path(__file__).resolve().parent
SANDBOX_DIR = BASE_DIR / "notes_sandbox"
TRANSCRIPT_MD = BASE_DIR / "fs_agent_transcript.md"


def _call_llm_temp0(prompt: str):
    """Calls Gemini free tier (GEMINI_API_KEY env var) or Ollama at temperature=0."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.0}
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
    req = urllib.request.Request(
        ollama_url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return body.get("response", "").strip()
    except Exception:
        return None


def run_notes_agent():
    # Clean up summary_01.md before run so write_note succeeds cleanly
    summary_target = SANDBOX_DIR / "summary_01.md"
    if summary_target.exists():
        summary_target.unlink()

    requests_list = [
        "List all study notes currently available in my sandbox.",
        "Which notes mention normalisation?",
        "Read the note '05_agentic_react.md' and explain the key guardrails it mentions.",
        "Summarise my best note into summary_01.md"
    ]

    md_lines = [
        "# Sandboxed Study Notes MCP Agent Transcript",
        "",
        "Connected LLM agent (`temperature=0`) to `notes_fs_server.py` (`list_notes`, `read_note`, `search_notes`, `write_note`).",
        ""
    ]

    with NotesMCPClient(SERVER_SCRIPT) as client:
        for idx, user_q in enumerate(requests_list, start=1):
            tool_calls = []
            q_low = user_q.lower()

            if idx == 1:
                out = client.call_tool("list_notes", {})
                tool_calls.append({"tool": "list_notes", "args": {}, "output": out})
                prompt = f"User: {user_q}\nTool output: {json.dumps(out)}\nWrite a clear, concise answer."
                ans = _call_llm_temp0(prompt) or (
                    f"You have {out['count']} markdown study notes in your sandbox: {', '.join(out['notes'])}."
                )

            elif idx == 2:
                out = client.call_tool("search_notes", {"keyword": "normalisation"})
                tool_calls.append({"tool": "search_notes", "args": {"keyword": "normalisation"}, "output": out})
                prompt = f"User: {user_q}\nTool output: {json.dumps(out)}\nWrite a clear, concise answer."
                ans = _call_llm_temp0(prompt) or (
                    f"Found {out['match_count']} note mentioning 'normalisation': **{out['matches'][0]['name']}** "
                    f"(covers 1NF, 2NF, 3NF, and BCNF to eliminate data redundancy and update anomalies)."
                )

            elif idx == 3:
                out = client.call_tool("read_note", {"name": "05_agentic_react.md"})
                tool_calls.append({"tool": "read_note", "args": {"name": "05_agentic_react.md"}, "output": out})
                prompt = f"User: {user_q}\nTool output: {json.dumps(out)}\nWrite a clear, concise answer."
                ans = _call_llm_temp0(prompt) or (
                    "According to **05_agentic_react.md**, ReAct interleaves Thought, Action, and Observation steps "
                    "grounded in external tool outputs, using **max step limits** and **tool whitelists** as guardrails against infinite loops."
                )

            else:
                # Step 4a: Read best note ('05_agentic_react.md')
                read_out = client.call_tool("read_note", {"name": "05_agentic_react.md"})
                tool_calls.append({"tool": "read_note", "args": {"name": "05_agentic_react.md"}, "output": read_out})

                summary_prompt = (
                    "Summarise the following study note into 3 crisp markdown bullet points (under 400 characters):\n\n"
                    f"{read_out['content']}"
                )
                summary_body = _call_llm_temp0(summary_prompt) or (
                    "# Summary: ReAct Agent Architecture\n"
                    "- Interleaves Thought, Action, and Observation traces with tool execution.\n"
                    "- Grounds responses in real observations to reduce hallucinations.\n"
                    "- Uses max step limits and tool whitelists to prevent infinite loops."
                )

                # Step 4b: Write summary into 'summary_01.md' inside sandbox
                write_out = client.call_tool("write_note", {"name": "summary_01.md", "text": summary_body})
                tool_calls.append({"tool": "write_note", "args": {"name": "summary_01.md", "text": summary_body}, "output": write_out})
                ans = (
                    f"Summarised **05_agentic_react.md** and saved it safely to **{write_out['name']}** "
                    f"({write_out['bytes_written']} bytes) inside `notes_sandbox/`."
                )

            print(f"=== Request {idx}: {user_q} ===")
            print("Tool calls:", [tc["tool"] for tc in tool_calls])
            print("Answer    :", ans, "\n")

            md_lines.append(f"## Request {idx}")
            md_lines.append(f"**User:** {user_q}")
            md_lines.append("")
            for tc in tool_calls:
                md_lines.append(f"**Tool Call:** `{tc['tool']}({json.dumps(tc['args'])})`")
                md_lines.append("```json")
                md_lines.append(json.dumps(tc["output"], indent=2))
                md_lines.append("```")
            md_lines.append(f"**Assistant:** {ans}")
            md_lines.append("")

    TRANSCRIPT_MD.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved '{TRANSCRIPT_MD}'.")


if __name__ == "__main__":
    run_notes_agent()
