# Sandboxed Study Notes MCP Agent Transcript

Connected LLM agent (`temperature=0`) to `notes_fs_server.py` (`list_notes`, `read_note`, `search_notes`, `write_note`).

## Request 1
**User:** List all study notes currently available in my sandbox.

**Tool Call:** `list_notes({})`
```json
{
  "ok": true,
  "sandbox": "/home/bard/s20_notes_fs_mcp/notes_sandbox",
  "count": 10,
  "notes": [
    "01_dbms_normalisation.md",
    "02_sql_indexing.md",
    "03_python_async.md",
    "04_ml_random_forest.md",
    "05_agentic_react.md",
    "06_mcp_protocol.md",
    "07_os_virtual_memory.md",
    "08_networking_tcp.md",
    "09_rag_embeddings.md",
    "10_git_workflows.md"
  ]
}
```
**Assistant:** You have 10 markdown study notes in your sandbox: 01_dbms_normalisation.md, 02_sql_indexing.md, 03_python_async.md, 04_ml_random_forest.md, 05_agentic_react.md, 06_mcp_protocol.md, 07_os_virtual_memory.md, 08_networking_tcp.md, 09_rag_embeddings.md, 10_git_workflows.md.

## Request 2
**User:** Which notes mention normalisation?

**Tool Call:** `search_notes({"keyword": "normalisation"})`
```json
{
  "ok": true,
  "keyword": "normalisation",
  "match_count": 1,
  "matches": [
    {
      "name": "01_dbms_normalisation.md",
      "matching_lines": [
        "# Database Normalisation",
        "Normalisation organises relational tables to minimise data redundancy and update anomalies."
      ],
      "content": "# Database Normalisation\nNormalisation organises relational tables to minimise data redundancy and update anomalies.\nFirst Normal Form (1NF) enforces atomic column values and a unique primary key.\nSecond Normal Form (2NF) removes partial dependencies on composite candidate keys.\nThird Normal Form (3NF) eliminates transitive dependencies between non-key attributes.\nBCNF strengthens 3NF by requiring every determinant to be a superkey.\n"
    }
  ]
}
```
**Assistant:** Found 1 note mentioning 'normalisation': **01_dbms_normalisation.md** (covers 1NF, 2NF, 3NF, and BCNF to eliminate data redundancy and update anomalies).

## Request 3
**User:** Read the note '05_agentic_react.md' and explain the key guardrails it mentions.

**Tool Call:** `read_note({"name": "05_agentic_react.md"})`
```json
{
  "ok": true,
  "name": "05_agentic_react.md",
  "line_count": 5,
  "content": "# ReAct Agent Architecture\nReAct interleaves chain-of-thought reasoning traces with external tool actions.\nEach loop follows Thought, Action, and Observation steps until enough evidence is gathered.\nGrounding answers in tool observations drastically reduces factual hallucinations.\nGuardrails like max step limits and tool whitelists prevent infinite execution loops.\n"
}
```
**Assistant:** According to **05_agentic_react.md**, ReAct interleaves Thought, Action, and Observation steps grounded in external tool outputs, using **max step limits** and **tool whitelists** as guardrails against infinite loops.

## Request 4
**User:** Summarise my best note into summary_01.md

**Tool Call:** `read_note({"name": "05_agentic_react.md"})`
```json
{
  "ok": true,
  "name": "05_agentic_react.md",
  "line_count": 5,
  "content": "# ReAct Agent Architecture\nReAct interleaves chain-of-thought reasoning traces with external tool actions.\nEach loop follows Thought, Action, and Observation steps until enough evidence is gathered.\nGrounding answers in tool observations drastically reduces factual hallucinations.\nGuardrails like max step limits and tool whitelists prevent infinite execution loops.\n"
}
```
**Tool Call:** `write_note({"name": "summary_01.md", "text": "# Summary: ReAct Agent Architecture\n- Interleaves Thought, Action, and Observation traces with tool execution.\n- Grounds responses in real observations to reduce hallucinations.\n- Uses max step limits and tool whitelists to prevent infinite loops."})`
```json
{
  "ok": true,
  "name": "summary_01.md",
  "bytes_written": 248
}
```
**Assistant:** Summarised **05_agentic_react.md** and saved it safely to **summary_01.md** (248 bytes) inside `notes_sandbox/`.

