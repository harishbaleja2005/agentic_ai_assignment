# ReAct Agent Architecture
ReAct interleaves chain-of-thought reasoning traces with external tool actions.
Each loop follows Thought, Action, and Observation steps until enough evidence is gathered.
Grounding answers in tool observations drastically reduces factual hallucinations.
Guardrails like max step limits and tool whitelists prevent infinite execution loops.
