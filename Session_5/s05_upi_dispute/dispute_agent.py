from enum import Enum, auto
import json
import os
import re
from dispute_tools import find_last_failed, get_refund_status, calc_refund_amount


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_TRACE_PATH = os.path.join(BASE_DIR, "state_trace.txt")


class AgentState(Enum):
    PLAN = auto()
    CALL_TOOL = auto()
    OBSERVE = auto()
    ANSWER = auto()
    STOP = auto()


# Explicit finite state machine transition table
TRANSITION_TABLE = {
    (AgentState.PLAN, "has_next_step"): AgentState.CALL_TOOL,
    (AgentState.PLAN, "plan_complete"): AgentState.ANSWER,
    (AgentState.CALL_TOOL, "tool_executed"): AgentState.OBSERVE,
    (AgentState.CALL_TOOL, "guard_tripped"): AgentState.STOP,
    (AgentState.OBSERVE, "more_steps"): AgentState.PLAN,
    (AgentState.OBSERVE, "all_done"): AgentState.ANSWER,
    (AgentState.ANSWER, "answered"): AgentState.STOP,
}


TOOL_REGISTRY = {
    "find_last_failed": find_last_failed,
    "get_refund_status": get_refund_status,
    "calc_refund_amount": calc_refund_amount,
}


def build_scripted_plan(question: str):
    """Creates a 3-hop scripted plan for refund queries."""
    payer_match = re.search(r"\b(P\d{4})\b", question)
    payer_id = payer_match.group(1) if payer_match else "P0007"
    return [
        {"tool": "find_last_failed", "args": {"payer_id": payer_id}},
        {"tool": "get_refund_status", "args": {"txn_id": "$LAST_TXN_ID"}},
        {"tool": "calc_refund_amount", "args": {"txn_id": "$LAST_TXN_ID"}},
    ]


class DisputeStateMachineAgent:
    def __init__(self, allowed_tools=None, max_steps=6):
        self.allowed_tools = set(allowed_tools) if allowed_tools is not None else set(TOOL_REGISTRY.keys())
        self.max_steps = max_steps

    def run(self, question: str, plan: list, trace_file: str = None):
        state = AgentState.PLAN
        step_idx = 0
        steps_executed = 0
        seen_calls = set()
        context = {}
        observations = []
        trace_lines = [f"Question: {question}", f"Initial State: {state.name}", "-" * 60]
        final_answer = ""
        stop_reason = "COMPLETED"

        def transition(event: str):
            nonlocal state
            prev = state
            state = TRANSITION_TABLE[(prev, event)]
            trace_lines.append(f"Transition: {prev.name} --({event})--> {state.name}")

        while state != AgentState.STOP:
            if state == AgentState.PLAN:
                if step_idx < len(plan):
                    current_step = plan[step_idx]
                    trace_lines.append(f"[PLAN] Step {step_idx + 1}/{len(plan)}: scheduled {current_step}")
                    transition("has_next_step")
                else:
                    trace_lines.append("[PLAN] All planned hops completed.")
                    transition("plan_complete")

            elif state == AgentState.CALL_TOOL:
                steps_executed += 1
                if steps_executed > self.max_steps:
                    stop_reason = f"MAX_STEPS_EXCEEDED (limit={self.max_steps})"
                    trace_lines.append(f"[GUARD] Stopped: {stop_reason}")
                    transition("guard_tripped")
                    continue

                raw_call = plan[step_idx]
                tool_name = raw_call["tool"]
                resolved_args = {}
                for k, v in raw_call.get("args", {}).items():
                    if v == "$LAST_TXN_ID":
                        resolved_args[k] = context.get("txn_id", "UNKNOWN")
                    else:
                        resolved_args[k] = v

                # Guard 1: Tool whitelist check
                if tool_name not in self.allowed_tools:
                    stop_reason = f"TOOL_NOT_IN_WHITELIST ('{tool_name}')"
                    trace_lines.append(f"[GUARD] Stopped: {stop_reason}")
                    transition("guard_tripped")
                    continue

                # Guard 2: Repeated identical call check
                call_sig = (tool_name, json.dumps(resolved_args, sort_keys=True))
                if call_sig in seen_calls:
                    stop_reason = f"REPEATED_IDENTICAL_CALL ({tool_name} with {resolved_args})"
                    trace_lines.append(f"[GUARD] Stopped: {stop_reason}")
                    transition("guard_tripped")
                    continue
                seen_calls.add(call_sig)

                trace_lines.append(f"[CALL_TOOL] Calling {tool_name}({resolved_args})")
                last_output = TOOL_REGISTRY[tool_name](**resolved_args)
                observations.append({"tool": tool_name, "args": resolved_args, "output": last_output})
                if "txn_id" in last_output:
                    context["txn_id"] = last_output["txn_id"]
                transition("tool_executed")

            elif state == AgentState.OBSERVE:
                latest = observations[-1]
                trace_lines.append(f"[OBSERVE] Output from {latest['tool']}: {latest['output']}")
                step_idx += 1
                if step_idx < len(plan):
                    transition("more_steps")
                else:
                    transition("all_done")

            elif state == AgentState.ANSWER:
                failed_obs = next((o["output"] for o in observations if o["tool"] == "find_last_failed"), {})
                status_obs = next((o["output"] for o in observations if o["tool"] == "get_refund_status"), {})
                amount_obs = next((o["output"] for o in observations if o["tool"] == "calc_refund_amount"), {})

                payer = failed_obs.get("payer_id", "UNKNOWN")
                txn_id = failed_obs.get("txn_id", "UNKNOWN")
                r_status = status_obs.get("refund_status", "UNKNOWN")
                r_amt = amount_obs.get("eligible_refund_inr", 0.0)
                final_answer = (
                    f"Payer {payer}'s last failed transaction is {txn_id} for INR {r_amt:.2f}; "
                    f"current refund status is {r_status}."
                )
                trace_lines.append(f"[ANSWER] {final_answer}")
                transition("answered")

        trace_lines.append(f"[STOP] Halted ({stop_reason}) after {steps_executed} tool step(s).")
        if trace_file:
            with open(trace_file, "w", encoding="utf-8") as f:
                f.write("\n".join(trace_lines) + "\n")

        return {
            "question": question,
            "final_answer": final_answer,
            "steps_taken": steps_executed,
            "stop_reason": stop_reason,
            "trace": trace_lines
        }


if __name__ == "__main__":
    q = "Where is the refund of payer P0007's last failed payment?"
    plan = build_scripted_plan(q)
    agent = DisputeStateMachineAgent()
    result = agent.run(q, plan, trace_file=STATE_TRACE_PATH)
    print("\n".join(result["trace"]))
