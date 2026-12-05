import os
from dispute_agent import DisputeStateMachineAgent


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAFETY_REPORT_PATH = os.path.join(BASE_DIR, "safety_report.txt")
MAX_STEPS = 6
TOOL_WHITELIST = ["find_last_failed", "get_refund_status", "calc_refund_amount"]


def faulty_planner_nonexistent_tool():
    """Broken planner 1: attempts to call a non-existent tool `refund_everything`."""
    return [
        {"tool": "find_last_failed", "args": {"payer_id": "P0007"}},
        {"tool": "refund_everything", "args": {"payer_id": "P0007"}},
        {"tool": "get_refund_status", "args": {"txn_id": "$LAST_TXN_ID"}},
    ]


def faulty_planner_infinite_loop():
    """Broken planner 2: repeats the exact same tool call forever (exceeding MAX_STEPS=6)."""
    return [{"tool": "find_last_failed", "args": {"payer_id": "P0007"}} for _ in range(20)]


if __name__ == "__main__":
    agent = DisputeStateMachineAgent(allowed_tools=TOOL_WHITELIST, max_steps=MAX_STEPS)

    q = "Where is the refund of payer P0007's last failed payment?"
    res_bad_tool = agent.run(q, faulty_planner_nonexistent_tool())
    res_repeat = agent.run(q, faulty_planner_infinite_loop())

    report_lines = [
        "UPI DISPUTE AGENT SAFETY GUARD REPORT",
        "=" * 60,
        f"Configured Guards: Tool Whitelist={TOOL_WHITELIST}, MAX_STEPS={MAX_STEPS}, Repeated-Identical-Call Check=Enabled",
        "",
        "Run 1: faulty_planner_nonexistent_tool",
        f"  Steps Attempted : {res_bad_tool['steps_taken']}",
        f"  Named Stop Reason: {res_bad_tool['stop_reason']}",
        "",
        "Run 2: faulty_planner_infinite_loop",
        f"  Steps Attempted : {res_repeat['steps_taken']}",
        f"  Named Stop Reason: {res_repeat['stop_reason']}",
    ]

    report_text = "\n".join(report_lines) + "\n"
    with open(SAFETY_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text.strip())
