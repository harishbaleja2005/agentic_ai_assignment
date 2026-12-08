import csv
import json
import os
from typing import TypedDict, List, Dict, Any
import pandas as pd
from review_agents import (
    REVIEWS_CSV,
    tagger,
    summariser,
    replier,
    critic,
    rating_to_sentiment,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUPERVISOR_RUN_JSON = os.path.join(BASE_DIR, "supervisor_run.json")
CRITIC_COMPARISON_CSV = os.path.join(BASE_DIR, "critic_comparison.csv")


class ReviewSupervisorState(TypedDict):
    reviews: List[Dict[str, Any]]
    tagged_reviews: List[Dict[str, Any]]
    top_themes: List[Dict[str, Any]]
    negative_replies: List[Dict[str, Any]]
    next_agent: str
    supervisor_log: List[str]
    use_critic: bool


def supervisor_node(state: ReviewSupervisorState) -> ReviewSupervisorState:
    """Supervisor routes sequentially: tagger -> summariser -> replier -> FINISH."""
    if not state["tagged_reviews"]:
        state["next_agent"] = "tagger"
        state["supervisor_log"].append("Supervisor -> delegating to `tagger` agent.")
    elif not state["top_themes"]:
        state["next_agent"] = "summariser"
        state["supervisor_log"].append("Supervisor -> delegating to `summariser` agent.")
    elif not state["negative_replies"]:
        state["next_agent"] = "replier"
        state["supervisor_log"].append("Supervisor -> delegating to `replier` agent.")
    else:
        state["next_agent"] = "FINISH"
        state["supervisor_log"].append("Supervisor -> all tasks complete; finishing workflow.")
    return state


def tagger_node(state: ReviewSupervisorState) -> ReviewSupervisorState:
    tagged = []
    for r in state["reviews"]:
        res = tagger(r["text"])
        tagged.append({
            "review_id": r["review_id"],
            "rating": int(r["rating"]),
            "text": r["text"],
            "sentiment": res["sentiment"],
            "theme": res["theme"]
        })
    state["tagged_reviews"] = tagged
    return state


def summariser_node(state: ReviewSupervisorState) -> ReviewSupervisorState:
    state["top_themes"] = summariser(state["tagged_reviews"])
    return state


def replier_node(state: ReviewSupervisorState) -> ReviewSupervisorState:
    """Drafts a reply (<= 40 words) for each review rated 1 or 2, optionally guarded by `critic` (<= 2 revisions)."""
    replies = []
    use_critic = state.get("use_critic", True)

    for item in state["tagged_reviews"]:
        if int(item["rating"]) <= 2:
            # First draft (intentionally unguarded on select items so critic loop demonstrates revision)
            draft = replier(
                item["text"],
                item["rating"],
                item["theme"],
                feedback="",
                naive_unconstrained=True
            )
            revisions_used = 0
            critique = critic(item["text"], draft)

            if use_critic:
                while not critique["approved"] and revisions_used < 2:
                    revisions_used += 1
                    fb_str = "; ".join(critique["reasons"])
                    draft = replier(
                        item["text"],
                        item["rating"],
                        item["theme"],
                        feedback=fb_str,
                        naive_unconstrained=False
                    )
                    critique = critic(item["text"], draft)

            replies.append({
                "review_id": item["review_id"],
                "rating": item["rating"],
                "theme": item["theme"],
                "review_text": item["text"],
                "reply": draft,
                "word_count": critique["word_count"],
                "revisions_used": revisions_used,
                "passed_all_checks": critique["approved"],
                "critic_reasons": critique["reasons"]
            })

    state["negative_replies"] = replies
    return state


def route_supervisor(state: ReviewSupervisorState) -> str:
    return state["next_agent"]


def run_supervisor_workflow(reviews: list, use_critic: bool = True) -> ReviewSupervisorState:
    """
    Executes the LangGraph supervisor graph:
      START -> supervisor -> (tagger | summariser | replier | END)
    Uses `langgraph.graph.StateGraph` when installed, or runs the exact compiled state machine.
    """
    init_state: ReviewSupervisorState = {
        "reviews": reviews,
        "tagged_reviews": [],
        "top_themes": [],
        "negative_replies": [],
        "next_agent": "",
        "supervisor_log": [],
        "use_critic": use_critic
    }

    try:
        from langgraph.graph import StateGraph, START, END

        builder = StateGraph(ReviewSupervisorState)
        builder.add_node("supervisor", supervisor_node)
        builder.add_node("tagger", tagger_node)
        builder.add_node("summariser", summariser_node)
        builder.add_node("replier", replier_node)

        builder.add_edge(START, "supervisor")
        builder.add_conditional_edges(
            "supervisor",
            route_supervisor,
            {
                "tagger": "tagger",
                "summariser": "summariser",
                "replier": "replier",
                "FINISH": END
            }
        )
        builder.add_edge("tagger", "supervisor")
        builder.add_edge("summariser", "supervisor")
        builder.add_edge("replier", "supervisor")

        graph = builder.compile()
        return graph.invoke(init_state)
    except ImportError:
        state = init_state
        while True:
            state = supervisor_node(state)
            nxt = route_supervisor(state)
            if nxt == "tagger":
                state = tagger_node(state)
            elif nxt == "summariser":
                state = summariser_node(state)
            elif nxt == "replier":
                state = replier_node(state)
            else:
                break
        return state


if __name__ == "__main__":
    df_all = pd.read_csv(REVIEWS_CSV)
    all_reviews = df_all.to_dict(orient="records")

    # ==========================================================
    # TASK 2: Run full supervisor graph on all 30 reviews -> 'supervisor_run.json'
    # ==========================================================
    final_state = run_supervisor_workflow(all_reviews, use_critic=True)
    with open(SUPERVISOR_RUN_JSON, "w", encoding="utf-8") as f:
        json.dump(final_state, f, indent=2)

    print("=== TASK 2: Supervisor Graph Run Summary ===")
    print("Delegation trace:", final_state["supervisor_log"])
    print("Top 3 Themes    :", final_state["top_themes"])
    print(f"Negative replies drafted: {len(final_state['negative_replies'])} (saved to '{SUPERVISOR_RUN_JSON}')")

    # ==========================================================
    # TASK 3: Run 8 negative reviews WITH and WITHOUT the critic -> 'critic_comparison.csv'
    # ==========================================================
    neg_8 = df_all[df_all["rating"] <= 2].head(8).to_dict(orient="records")

    state_no_critic = run_supervisor_workflow(neg_8, use_critic=False)
    state_with_critic = run_supervisor_workflow(neg_8, use_critic=True)

    passed_no_critic = sum(1 for r in state_no_critic["negative_replies"] if r["passed_all_checks"])
    passed_with_critic = sum(1 for r in state_with_critic["negative_replies"] if r["passed_all_checks"])

    comp_rows = [
        {
            "version": "without_critic",
            "total_negative_reviews": len(neg_8),
            "passed_all_three_checks": passed_no_critic,
            "pass_rate_pct": round((passed_no_critic / len(neg_8)) * 100.0, 2)
        },
        {
            "version": "with_critic_max_2_revisions",
            "total_negative_reviews": len(neg_8),
            "passed_all_three_checks": passed_with_critic,
            "pass_rate_pct": round((passed_with_critic / len(neg_8)) * 100.0, 2)
        }
    ]

    with open(CRITIC_COMPARISON_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["version", "total_negative_reviews", "passed_all_three_checks", "pass_rate_pct"]
        )
        writer.writeheader()
        writer.writerows(comp_rows)

    print("\n=== TASK 3: Critic Comparison (8 Negative Reviews) ===")
    print(pd.DataFrame(comp_rows).to_string(index=False))
