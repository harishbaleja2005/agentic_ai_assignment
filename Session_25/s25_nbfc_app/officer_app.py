import json
import os
import streamlit as st
from officer_assistant import OfficerAssistant, MEMORY_JSON


st.set_page_config(page_title="Sabarmati NBFC Field Officer Assistant", page_icon="🏦", layout="wide")


def get_assistant() -> OfficerAssistant:
    if "assistant" not in st.session_state:
        st.session_state.assistant = OfficerAssistant(memory_path=MEMORY_JSON)
    return st.session_state.assistant


assistant = get_assistant()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar displaying persistent memory & export download button
with st.sidebar:
    st.header("🧠 Assistant Memory")
    mem = assistant.memory
    st.subheader("Looked-Up Application IDs")
    st.write(mem.get("looked_up_app_ids") or ["None yet"])

    st.subheader("Preferred Field City")
    st.info(mem.get("preferred_city") or "Not set yet")

    st.subheader("Last 5 Questions")
    for idx, q in enumerate(mem.get("last_5_questions", []), start=1):
        st.caption(f"{idx}. {q}")

    st.divider()
    export_payload = json.dumps(
        {
            "app": "Sabarmati FinServe NBFC Field Officer Assistant",
            "memory": assistant.memory,
            "chat_history": st.session_state.messages
        },
        indent=2
    )
    st.download_button(
        label="⬇️ Download Chat (app_session.json)",
        data=export_payload,
        file_name="app_session.json",
        mime="application/json"
    )

st.title("🏦 Sabarmati FinServe NBFC — Field Officer Assistant")
st.caption("Intent-routed tool assistant with persistent memory (`loan_lookup`, `emi`, `weather`, `news`, `multi`, `chitchat`)")

# Render existing chat messages from st.session_state
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant":
            with st.expander(f"🔧 Tool Calls & Intent (`{msg.get('intent', 'unknown')}`)"):
                st.json(msg.get("tool_calls", []))

# Handle new chat input via st.chat_input
user_prompt = st.chat_input("Ask about a loan ID (e.g., A0042), EMI, city rain, or RBI news...")
if user_prompt:
    st.session_state.messages.append({"role": "user", "content": user_prompt})
    with st.chat_message("user"):
        st.markdown(user_prompt)

    result = assistant.handle_message(user_prompt)
    assistant_msg = {
        "role": "assistant",
        "content": result["answer"],
        "intent": result["intent"],
        "tool_calls": result["tool_calls"]
    }
    st.session_state.messages.append(assistant_msg)

    with st.chat_message("assistant"):
        st.markdown(result["answer"])
        with st.expander(f"🔧 Tool Calls & Intent (`{result['intent']}`)"):
            st.json(result["tool_calls"])
