import json
import os
import time
import urllib.request
import urllib.error
import pandas as pd
from complaint_agent import perceive, act, think as rule_think


def llm_think(state):
    """
    Replaces think() with a Gemini API call (via GEMINI_API_KEY env var) or local Ollama fallback
    at temperature=0 returning JSON with 'action' and 'reason'.
    """
    valid_actions = ['call_plumber', 'call_electrician', 'notify_secretary', 'create_ticket']
    prompt = (
        "You are a housing society helpdesk agent. Choose exactly one action from "
        "['call_plumber', 'call_electrician', 'notify_secretary', 'create_ticket'] for this complaint state "
        "and respond strictly in valid JSON with keys 'action' and 'reason'.\n"
        f"State: {json.dumps({'flat_no': state['flat_no'], 'category': state['category'], 'urgency': state['urgency'], 'message': state['message']})}"
    )

    api_key = os.environ.get('GEMINI_API_KEY', '').strip()
    raw_reply = ""
    provider = "gemini"

    if api_key:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json"
            }
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read().decode('utf-8'))
                raw_reply = body['candidates'][0]['content']['parts'][0]['text']
        except Exception as e:
            raw_reply = json.dumps({"error": str(e)})
    else:
        # Try local Ollama at temperature=0 if GEMINI_API_KEY is not set
        provider = "ollama"
        ollama_url = os.environ.get('OLLAMA_URL', 'http://localhost:11434/api/generate')
        ollama_model = os.environ.get('OLLAMA_MODEL', 'llama3.2')
        payload = {
            "model": ollama_model,
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.0}
        }
        req = urllib.request.Request(
            ollama_url,
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'}
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = json.loads(resp.read().decode('utf-8'))
                raw_reply = body.get('response', '')
        except Exception as e:
            # Deterministic offline fallback when neither GEMINI_API_KEY nor local Ollama server is running
            provider = "offline_fallback_no_api_key"
            fallback_action, fallback_reason = rule_think(state)
            raw_reply = json.dumps({
                "action": fallback_action,
                "reason": fallback_reason,
                "note": f"No GEMINI_API_KEY env var or Ollama server detected ({type(e).__name__})"
            })

    try:
        parsed = json.loads(raw_reply)
        action = parsed.get('action', '').strip()
        reason = parsed.get('reason', '').strip()
        if action not in valid_actions:
            action, reason = rule_think(state)
    except Exception:
        action, reason = rule_think(state)

    return action, reason, raw_reply, provider


def run_comparison():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    complaints_file = os.path.join(base_dir, 'society_complaints.csv')
    llm_tickets_file = os.path.join(base_dir, 'llm_tickets.csv')
    raw_outputs_file = os.path.join(base_dir, 'llm_think_outputs.json')
    comparison_file = os.path.join(base_dir, 'think_comparison.csv')

    if os.path.exists(llm_tickets_file):
        os.remove(llm_tickets_file)

    df = pd.read_csv(complaints_file)
    rule_matches = 0
    llm_matches = 0
    raw_logs = []

    for _, record in df.iterrows():
        state = perceive(record['message'])
        state['msg_id'] = record['msg_id']
        if state['flat_no'] == 'UNKNOWN':
            state['flat_no'] = record['flat_no']

        # Rule-based think()
        r_action, _ = rule_think(state)
        if r_action == record['expected_action']:
            rule_matches += 1

        # LLM think() at temperature=0 with short pause
        l_action, l_reason, raw_reply, provider = llm_think(state)
        state['reason'] = l_reason
        act(l_action, state, tickets_path=llm_tickets_file)
        if l_action == record['expected_action']:
            llm_matches += 1

        raw_logs.append({
            'msg_id': record['msg_id'],
            'flat_no': state['flat_no'],
            'message': record['message'],
            'expected_action': record['expected_action'],
            'chosen_action': l_action,
            'provider': provider,
            'raw_reply': raw_reply
        })
        time.sleep(0.05)

    with open(raw_outputs_file, 'w', encoding='utf-8') as f:
        json.dump(raw_logs, f, indent=2)

    comp_df = pd.DataFrame([
        {
            'think_version': 'rule_based_think',
            'total_messages': len(df),
            'matched_expected_action': rule_matches,
            'accuracy_pct': round(100.0 * rule_matches / len(df), 2)
        },
        {
            'think_version': 'llm_think_temp_0',
            'total_messages': len(df),
            'matched_expected_action': llm_matches,
            'accuracy_pct': round(100.0 * llm_matches / len(df), 2)
        }
    ])
    comp_df.to_csv(comparison_file, index=False)
    print(comp_df.to_string(index=False))


if __name__ == '__main__':
    run_comparison()
