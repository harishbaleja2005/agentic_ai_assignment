import csv
import os
import re
import pandas as pd


def perceive(message):
    """Extract flat_no, category, and urgency from a complaint message using keyword rules."""
    flat_match = re.search(r'\b([A-D]-\d{3})\b', message)
    flat_no = flat_match.group(1) if flat_match else "UNKNOWN"

    text = message.lower()

    if any(k in text for k in ['water', 'leak', 'leaking', 'tap', 'pipe', 'seepage', 'flush', 'flooding']):
        category = 'water_leak'
    elif any(k in text for k in ['lift', 'elevator']):
        category = 'lift_stuck'
    elif any(k in text for k in ['power', 'electricity', 'mcb', 'circuit', 'voltage', 'spark', 'meter']):
        category = 'power_cut'
    elif any(k in text for k in ['parking', 'parked', 'car', 'bike', 'slot', 'driveway']):
        category = 'parking_dispute'
    elif any(k in text for k in ['noise', 'loud', 'music', 'drilling', 'shouting', 'volume']):
        category = 'noise'
    elif any(k in text for k in ['garbage', 'waste', 'dustbin', 'trash', 'housekeeping']):
        category = 'garbage'
    else:
        category = 'general'

    if any(k in text for k in ['urgent', 'emergency', 'stuck', 'flooding', 'spark', 'burning', 'heavily']):
        urgency = 'high'
    elif any(k in text for k in ['midnight', 'blocking', 'complete power cut', 'overflowing']):
        urgency = 'medium'
    else:
        urgency = 'normal'

    return {
        'flat_no': flat_no,
        'category': category,
        'urgency': urgency,
        'message': message
    }


def think(state):
    """Decide action name and reason from perceived state."""
    category = state['category']
    urgency = state['urgency']
    flat_no = state['flat_no']

    if category == 'water_leak':
        return 'call_plumber', f"Plumbing issue ({category}, urgency={urgency}) reported for {flat_no}."
    elif category in ('lift_stuck', 'power_cut'):
        return 'call_electrician', f"Electrical/lift issue ({category}, urgency={urgency}) reported for {flat_no}."
    elif category in ('parking_dispute', 'noise'):
        return 'notify_secretary', f"Resident bylaw/dispute issue ({category}, urgency={urgency}) at {flat_no}."
    else:
        return 'create_ticket', f"Facility maintenance/housekeeping task ({category}, urgency={urgency}) for {flat_no}."


def act(action, state, tickets_path=None):
    """Append a row to 'tickets.csv'."""
    if tickets_path is None:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        tickets_path = os.path.join(base_dir, 'tickets.csv')

    file_exists = os.path.exists(tickets_path) and os.path.getsize(tickets_path) > 0
    row = {
        'msg_id': state.get('msg_id', ''),
        'flat_no': state['flat_no'],
        'category': state['category'],
        'urgency': state['urgency'],
        'action': action,
        'reason': state.get('reason', ''),
        'status': 'OPEN'
    }
    with open(tickets_path, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


def run_rule_agent(complaints_csv, tickets_csv):
    if os.path.exists(tickets_csv):
        os.remove(tickets_csv)

    df = pd.read_csv(complaints_csv)
    matches = 0
    for _, record in df.iterrows():
        state = perceive(record['message'])
        state['msg_id'] = record['msg_id']
        if state['flat_no'] == 'UNKNOWN':
            state['flat_no'] = record['flat_no']
        action, reason = think(state)
        state['reason'] = reason
        act(action, state, tickets_path=tickets_csv)
        if action == record['expected_action']:
            matches += 1

    print(f"Rule-based think() matched expected_action: {matches}/{len(df)}")
    return matches, len(df)


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    complaints_file = os.path.join(base_dir, 'society_complaints.csv')
    tickets_file = os.path.join(base_dir, 'tickets.csv')
    run_rule_agent(complaints_file, tickets_file)
