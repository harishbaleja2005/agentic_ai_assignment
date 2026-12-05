import json
import os
import pandas as pd


def score_run(log_df):
    """
    Computes 0 to 1 scores for autonomy, reactivity, and proactivity:
    - Autonomy: Fraction of steps/days executed autonomously without human intervention.
    - Reactivity: 1.0 if a Sugar REORDER occurs within <= 1 day of the Day-12 spike (Day 12 or 13), else 0.0.
    - Proactivity: Fraction of non-spike reorders placed before a stock-out occurs (end_inventory > 0).
    """
    # Handle 3-step ReAct JSON trace DataFrame
    if 'Thought' in log_df.columns and 'Action' in log_df.columns:
        total_steps = max(len(log_df), 1)
        auto_steps = sum(1 for _, r in log_df.iterrows() if 'human' not in str(r.get('Thought', '')).lower())
        autonomy = round(auto_steps / total_steps, 4)

        reactive_hit = any(
            (r.get('day') in (12, 13)) and ('REORDER' in str(r.get('Action', '')).upper())
            for _, r in log_df.iterrows()
        )
        reactivity = 1.0 if reactive_hit else 0.0

        proactive_hits = sum(
            1 for _, r in log_df.iterrows()
            if 'proactive' in str(r.get('Thought', '')).lower() or 'proactive' in str(r.get('Observation', '')).lower()
        )
        proactivity = round(min(1.0, proactive_hits / 1.0), 4)
        return {'autonomy': autonomy, 'reactivity': reactivity, 'proactivity': proactivity}

    # Handle simulation CSV logs ('agent_log.csv' and 'ml_only_log.csv')
    total_days = max(log_df['day'].nunique(), 1)
    auto_days = log_df[log_df['actor'] != 'Human_ML_Only']['day'].nunique() if 'actor' in log_df.columns else 0
    autonomy = round(auto_days / total_days, 4)

    # Reactivity rule: Day-12 Sugar spike must trigger a Sugar REORDER on Day 12 or Day 13
    reactive_orders = log_df[
        (log_df['item'] == 'Sugar') &
        (log_df['day'].isin([12, 13])) &
        (log_df['action'] == 'REORDER')
    ]
    reactivity = 1.0 if len(reactive_orders) > 0 else 0.0

    # Proactivity rule: Reorders placed ahead of stock-out (end_inventory > 0 & proactive_forecast)
    reorders = log_df[log_df['action'] == 'REORDER']
    non_spike_reorders = reorders[reorders['trigger_reason'] != 'reactive_spike']
    if len(non_spike_reorders) > 0:
        proactive_orders = non_spike_reorders[
            (non_spike_reorders['end_inventory'] > 0) &
            (non_spike_reorders['trigger_reason'] == 'proactive_forecast')
        ]
        proactivity = round(len(proactive_orders) / len(non_spike_reorders), 4)
    else:
        proactivity = 0.0

    return {
        'autonomy': float(autonomy),
        'reactivity': float(reactivity),
        'proactivity': float(proactivity)
    }


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    agent_df = pd.read_csv(os.path.join(base_dir, 'agent_log.csv'))
    ml_df = pd.read_csv(os.path.join(base_dir, 'ml_only_log.csv'))
    with open(os.path.join(base_dir, 'react_trace.json'), 'r') as f:
        trace_df = pd.DataFrame(json.load(f))

    rows = []
    for label, df in [
        ('agent_log.csv', agent_df),
        ('ml_only_log.csv', ml_df),
        ('react_trace.json', trace_df)
    ]:
        s = score_run(df)
        rows.append({
            'run_source': label,
            'autonomy': s['autonomy'],
            'reactivity': s['reactivity'],
            'proactivity': s['proactivity']
        })

    scores_df = pd.DataFrame(rows)
    out_path = os.path.join(base_dir, 'agent_scores.csv')
    scores_df.to_csv(out_path, index=False)
    print(scores_df.to_string(index=False))
