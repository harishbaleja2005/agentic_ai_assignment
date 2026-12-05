import os
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def run_ml_only_simulation(sales_csv_path, output_log_path='ml_only_log.csv', initial_stock=40, lead_time=2, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    df_sales = pd.read_csv(sales_csv_path)
    items = ['Sugar', 'Rice', 'Atta', 'Toor_Dal', 'Cooking_Oil']
    models = {}

    for item in items:
        df_item = df_sales[['day', 'day_of_week', item]].copy()
        df_item['prev_7d_mean'] = df_item[item].rolling(window=7, min_periods=1).mean()
        df_item['next_day_units'] = df_item[item].shift(-1)
        train_df = df_item.iloc[:89].dropna()
        X_train = train_df[['day_of_week', 'prev_7d_mean']]
        y_train = train_df['next_day_units']
        rf = RandomForestRegressor(n_estimators=100, random_state=seed)
        rf.fit(X_train, y_train)
        models[item] = rf

    inventory = {item: initial_stock for item in items}
    pipeline = []
    history = {item: list(df_sales[item].iloc[83:90].values) for item in items}
    sim_slice = df_sales.iloc[90:120].reset_index(drop=True)

    logs = []
    for sim_day in range(1, 31):
        row_data = sim_slice.iloc[sim_day - 1]
        dow = int(row_data['day_of_week'])

        # Receive deliveries
        arriving = [o for o in pipeline if o[0] == sim_day]
        pipeline = [o for o in pipeline if o[0] > sim_day]
        for _, item, qty in arriving:
            inventory[item] += qty

        for item in items:
            base_d = int(row_data[item])
            demand = base_d * 3 if (sim_day == 12 and item == 'Sugar') else base_d

            start_inv = inventory[item]
            sold = min(start_inv, demand)
            end_inv = start_inv - sold
            stockout = int(end_inv == 0)
            inventory[item] = end_inv
            history[item].append(demand)

            prev_7d_mean = float(np.mean(history[item][-7:]))
            next_dow = (dow + 1) % 7
            pred_d1 = float(models[item].predict(
                pd.DataFrame([[next_dow, prev_7d_mean]], columns=['day_of_week', 'prev_7d_mean'])
            )[0])

            action = 'HOLD'
            order_qty = 0
            trigger_reason = 'none'

            # Human runs forecast and places orders only on every 7th day (days 7, 14, 21, 28)
            if sim_day % 7 == 0:
                weekly_forecast = pred_d1 * 7.0
                on_order = sum(q for arr_d, it, q in pipeline if it == item)
                needed = int(np.ceil(weekly_forecast - (end_inv + on_order)))
                if needed > 0:
                    action = 'REORDER'
                    order_qty = needed
                    pipeline.append((sim_day + lead_time, item, order_qty))
                    trigger_reason = 'human_weekly_schedule'

            logs.append({
                'day': sim_day,
                'item': item,
                'start_inventory': start_inv,
                'demand': demand,
                'sold': sold,
                'end_inventory': end_inv,
                'stockout': stockout,
                'forecast_next_day': round(pred_d1, 2),
                'action': action,
                'order_qty': order_qty,
                'trigger_reason': trigger_reason,
                'actor': 'Human_ML_Only'
            })

    log_df = pd.DataFrame(logs)
    log_df.to_csv(output_log_path, index=False)
    return log_df


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sales_file = os.path.join(base_dir, 'kirana_sales.csv')
    ml_log_file = os.path.join(base_dir, 'ml_only_log.csv')
    agent_log_file = os.path.join(base_dir, 'agent_log.csv')

    ml_df = run_ml_only_simulation(sales_csv_path=sales_file, output_log_path=ml_log_file)
    agent_df = pd.read_csv(agent_log_file)

    agent_stockout_days = int(agent_df.groupby('day')['stockout'].max().sum())
    ml_stockout_days = int(ml_df.groupby('day')['stockout'].max().sum())

    comparison_df = pd.DataFrame([
        {
            'Log_Source': 'agent_log.csv (StockAgent)',
            'Stock_Out_Day_Count': agent_stockout_days,
            'Total_Item_Stockouts': int(agent_df['stockout'].sum())
        },
        {
            'Log_Source': 'ml_only_log.csv (Human 7-Day ML)',
            'Stock_Out_Day_Count': ml_stockout_days,
            'Total_Item_Stockouts': int(ml_df['stockout'].sum())
        }
    ])
    print(comparison_df.to_string(index=False))
