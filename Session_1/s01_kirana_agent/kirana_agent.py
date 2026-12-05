import os
import random
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor


class StockAgent:
    def __init__(self, sales_csv_path, initial_stock=40, lead_time=2, seed=42):
        self.sales_csv_path = sales_csv_path
        self.initial_stock = initial_stock
        self.lead_time = lead_time
        self.seed = seed
        self.items = ['Sugar', 'Rice', 'Atta', 'Toor_Dal', 'Cooking_Oil']
        self.models = {}
        self.df_sales = pd.read_csv(self.sales_csv_path)
        self._train_forecasters()

    def _train_forecasters(self):
        for item in self.items:
            df_item = self.df_sales[['day', 'day_of_week', item]].copy()
            df_item['prev_7d_mean'] = df_item[item].rolling(window=7, min_periods=1).mean()
            df_item['next_day_units'] = df_item[item].shift(-1)
            train_df = df_item.iloc[:89].dropna()
            X_train = train_df[['day_of_week', 'prev_7d_mean']]
            y_train = train_df['next_day_units']
            rf = RandomForestRegressor(n_estimators=100, random_state=self.seed)
            rf.fit(X_train, y_train)
            self.models[item] = rf

    def run_simulation(self, sim_days=30, output_log_path='agent_log.csv'):
        random.seed(self.seed)
        np.random.seed(self.seed)

        inventory = {item: self.initial_stock for item in self.items}
        pipeline = []  # tuples of (arrival_day, item, qty)
        history = {item: list(self.df_sales[item].iloc[83:90].values) for item in self.items}
        sim_slice = self.df_sales.iloc[90:90 + sim_days].reset_index(drop=True)

        logs = []
        for sim_day in range(1, sim_days + 1):
            row_data = sim_slice.iloc[sim_day - 1]
            dow = int(row_data['day_of_week'])

            # 1. Receive deliveries scheduled for today
            arriving = [o for o in pipeline if o[0] == sim_day]
            pipeline = [o for o in pipeline if o[0] > sim_day]
            for _, item, qty in arriving:
                inventory[item] += qty

            # 2. Realize daily demand (Day 12: Sugar demand triples)
            for item in self.items:
                base_d = int(row_data[item])
                demand = base_d * 3 if (sim_day == 12 and item == 'Sugar') else base_d

                start_inv = inventory[item]
                sold = min(start_inv, demand)
                end_inv = start_inv - sold
                stockout = int(end_inv == 0)
                inventory[item] = end_inv
                history[item].append(demand)

                # Forecast next 2 days (covering 2-day lead time)
                prev_7d_mean = float(np.mean(history[item][-7:]))
                next_dow = (dow + 1) % 7
                next2_dow = (dow + 2) % 7
                pred_d1 = float(self.models[item].predict(
                    pd.DataFrame([[next_dow, prev_7d_mean]], columns=['day_of_week', 'prev_7d_mean'])
                )[0])
                pred_d2 = float(self.models[item].predict(
                    pd.DataFrame([[next2_dow, prev_7d_mean]], columns=['day_of_week', 'prev_7d_mean'])
                )[0])

                on_order = sum(q for arr_d, it, q in pipeline if it == item)

                # Reactivity rule: detect demand spike >= 2x recent baseline (e.g., Day 12 Sugar 3x spike)
                recent_mean = float(np.mean(history[item][-8:-1]))
                spike_detected = demand >= 2.0 * max(recent_mean, 1.0)

                # Proactivity rule: reorder 1 day before forecast predicts stock-out across 2-day lead time
                projected_d1 = end_inv - pred_d1
                projected_d2 = end_inv + on_order - (pred_d1 + pred_d2)
                proactive_trigger = (projected_d1 <= pred_d2) or (projected_d2 <= 0)

                action = 'HOLD'
                order_qty = 0
                trigger_reason = 'none'

                if (spike_detected or proactive_trigger) and on_order == 0:
                    action = 'REORDER'
                    target_stock = int(np.ceil(max(pred_d1 + pred_d2, demand) * 2.2))
                    order_qty = max(30, target_stock - end_inv)
                    pipeline.append((sim_day + self.lead_time, item, order_qty))
                    trigger_reason = 'reactive_spike' if spike_detected else 'proactive_forecast'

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
                    'actor': 'StockAgent'
                })

        log_df = pd.DataFrame(logs)
        log_df.to_csv(output_log_path, index=False)
        return log_df


if __name__ == '__main__':
    base_dir = os.path.dirname(os.path.abspath(__file__))
    sales_file = os.path.join(base_dir, 'kirana_sales.csv')
    log_file = os.path.join(base_dir, 'agent_log.csv')
    agent = StockAgent(sales_csv_path=sales_file, initial_stock=40, lead_time=2, seed=42)
    df_log = agent.run_simulation(sim_days=30, output_log_path=log_file)
    print(f"Saved '{log_file}' with {len(df_log)} rows.")
