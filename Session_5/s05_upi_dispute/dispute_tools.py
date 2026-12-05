import os
import numpy as np
import pandas as pd


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TXNS_CSV = os.path.join(BASE_DIR, "upi_txns.csv")


def init_upi_data():
    """Generate 'upi_txns.csv' with 300 fictional UPI-style transactions using np.random.seed(42)."""
    np.random.seed(42)
    os.makedirs(BASE_DIR, exist_ok=True)

    payers = [f"P{i:04d}" for i in range(1, 31)]
    payees = [f"M{i:04d}" for i in range(1, 21)]
    statuses = ["SUCCESS", "FAILED", "PENDING"]
    refund_choices_failed = ["PROCESSED", "IN_PROGRESS", "NOT_INITIATED"]

    rows = []
    for idx in range(1, 301):
        txn_id = f"TXN{idx:05d}"
        payer_id = str(np.random.choice(payers))
        payee_id = str(np.random.choice(payees))
        amount_inr = round(float(np.random.uniform(10.0, 5000.0)), 2)
        status = str(np.random.choice(statuses, p=[0.65, 0.25, 0.10]))

        if status == "FAILED":
            refund_status = str(np.random.choice(refund_choices_failed, p=[0.5, 0.35, 0.15]))
        elif status == "PENDING":
            refund_status = "AWAITING_SETTLEMENT"
        else:
            refund_status = "NOT_APPLICABLE"

        rows.append({
            "txn_id": txn_id,
            "payer_id": payer_id,
            "payee_id": payee_id,
            "amount_inr": amount_inr,
            "status": status,
            "refund_status": refund_status
        })

    # Ensure P0007 and test payers definitely have failed transactions for deterministic multi-hop queries
    guaranteed_payers = ["P0001", "P0002", "P0003", "P0005", "P0007"]
    for offset, pid in enumerate(guaranteed_payers):
        target_idx = 250 + offset * 8
        rows[target_idx]["payer_id"] = pid
        rows[target_idx]["status"] = "FAILED"
        rows[target_idx]["refund_status"] = "IN_PROGRESS" if pid == "P0007" else "PROCESSED"

    df = pd.DataFrame(rows)
    df.to_csv(TXNS_CSV, index=False)
    return df


if not os.path.exists(TXNS_CSV):
    init_upi_data()


def find_last_failed(payer_id: str) -> dict:
    """Finds the most recent FAILED transaction for a given payer_id."""
    if not os.path.exists(TXNS_CSV):
        init_upi_data()
    df = pd.read_csv(TXNS_CSV)
    failed = df[(df["payer_id"] == payer_id) & (df["status"] == "FAILED")]
    if failed.empty:
        return {"payer_id": payer_id, "found": False, "error": "No failed transactions found"}
    last_row = failed.iloc[-1].to_dict()
    return {
        "payer_id": payer_id,
        "txn_id": last_row["txn_id"],
        "payee_id": last_row["payee_id"],
        "amount_inr": float(last_row["amount_inr"]),
        "status": last_row["status"],
        "found": True
    }


def get_refund_status(txn_id: str) -> dict:
    """Returns the refund_status and transaction status for a given txn_id."""
    if not os.path.exists(TXNS_CSV):
        init_upi_data()
    df = pd.read_csv(TXNS_CSV)
    match = df[df["txn_id"] == txn_id]
    if match.empty:
        return {"txn_id": txn_id, "found": False, "error": "Transaction not found"}
    row = match.iloc[0].to_dict()
    return {
        "txn_id": txn_id,
        "payer_id": row["payer_id"],
        "status": row["status"],
        "refund_status": row["refund_status"],
        "found": True
    }


def calc_refund_amount(txn_id: str) -> dict:
    """Calculates the eligible refund amount in INR for a given txn_id."""
    if not os.path.exists(TXNS_CSV):
        init_upi_data()
    df = pd.read_csv(TXNS_CSV)
    match = df[df["txn_id"] == txn_id]
    if match.empty:
        return {"txn_id": txn_id, "found": False, "error": "Transaction not found"}
    row = match.iloc[0].to_dict()
    amount = float(row["amount_inr"])
    eligible_refund = round(amount, 2) if row["status"] == "FAILED" else 0.0
    return {
        "txn_id": txn_id,
        "status": row["status"],
        "original_amount_inr": amount,
        "eligible_refund_inr": eligible_refund,
        "found": True
    }


if __name__ == "__main__":
    df_txns = init_upi_data()
    test_payers = ["P0001", "P0002", "P0003", "P0005", "P0007"]
    for pid in test_payers:
        res_failed = find_last_failed(pid)
        assert res_failed["found"] is True, f"Expected failed txn for {pid}"
        tid = res_failed["txn_id"]

        res_status = get_refund_status(tid)
        assert res_status["found"] is True and res_status["txn_id"] == tid

        res_amount = calc_refund_amount(tid)
        assert res_amount["found"] is True and res_amount["eligible_refund_inr"] > 0

        print(f"Verified {pid} -> {tid}: status={res_status['refund_status']}, refund_inr={res_amount['eligible_refund_inr']}")
    print("All 5 assert tests passed successfully.")
