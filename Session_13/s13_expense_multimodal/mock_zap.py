import csv
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SHEET_CSV = os.path.join(BASE_DIR, "sheet_rows.csv")
FIELDNAMES = ["shop", "total_inr", "category", "source"]


def append_sheet_row(payload: dict) -> dict:
    file_exists = os.path.exists(SHEET_CSV) and os.path.getsize(SHEET_CSV) > 0
    row = {
        "shop": str(payload.get("shop", "Unknown")),
        "total_inr": float(payload.get("total_inr", 0.0)),
        "category": str(payload.get("category", "Misc")),
        "source": str(payload.get("source", "unknown"))
    }
    with open(SHEET_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)
    return row


try:
    from flask import Flask, request, jsonify

    app = Flask(__name__)

    @app.route("/hooks/catch/expense", methods=["POST"])
    def catch_expense():
        data = request.get_json(force=True, silent=True) or {}
        saved = append_sheet_row(data)
        return jsonify({"status": "success", "row": saved}), 201

    def run_server(host="127.0.0.1", port=5055):
        app.run(host=host, port=port, debug=False, use_reloader=False)

except ImportError:
    # Standard-library HTTP server fallback exposing the exact same Flask route
    class CatchExpenseHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/hooks/catch/expense":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            data = json.loads(raw)
            saved = append_sheet_row(data)
            resp_bytes = json.dumps({"status": "success", "row": saved}).encode("utf-8")
            self.send_response(201)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

        def log_message(self, format, *args):
            pass

    def run_server(host="127.0.0.1", port=5055):
        server = HTTPServer((host, port), CatchExpenseHandler)
        server.serve_forever()


if __name__ == "__main__":
    run_server()
