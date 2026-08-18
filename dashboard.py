"""
Trading Bot Dashboard — Flask backend
Run with: python dashboard.py
Opens at: http://localhost:5000
"""

import os
import sys

from flask import Flask, jsonify, render_template
from dotenv import load_dotenv
from alpaca.trading.client import TradingClient

load_dotenv()

app = Flask(__name__)

_KEY, _SECRET = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
if not _KEY or not _SECRET:
    sys.exit(
        "ALPACA_API_KEY / ALPACA_SECRET_KEY not set.\n"
        "Copy .env.example to .env and fill in your paper-trading keys."
    )

trading = TradingClient(_KEY, _SECRET, paper=True)

# ── API Routes ────────────────────────────────────────────────────────────

@app.route("/api/portfolio")
def portfolio():
    try:
        account   = trading.get_account()
        positions = trading.get_all_positions()
        clock     = trading.get_clock()

        pos_list = []
        total_pl = 0.0
        for p in positions:
            entry   = float(p.avg_entry_price)
            current = float(p.current_price)
            qty     = float(p.qty)
            mv      = float(p.market_value)
            pl      = float(p.unrealized_pl)
            pl_pct  = ((current - entry) / entry * 100) if entry else 0.0
            total_pl += pl
            pos_list.append({
                "symbol":       p.symbol,
                "qty":          int(qty),
                "entry":        entry,
                "current":      current,
                "market_value": mv,
                "pl":           pl,
                "pl_pct":       pl_pct,
            })

        pos_list.sort(key=lambda x: x["pl_pct"], reverse=True)

        equity      = float(account.equity)
        start_eq    = float(account.last_equity)
        day_pl      = equity - start_eq
        day_pl_pct  = (day_pl / start_eq * 100) if start_eq else 0

        return jsonify({
            "equity":        equity,
            "cash":          float(account.cash),
            "buying_power":  float(account.buying_power),
            "day_pl":        day_pl,
            "day_pl_pct":    day_pl_pct,
            "total_pl":      total_pl,
            "positions":     pos_list,
            "market_open":   clock.is_open,
            "next_open":     str(clock.next_open),
            "next_close":    str(clock.next_close),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/logs")
def logs():
    log_path = os.path.join(os.path.dirname(__file__), "bot.log")
    lines = []
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as f:
            all_lines = f.readlines()
            lines = [l.rstrip() for l in all_lines[-60:]]
    except FileNotFoundError:
        lines = ["No log file found — start the bot first."]
    return jsonify({"lines": lines})


@app.route("/api/health")
def health():
    """Cheap liveness probe that also proves the Alpaca credentials work."""
    try:
        account = trading.get_account()
        return jsonify({"ok": True, "account_status": str(account.status)})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 503


@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    import webbrowser, threading
    def open_browser():
        import time; time.sleep(1)
        webbrowser.open("http://localhost:5000")
    threading.Thread(target=open_browser, daemon=True).start()
    print("\n  Dashboard running at http://localhost:5000\n")
    app.run(debug=False, port=5000)
