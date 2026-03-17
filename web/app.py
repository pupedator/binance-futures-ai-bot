"""
web/app.py
----------
Flask web server for the AI Trading Bot dashboard.

Endpoints
---------
  GET  /              — Dashboard HTML
  GET  /api/status    — Bot status JSON (equity, positions, performance, risk)
  POST /api/start     — Start the bot  {live: bool}
  POST /api/stop      — Stop the bot
  GET  /api/logs      — Recent log lines  ?since=<seq>  (returns new lines only)

Run
---
    python web/app.py
    # Open http://localhost:5000 in your browser
"""

import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, render_template, request

from monitoring.logger import setup_logging
from monitoring.telegram_bot import TelegramBot
from web.bot_controller import BotController
from web.log_handler import web_log_handler

# ── Logging — attach web handler BEFORE any imports that log ─────────────────
setup_logging("INFO")
logging.getLogger().addHandler(web_log_handler)

logger = logging.getLogger(__name__)

# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__,
            template_folder="templates",
            static_folder="static")
app.secret_key = os.urandom(24)

controller   = BotController()
telegram_bot = TelegramBot(controller=controller)
telegram_bot.start_polling()   # background thread — listens for /status /pos etc.


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/status")
def status():
    return jsonify(controller.get_status())


@app.route("/api/start", methods=["POST"])
def start():
    body = request.get_json(silent=True) or {}
    live = bool(body.get("live", False))
    ok, msg = controller.start(live=live)
    return jsonify({"success": ok, "message": msg})


@app.route("/api/stop", methods=["POST"])
def stop():
    ok, msg = controller.stop()
    return jsonify({"success": ok, "message": msg})


@app.route("/api/logs")
def logs():
    since = request.args.get("since", 0, type=int)
    records = web_log_handler.get_since(since)
    return jsonify({
        "logs":       records,
        "latest_seq": web_log_handler.latest_seq,
    })


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logger.info("╔═══════════════════════════════════════════╗")
    logger.info("║  AI Trading Bot  —  Web Dashboard         ║")
    logger.info("║  Open http://localhost:8080 in browser    ║")
    logger.info("╚═══════════════════════════════════════════╝")
    app.run(host="0.0.0.0", port=8080, debug=False, threaded=True)
