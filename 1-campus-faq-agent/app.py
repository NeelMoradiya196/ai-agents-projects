"""
app.py - small web server for Sawal Jawab.

Run locally:   python app.py      then open http://localhost:5000
On Render:     gunicorn app:app   (see render.yaml)
"""

import logging
import os
import threading
import time
from collections import defaultdict, deque

from flask import Flask, jsonify, request, send_from_directory

from agent import Agent, provider_name

app = Flask(__name__, static_folder="static", static_url_path="/static")
agent = Agent()   # builds the search index once, at start-up
log = logging.getLogger("sawal_jawab")

MAX_QUESTION_CHARS = 500

# ---------- rate limits ----------
# A public link means anyone can spend the free AI quota, so we cap it:
#   per visitor: PER_IP_LIMIT questions per minute
#   whole site:  GLOBAL_LIMIT questions per minute (stays under the free tier)
PER_IP_LIMIT = int(os.getenv("PER_IP_LIMIT", "8"))
GLOBAL_LIMIT = int(os.getenv("GLOBAL_LIMIT", "30"))
WINDOW = 60  # seconds
_hits: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()


def client_ip() -> str:
    # Render (and most hosts) put the real visitor address first in X-Forwarded-For
    forwarded = request.headers.get("X-Forwarded-For", "")
    return forwarded.split(",")[0].strip() or request.remote_addr or "unknown"


def over_limit(ip: str) -> str | None:
    """Record this request; return a message if a limit is exceeded."""
    now = time.monotonic()
    with _lock:
        for key in (ip, "*"):
            q = _hits[key]
            while q and now - q[0] > WINDOW:
                q.popleft()
        if len(_hits[ip]) >= PER_IP_LIMIT:
            return "You're asking quickly! Wait a minute, then try again."
        if len(_hits["*"]) >= GLOBAL_LIMIT:
            return "Lots of people are asking right now. Try again in a minute."
        _hits[ip].append(now)
        _hits["*"].append(now)
    return None


# ---------- routes ----------

@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    chunks = agent.retriever.chunks
    docs = sorted({c.source for c in chunks if not c.url})
    web_pages = len({(c.source, c.url) for c in chunks if c.url})
    return jsonify(provider=provider_name(), documents=docs, web_pages=web_pages,
                   web_fetched_at=agent.retriever.web_fetched_at, chunks=len(chunks))


@app.post("/api/ask")
def ask():
    data = request.get_json(silent=True) or {}
    question = str(data.get("question", "")).strip()
    if not question:
        return jsonify(error="Type a question first."), 400
    if len(question) > MAX_QUESTION_CHARS:
        return jsonify(error=f"Keep questions under {MAX_QUESTION_CHARS} characters."), 400
    limited = over_limit(client_ip())
    if limited:
        return jsonify(error=limited), 429
    try:
        return jsonify(agent.ask(question))
    except Exception as exc:
        # Full details go to the server log only; visitors get a safe, readable message.
        log.exception("ask failed")
        text = str(exc)
        if "429" in text or "quota" in text.lower() or "RESOURCE_EXHAUSTED" in text:
            return jsonify(error="The AI service's free-tier limit was reached. Wait a minute and try again."), 503
        if "location is not supported" in text.lower():
            # Gemini's free tier judges location by the SERVER's region, not the visitor's
            return jsonify(error="The AI service isn't available from this server's region. "
                                 "The site owner needs to switch AI provider or server region."), 503
        if "API_KEY" in text or "missing" in text.lower():
            return jsonify(error="The server isn't set up with an AI key yet."), 503
        return jsonify(error="Something went wrong while answering. Try again in a moment."), 502


if __name__ == "__main__":
    # host 0.0.0.0 lets a phone on the same Wi-Fi open http://<laptop-ip>:5000
    host = os.getenv("HOST", "127.0.0.1")
    app.run(host=host, port=int(os.getenv("PORT", "5000")), debug=False)
