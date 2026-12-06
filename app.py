"""
app.py - small web server for Sawal Jawab.

Run:   python app.py      then open http://localhost:5000
"""

import os

from flask import Flask, jsonify, request, send_from_directory

from agent import Agent, provider_name

app = Flask(__name__, static_folder="static", static_url_path="/static")
agent = Agent()   # builds the search index once, at start-up

MAX_QUESTION_CHARS = 500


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
    try:
        return jsonify(agent.ask(question))
    except Exception as exc:  # show a readable message instead of a crash page
        message = str(exc)
        if "429" in message or "quota" in message.lower() or "RESOURCE_EXHAUSTED" in message:
            message = "The AI service's free-tier limit was reached. Wait a minute and try again."
        return jsonify(error=message), 502


if __name__ == "__main__":
    # host 0.0.0.0 lets a phone on the same Wi-Fi open http://<laptop-ip>:5000
    host = os.getenv("HOST", "127.0.0.1")
    app.run(host=host, port=int(os.getenv("PORT", "5000")), debug=False)
