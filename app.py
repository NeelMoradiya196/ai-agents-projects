"""
app.py - web app for the research brief generator.

    python app.py            # http://localhost:5080
    gunicorn app:app         # production (see render.yaml)

A brief takes 15-60 s, so it runs as a background job and the page polls for progress.
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
import uuid
from collections import defaultdict, deque

from flask import Flask, Response, jsonify, request, send_from_directory

from brief import llm
from brief.brief import Refused, make_brief, to_markdown
from brief.render import to_html

app = Flask(__name__, static_folder="static", static_url_path="/static")
log = logging.getLogger("brief")
logging.basicConfig(level=logging.INFO)

JOB_TTL = int(os.getenv("JOB_TTL", "3600"))
BRIEFS_PER_HOUR = int(os.getenv("BRIEFS_PER_HOUR", "10"))
MAX_RUNNING = int(os.getenv("MAX_RUNNING", "3"))
jobs: dict[str, dict] = {}
hits: dict[str, deque] = defaultdict(deque)
lock = threading.Lock()


def client_ip() -> str:
    return request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or request.remote_addr or "?"


def limited(ip: str) -> str | None:
    now = time.time()
    with lock:
        for jid in [j for j, v in jobs.items() if now - v["created"] > JOB_TTL]:
            jobs.pop(jid, None)
        q = hits[ip]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= BRIEFS_PER_HOUR:
            return f"Limit reached ({BRIEFS_PER_HOUR} briefs an hour). Try again later."
        if sum(1 for j in jobs.values() if j["state"] == "running") >= MAX_RUNNING:
            return "The server is busy writing other briefs. Try again in a minute."
        q.append(now)
    return None


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify(ai=llm.available(), model=llm.MODEL, web_search=bool(os.getenv("TAVILY_API_KEY")))


@app.post("/api/brief")
def new_brief():
    data = request.get_json(silent=True) or {}
    topic = re.sub(r"\s+", " ", str(data.get("topic", ""))).strip()
    if len(topic) < 3:
        return jsonify(error="Type a topic, for example 'Solid-state batteries'."), 400
    if len(topic) > 300:
        return jsonify(error="Keep the topic under 300 characters."), 400
    urls = [u for u in re.split(r"\s+", str(data.get("urls", ""))) if u.startswith(("http://", "https://"))][:5]
    msg = limited(client_ip())
    if msg:
        return jsonify(error=msg), 429
    jid = uuid.uuid4().hex[:12]
    job = {"state": "running", "step": "Starting", "created": time.time(), "result": None, "error": None}
    jobs[jid] = job

    def work():
        try:
            job["result"] = make_brief(topic, urls, progress=lambda s: job.update(step=s))
            job["state"] = "done"
        except Refused as exc:
            job.update(state="refused", error=str(exc))
        except ValueError as exc:
            job.update(state="error", error=str(exc))
        except Exception as exc:  # noqa: BLE001 - details to the log only
            log.exception("brief failed")
            text = str(exc)
            job.update(state="error", error="The AI service's free limit was reached. Try again in a minute."
                       if "429" in text or "RESOURCE_EXHAUSTED" in text else
                       "Something went wrong while writing the brief. Try again.")

    threading.Thread(target=work, daemon=True).start()
    return jsonify(job=jid), 202


@app.get("/api/jobs/<jid>")
def job_status(jid):
    job = jobs.get(jid)
    if not job:
        return jsonify(error="This brief has expired. Generate it again."), 404
    body = {k: job[k] for k in ("state", "step", "error", "result")}
    if job["state"] == "done":
        body["html"] = to_html(job["result"])         # rendered on the server: one renderer for page and download
    return jsonify(body)


@app.get("/api/jobs/<jid>/<fmt>")
def job_download(jid, fmt):
    job = jobs.get(jid)
    if not job or job["state"] != "done":
        return jsonify(error="No finished brief with this id."), 404
    b = job["result"]
    slug = re.sub(r"[^a-z0-9]+", "-", b["topic"].lower()).strip("-")[:50] or "brief"
    if fmt == "md":
        body, ctype = to_markdown(b), "text/markdown; charset=utf-8"
    elif fmt == "html":
        body, ctype = to_html(b, standalone=True), "text/html; charset=utf-8"
    else:
        return jsonify(error="Unknown format."), 404
    return Response(body, headers={"Content-Type": ctype,
                                   "Content-Disposition": f"attachment; filename={slug}.{fmt}"})


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5080")), debug=False)
