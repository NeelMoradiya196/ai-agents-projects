"""
app.py - web app for the review summariser.

    python app.py                 # http://localhost:5050
    gunicorn app:app              # production (see render.yaml)

Analysis takes 20-120 s, so it runs as a background job: POST /api/analyse returns a job id,
the page polls GET /api/jobs/<id> for progress, then downloads results. Jobs live in memory
for JOB_TTL seconds and are then deleted; nothing is written to disk on a deployment.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque

from flask import Flask, Response, jsonify, request, send_from_directory

from reviews import ingest, llm
from reviews.pipeline import analyse_file, run, to_excel

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = int(os.getenv("MAX_UPLOAD_MB", "8")) * 1024 * 1024
log = logging.getLogger("reviews")
logging.basicConfig(level=logging.INFO)

MAX_REVIEWS = int(os.getenv("MAX_REVIEWS", "2000"))
JOB_TTL = int(os.getenv("JOB_TTL", "3600"))
JOBS_PER_HOUR = int(os.getenv("JOBS_PER_HOUR", "6"))
MAX_RUNNING = int(os.getenv("MAX_RUNNING", "2"))
ingest.MAX_REVIEWS = MAX_REVIEWS

jobs: dict[str, dict] = {}
hits: dict[str, deque] = defaultdict(deque)
lock = threading.Lock()


def client_ip() -> str:
    return (request.headers.get("X-Forwarded-For", "").split(",")[0].strip() or request.remote_addr or "?")


def cleanup():
    now = time.time()
    with lock:
        for jid in [j for j, v in jobs.items() if now - v["created"] > JOB_TTL]:
            jobs.pop(jid, None)


def limited(ip: str) -> str | None:
    now = time.time()
    with lock:
        q = hits[ip]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= JOBS_PER_HOUR:
            return f"Limit reached ({JOBS_PER_HOUR} analyses an hour). Try again later."
        if sum(1 for j in jobs.values() if j["state"] == "running") >= MAX_RUNNING:
            return "The server is busy with other analyses. Try again in a minute."
        q.append(now)
    return None


def start_job(work) -> str:
    jid = uuid.uuid4().hex[:12]
    job = {"state": "running", "step": "Starting", "pct": 0, "created": time.time(), "result": None, "error": None}
    jobs[jid] = job

    def progress(step, frac=0.0):
        job["step"] = step
        job["pct"] = round(100 * frac)

    def target():
        try:
            job["result"] = work(progress)
            job["state"] = "done"
        except ingest.IngestError as exc:
            job.update(state="error", error=str(exc))
        except Exception:  # noqa: BLE001 - details go to the log, the user gets a safe message
            log.exception("analysis failed")
            job.update(state="error", error="Something went wrong during the analysis. Try again.")

    threading.Thread(target=target, daemon=True).start()
    return jid


@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    return jsonify(ai=llm.available(), model=llm.MODEL, max_reviews=MAX_REVIEWS, jobs=len(jobs))


@app.post("/api/analyse")
def analyse():
    cleanup()
    msg = limited(client_ip())
    if msg:
        return jsonify(error=msg), 429
    form = request.form
    settings = {"business": form.get("business", "").strip()[:80] or "our team",
                "signature": form.get("signature", "").strip()[:80],
                "contact": form.get("contact", "").strip()[:120],
                "reply_scope": "all" if form.get("reply_scope") == "all" else "negative"}
    upload = request.files.get("file")
    pasted = form.get("text", "").strip()
    if form.get("sample") == "1":
        raw = open(os.path.join(os.path.dirname(__file__), "data", "sample_reviews.csv"), "rb").read()
        name = "sample_reviews.csv"
        settings["business"] = "Pine Ridge Retreat"
    elif upload and upload.filename:
        raw, name = upload.read(), upload.filename
    elif pasted:
        raw, name = pasted.encode("utf-8"), "pasted.txt"
    else:
        return jsonify(error="Upload a file, paste some reviews, or try the sample."), 400
    try:   # parse now, so format problems come back immediately
        reviews, info = ingest.load(raw, name, form.get("text_column") or None)
    except ingest.IngestError as exc:
        return jsonify(error=str(exc)), 400
    except Exception:  # noqa: BLE001
        log.exception("could not read upload")
        return jsonify(error="Couldn't read that file. Use CSV, Excel, JSON or plain text."), 400
    jid = start_job(lambda progress: run(reviews, info=info, progress=progress, **settings))
    return jsonify(job=jid, detected=info), 202


@app.get("/api/jobs/<jid>")
def job_status(jid):
    job = jobs.get(jid)
    if not job:
        return jsonify(error="This analysis has expired. Run it again."), 404
    body = {"state": job["state"], "step": job["step"], "pct": job["pct"], "error": job["error"]}
    if job["state"] == "done":
        body["result"] = job["result"]
    return jsonify(body)


@app.get("/api/jobs/<jid>/excel")
def job_excel(jid):
    job = jobs.get(jid)
    if not job or job["state"] != "done":
        return jsonify(error="No finished analysis with this id."), 404
    return Response(to_excel(job["result"]), headers={
        "Content-Disposition": "attachment; filename=review_summary.xlsx",
        "Content-Type": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"})


@app.errorhandler(413)
def too_big(_):
    return jsonify(error=f"File too large (max {app.config['MAX_CONTENT_LENGTH'] // 1048576} MB)."), 413


if __name__ == "__main__":
    app.run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5050")), debug=False)
