"""
crawl_site.py - downloads the UG Academic Council website once and saves it
to web_cache/ugac.json, which the retriever then searches like the PDFs.

    python crawl_site.py        (run again whenever you want fresh content)

How the site works: ugac.iitmandi.ac.in is a JavaScript app. The HTML page is
empty; the content comes from two places, and we read both:
  1. Its public JSON data feeds (/api/courses, /api/events, ...): clean data.
  2. Its JavaScript bundle, which holds the two procedure flowcharts
     (internship, bonafide certificate) and the official-documents list.
     This part depends on how the site is built: if the site changes, the
     crawler skips it with a warning and still saves the data feeds.

Deliberately NOT collected: the faculty-contacts pages (names, phone numbers,
emails) - we keep personal data out of the agent.

Politeness: one request at a time with a pause, a clear User-Agent, and
nothing is fetched while people use the app (only when you run this script).
"""

import json
import os
import re
import sys
import time
from datetime import datetime, timezone

import requests

BASE = "https://ugac.iitmandi.ac.in"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; SawalJawab-student-project/1.0)"}
PAUSE = 0.5  # seconds between requests
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "web_cache", "ugac.json")


def get(path: str):
    time.sleep(PAUSE)
    r = requests.get(BASE + path, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r


def paged(endpoint: str, extra: str = "") -> list:
    """Read every page of a feed like /api/courses/?skip=0&limit=100."""
    items, skip = [], 0
    while True:
        batch = get(f"/api/{endpoint}/?skip={skip}&limit=100{extra}").json()
        items += batch
        if len(batch) < 100:
            return items
        skip += 100


def clean(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def day(iso) -> str:
    """'2026-08-06T19:00:00Z' -> '6 August 2026'"""
    if not iso:
        return ""
    try:
        d = datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
        return f"{d.day} {d:%B %Y}"
    except ValueError:
        return str(iso)


def doc(title: str, url: str, text: str) -> dict:
    return {"title": title, "url": url, "text": text.strip()}


# ---------- 1. data feeds ----------

def from_feeds() -> list[dict]:
    docs = []

    departments = {d["id"]: d for d in paged("departments")}
    for d in departments.values():
        if clean(d.get("description")):
            docs.append(doc(f"Department {d['code']}", f"{BASE}/courses",
                            f"{d['name']} ({d['code']}). {clean(d['description'])}"))

    courses = paged("courses")
    for c in courses:
        dept = departments.get(c.get("department_id")) or {}
        offered = f" Offered by {dept['name']} ({dept['code']})." if dept else ""
        hours = (f" Hours per week: lecture {c['lecture_hours']:g}, tutorial {c['tutorial_hours']:g}, "
                 f"practical {c['practical_hours']:g}." if c.get("lecture_hours") is not None else "")
        syllabus = f" Syllabus: {c['syllabus_url']}" if c.get("syllabus_url") else ""
        docs.append(doc(f"Course {c['code']}", f"{BASE}/courses",
                        f"Course {c['code']}: {clean(c['name'])}. Credits: {c['credits']}."
                        f"{hours}{offered}{syllabus}"))

    for a in paged("announcements"):
        attach = f" Attachment: {a['attachment_url']}" if a.get("attachment_url") else ""
        docs.append(doc(f"Announcement: {clean(a['title'])}", f"{BASE}/announcements?open={a['id']}",
                        f"Announcement ({clean(a.get('category'))}, published {day(a.get('published_at'))}): "
                        f"{clean(a['title'])}. {clean(a.get('content'))}{attach}"))

    for e in paged("events", "&upcoming_only=false"):
        when = day(e.get("date")) + (f" to {day(e['end_date'])}" if e.get("end_date") else "")
        parts = [f"Event: {clean(e['title'])}. Date: {when}."]
        if e.get("location"):
            parts.append(f"Venue: {clean(e['location'])}.")
        if e.get("audience"):
            parts.append(f"For: {clean(e['audience'])}.")
        if e.get("description"):
            parts.append(clean(e["description"]))
        if e.get("registration_url"):
            parts.append(f"Registration: {e['registration_url']}")
        docs.append(doc(f"Event: {clean(e['title'])}", f"{BASE}/events", " ".join(parts)))

    for r in paged("resources"):
        docs.append(doc(f"Resource: {clean(r['title'])}", f"{BASE}/resources",
                        f"{clean(r['title'])} ({clean(r.get('category'))}, {r.get('academic_year', '')}) "
                        f"is available at {r.get('file_url', '')}"))

    print(f"  feeds: {len(departments)} departments, {len(courses)} courses, "
          f"{sum(d['title'].startswith('Announcement') for d in docs)} announcements, "
          f"{sum(d['title'].startswith('Event') for d in docs)} events")
    return docs


# ---------- 2. JavaScript bundle (flowcharts + documents list) ----------

STR = r"`([^`]*)`"   # a JavaScript template-literal string


def parse_flow(flow: str) -> dict:
    """Flowchart object -> {node_id: {kind, title, body, notes, options, next, emails, attachments}}."""
    nodes = {}
    starts = list(re.finditer(r"(\w+):\{kind:`(\w+)`", flow))
    for i, m in enumerate(starts):
        seg = flow[m.end(): starts[i + 1].start() if i + 1 < len(starts) else len(flow)]
        options = re.findall(r"\{label:" + STR + r",branch:" + STR + r",next:`(\w+)`\}", seg)
        emails = re.findall(r"\{label:" + STR + r",addr:" + STR + r"\}", seg)
        rest = re.sub(r"options:\[.*?\}\]", "", seg)            # so option 'next' isn't read as the node's
        title = re.search(r"title:" + STR, seg)
        body = re.search(r"body:" + STR, seg)
        meta = re.search(r"meta:\[(.*?)\]", seg)
        attach = re.search(r"attachments:\[(.*?)\]", seg)
        nxt = re.search(r"next:`(\w+)`", rest)
        nodes[m.group(1)] = {
            "kind": m.group(2),
            "title": clean(title.group(1)) if title else m.group(1),
            "body": clean(body.group(1)) if body else "",
            "notes": [clean(n) for n in re.findall(STR, meta.group(1))] if meta else [],
            "options": options, "emails": emails,
            "attachments": re.findall(STR, attach.group(1)) if attach else [],
            "next": nxt.group(1) if nxt else None,
        }
    return nodes


def describe(node: dict) -> str:
    text = node["title"] + (f": {node['body']}" if node["body"] else "")
    if node["emails"]:
        text += " Email " + ", ".join(f"{label}: {addr}" for label, addr in node["emails"]) + "."
    if node["attachments"]:
        text += " Attach: " + ", ".join(node["attachments"]) + "."
    if node["notes"]:
        text += " Note: " + " ".join(node["notes"])
    return text


def flow_to_text(flow: str) -> str:
    """Spell out every path through the flowchart, e.g.
    'Path: Yes, I got one! > 6 Months' followed by its numbered steps."""
    nodes = parse_flow(flow)
    if "start" not in nodes:
        return "\n".join(f"- {describe(n)}" for n in nodes.values())
    paths = []

    def walk(node_id, choices, steps, seen):
        while node_id and node_id in nodes and node_id not in seen:
            seen = seen | {node_id}
            node = nodes[node_id]
            if node["options"]:                       # a question: follow every answer
                if node["kind"] != "start":
                    steps = steps + [f"Decide: {node['title']}"]
                for label, _branch, nxt in node["options"]:
                    walk(nxt, choices + [clean(label)], steps, seen)
                return
            steps = steps + [describe(node)]
            node_id = node["next"]
        paths.append((choices, steps))

    walk("start", [], [], frozenset())
    blocks = []
    for choices, steps in paths:
        head = "If you choose: " + " > ".join(choices) if choices else "Steps"
        blocks.append(head + "\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))
    return "\n\n".join(blocks)


def from_bundle() -> list[dict]:
    html = get("/").text
    src = re.search(r'src="(/assets/index-[^"]+\.js)"', html)
    if not src:
        print("  warning: JavaScript bundle not found; skipping flowcharts")
        return []
    js = get(src.group(1)).text
    docs = []

    # flowcharts: each looks like  X={start:{kind:`start`,...}} ... ,Y={eyebrow:`..`,title:`..`,text:`..`}
    starts = [m.start() for m in re.finditer(r"=\{start:\{kind:", js)]
    procedures = re.findall(r"\{slug:`([\w-]+)`,title:" + STR + r",desc:" + STR, js)
    for n, pos in enumerate(starts):
        intro = re.search(r"\{eyebrow:" + STR + r",title:" + STR + r",text:" + STR + r"\}", js[pos:pos + 20000])
        flow = js[pos: pos + intro.start()] if intro else js[pos: pos + 15000]
        slug, title, desc = procedures[n] if n < len(procedures) else (f"flow-{n}", "Procedure", "")
        heading = intro.group(2) if intro else title
        docs.append(doc(heading, f"{BASE}/resources/procedures/{slug}",
                        f"{heading}. {desc}\nSteps:\n{flow_to_text(flow)}"))

    # official documents list on the resources page
    block = re.search(r"documents:\[(.*?)\]\}", js)
    if block:
        items = re.findall(r"title:" + STR + r",desc:" + STR, block.group(1))
        if items:
            docs.append(doc("Official documents (UGAC resources page)", f"{BASE}/resources",
                            "Official documents listed on the UGAC website:\n" +
                            "\n".join(f"- {t}: {d}" for t, d in items)))

    print(f"  bundle: {len(starts)} procedure flowcharts, documents list: {'yes' if block else 'no'}")
    return docs


def main():
    print(f"Reading {BASE} ...")
    docs = from_feeds()
    try:
        docs += from_bundle()
    except Exception as exc:  # the feeds are still worth saving
        print(f"  warning: could not read the JavaScript bundle ({exc})")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"site": BASE, "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   "documents": docs}, f, ensure_ascii=False, indent=1)
    print(f"Saved {len(docs)} web documents to {os.path.relpath(OUT, HERE)}")


if __name__ == "__main__":
    sys.exit(main())
