#!/usr/bin/env python3
"""
record_demo_gif.py - records the PI payroll-items demo as an animated GIF
(docs/demo_pi.gif) for the README.

    python demos/record_demo_gif.py

It runs three cases headlessly (a normal case, a missing-input safe stop and a
human-gate case), takes a screenshot after each visible step, and joins the
frames with Pillow. Like the live runner, it never clicks Register or Hold.
"""
import re
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
SERVER = HERE / "pi_payroll_items" / "pi_sandbox_server.py"
OUT = HERE.parent / "docs" / "demo_pi.gif"
BASE = "http://127.0.0.1:8765"
CASES = ["PI-REAL-001", "PI-REAL-004", "PI-REAL-006"]
FIELDS = ["employee_id", "employee_name", "request_type", "category", "amount",
          "effective_date", "status", "document", "processing_comment"]
WIDTH = 960          # GIF width in pixels
STEP_MS = 450        # how long each ordinary frame is shown
HOLD_MS = 2200       # how long the result of each case is shown


def main():
    srv = subprocess.Popen([sys.executable, str(SERVER)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.8)
    frames, durations = [], []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1440, "height": 950})

            def snap(ms=STEP_MS):
                img = Image.open(BytesIO(page.screenshot())).convert("RGB")
                img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
                frames.append(img)
                durations.append(ms)

            for case_id in CASES:
                page.goto(f"{BASE}/payroll-items", wait_until="domcontentloaded")
                page.select_option("#caseSelector", case_id)
                page.click("#loadCase")
                snap(900)
                source = {}
                for f in FIELDS:
                    v = page.locator(f"#source-{f}").inner_text()
                    source[f] = "" if v == "MISSING" else v
                amount_ok = re.fullmatch(r"-?\d+(?:\.\d{1,2})?", source["amount"].replace(",", ""))
                if not source["employee_id"] or not amount_ok:
                    snap(HOLD_MS)          # safe stop: nothing is filled in
                    continue
                for f in FIELDS:
                    value = source[f].replace(",", "") if f == "amount" else source[f]
                    if f == "request_type":
                        page.select_option(f"#{f}", value)
                    else:
                        page.fill(f"#{f}", value)
                    snap()
                page.wait_for_timeout(300)
                snap(HOLD_MS)              # filled form waiting at the human gate
            browser.close()
    finally:
        srv.terminate()

    OUT.parent.mkdir(exist_ok=True)
    palette = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames]
    palette[0].save(OUT, save_all=True, append_images=palette[1:], duration=durations,
                    loop=0, optimize=True)
    print(f"Saved {len(frames)} frames to {OUT.relative_to(HERE.parent)} "
          f"({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
