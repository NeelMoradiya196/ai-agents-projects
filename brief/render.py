"""render.py - the brief as HTML (used by the web page and the standalone download)."""
from __future__ import annotations

from html import escape

CSS = """
body{font:16px/1.6 Georgia,"Iowan Old Style","Noto Serif",serif;color:#1d1b18;background:#fbfaf7;margin:0}
.brief{max-width:760px;margin:0 auto;padding:40px 28px 60px}
.brief h1{font-size:2rem;line-height:1.15;margin:0 0 6px;letter-spacing:-.01em}
.brief .meta{font:13px/1.4 system-ui,sans-serif;color:#6b665c;margin-bottom:22px}
.brief .lead{font-size:1.12rem;border-left:3px solid #8a5a2b;padding-left:14px}
.brief h2{font:600 1.05rem/1.3 system-ui,sans-serif;margin:28px 0 6px;letter-spacing:.01em}
.brief sup a{color:#8a5a2b;text-decoration:none;font:600 11px system-ui,sans-serif;padding:0 1px}
.brief table{border-collapse:collapse;width:100%;font:14px/1.4 system-ui,sans-serif;margin:18px 0}
.brief th,.brief td{border-bottom:1px solid #e5e0d6;padding:7px 8px;text-align:left}
.brief th{color:#6b665c;font-weight:600}
.brief td.v{font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap}
.brief ol.src{font:13px/1.5 system-ui,sans-serif;color:#3b3833;padding-left:22px}
.brief ol.src a{color:#1d1b18}
.brief .gaps li{color:#5b564c}
.brief .audit{font:12.5px/1.5 system-ui,sans-serif;color:#6b665c;border-top:1px solid #e5e0d6;margin-top:28px;padding-top:12px}
.brief .warn{background:#f6efe2;border-radius:10px;padding:12px 14px;font:14px/1.5 system-ui,sans-serif}
@media print{body{background:#fff}.brief{padding:0}}
"""


def _refs(refs: list[int]) -> str:
    return "".join(f'<sup><a href="#src{n}" title="Source {n}">[{n}]</a></sup>' for n in refs)


def to_html(b: dict, standalone: bool = False) -> str:
    if b.get("status") != "ok":
        inner = f"<article class='brief'><h1>{escape(b.get('title', 'Brief'))}</h1><p>{escape(b.get('message', ''))}</p></article>"
    else:
        a = b["audit"]
        parts = [f"<article class='brief'><h1>{escape(b['title'])}</h1>",
                 f"<div class='meta'>Research brief · {escape(b['date'])} · {len(b['sources'])} sources · "
                 f"every number links to its source</div>",
                 (f"<p class='warn'><b>Note:</b> {escape(b['coverage_warning'])}</p>" if b.get("coverage_warning") else ""),
                 ("<p class='lead'>" + " ".join(f"{escape(s['text'])}{_refs(s['refs'])}" for s in b["summary"]) + "</p>"
                  if b["summary"] else "")]
        if b["key_figures"]:
            parts.append("<table><thead><tr><th>Key figure</th><th>Value</th><th>Year</th><th></th></tr></thead><tbody>" +
                         "".join(f"<tr><td>{escape(f['label'])}</td><td class='v'>{escape(f['value'])}</td>"
                                 f"<td>{escape(f['year'])}</td><td>{_refs([f['ref']])}</td></tr>" for f in b["key_figures"]) +
                         "</tbody></table>")
        for sec in b["sections"]:
            parts.append(f"<h2>{escape(sec['heading'])}</h2><p>" +
                         " ".join(f"{escape(s['text'])}{_refs(s['refs'])}" for s in sec["sentences"]) + "</p>")
        if b["gaps"]:
            parts.append("<h2>What the sources don't cover</h2><ul class='gaps'>" +
                         "".join(f"<li>{escape(g)}</li>" for g in b["gaps"]) + "</ul>")
        parts.append("<h2>Sources</h2><ol class='src'>" + "".join(
            f"<li id='src{s['n']}'><a href='{escape(s['url'])}' target='_blank' rel='noopener noreferrer'>{escape(s['title'])}</a>"
            f" · {escape(s['publisher'])}{', ' + escape(s['published']) if s['published'] else ''} · accessed {escape(s['accessed'])}</li>"
            for s in b["sources"]) + "</ol>")
        parts.append(f"<div class='audit'>Checks: {a['claims_kept']} of {a['claims_drafted']} drafted claims kept. "
                     f"{len(a['removed'])} removed because a number wasn't found in its cited source or the claim "
                     f"wasn't supported. {a['sources_found']} sources consulted.</div></article>")
        inner = "".join(parts)
    if not standalone:
        return inner
    return (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{escape(b.get('title', 'Brief'))}</title><style>{CSS}</style></head><body>{inner}</body></html>")
