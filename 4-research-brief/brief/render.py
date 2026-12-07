"""render.py - the brief as HTML (used by the web page and the standalone download)."""
from __future__ import annotations

from html import escape
from pathlib import Path

_STATIC = Path(__file__).resolve().parent.parent / "static"
CSS = (_STATIC / "brief.css").read_text(encoding="utf-8")
FONTS = ("<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,400;6..72,500;6..72,600"
         "&family=Schibsted+Grotesk:wght@400;500;600&display=swap'>")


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
            f"<title>{escape(b.get('title', 'Brief'))}</title>{FONTS}<style>body{{margin:0;padding:24px 12px;background:#eef0f3}}"
            f"@media print{{body{{background:#fff;padding:0}}}}{CSS}</style></head><body>{inner}</body></html>")
