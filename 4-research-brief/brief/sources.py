"""
sources.py - where the facts come from.

Free, keyless, citable providers:
  * Wikipedia        background, history, market players (article text, with its URL)
  * World Bank       official country statistics; numbers come straight from the API, so
                     they are exact by construction (indicators from a fixed list, no guessing)
  * OpenAlex         research papers (title, year, abstract, citations, DOI)
  * Your own links   any http(s) page or PDF-free article you paste in
Optional, used automatically when a key is set:
  * Tavily web search (TAVILY_API_KEY) - general web results for market news and reports

Every source becomes a Source with an id, a URL and plain text; brief.py only ever cites these.
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import date
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

UA = {"User-Agent": "ResearchBriefGenerator/1.0 (open-source student project)"}
TIMEOUT = 15
MAX_PAGE_BYTES = 3_000_000

# World Bank indicators the planner may choose from. A fixed list means the model can't invent codes.
INDICATORS = {
    "NY.GDP.MKTP.CD": "GDP (current US$)",
    "NY.GDP.MKTP.KD.ZG": "GDP growth (annual %)",
    "NY.GDP.PCAP.CD": "GDP per capita (current US$)",
    "FP.CPI.TOTL.ZG": "Inflation, consumer prices (annual %)",
    "SL.UEM.TOTL.ZS": "Unemployment (% of labour force)",
    "SP.POP.TOTL": "Population, total",
    "SP.URB.TOTL.IN.ZS": "Urban population (% of total)",
    "IT.NET.USER.ZS": "Individuals using the Internet (% of population)",
    "IT.CEL.SETS.P2": "Mobile cellular subscriptions (per 100 people)",
    "NE.EXP.GNFS.ZS": "Exports of goods and services (% of GDP)",
    "NE.IMP.GNFS.ZS": "Imports of goods and services (% of GDP)",
    "BX.KLT.DINV.CD.WD": "Foreign direct investment, net inflows (US$)",
    "NV.IND.MANF.ZS": "Manufacturing, value added (% of GDP)",
    "NV.AGR.TOTL.ZS": "Agriculture, value added (% of GDP)",
    "NV.SRV.TOTL.ZS": "Services, value added (% of GDP)",
    "EG.ELC.ACCS.ZS": "Access to electricity (% of population)",
    "EG.FEC.RNEW.ZS": "Renewable energy consumption (% of total final energy)",
    "EN.GHG.CO2.PC.CE.AR5": "CO2 emissions per capita (t CO2e)",
    "SE.TER.ENRR": "School enrolment, tertiary (% gross)",
    "SH.XPD.CHEX.GD.ZS": "Current health expenditure (% of GDP)",
    "SP.DYN.LE00.IN": "Life expectancy at birth (years)",
    "GB.XPD.RSDV.GD.ZS": "Research and development expenditure (% of GDP)",
    "ST.INT.ARVL": "International tourism, arrivals",
    "IS.VEH.NVEH.P3": "Motor vehicles (per 1,000 people)",
}


@dataclass
class Source:
    id: str
    kind: str
    title: str
    url: str
    publisher: str
    text: str
    published: str = ""
    accessed: str = field(default_factory=lambda: date.today().isoformat())

    def card(self) -> dict:
        return {"id": self.id, "kind": self.kind, "title": self.title, "url": self.url,
                "publisher": self.publisher, "published": self.published, "accessed": self.accessed}


def _get(url: str, **kw):
    r = requests.get(url, headers=UA, timeout=TIMEOUT, **kw)
    r.raise_for_status()
    return r


# ---------- Wikipedia ----------

def wikipedia(query: str, limit: int = 3) -> list[Source]:
    """An article whose title matches the query exactly (following redirects) comes first;
    full-text search fills the rest. Search alone often prefers a generic article."""
    api = "https://en.wikipedia.org/w/api.php"
    exact = _get(api, params={"action": "query", "titles": query, "redirects": 1, "format": "json"}).json()["query"]
    titles = [p["title"] for p in exact.get("pages", {}).values() if "missing" not in p]
    hits = _get(api, params={"action": "query", "list": "search", "srsearch": query, "srlimit": limit,
                             "format": "json"}).json()["query"]["search"]
    titles += [h["title"] for h in hits if h["title"] not in titles]
    titles = titles[:limit]
    if not titles:
        return []
    pages = _get(api, params={"action": "query", "prop": "extracts|info", "explaintext": 1, "inprop": "url",
                              "titles": "|".join(titles), "format": "json",
                              "exlimit": limit}).json()["query"]["pages"]
    out = []
    for p in pages.values():
        text = re.sub(r"\n==+ (See also|References|External links|Further reading|Notes) ==+.*", "",
                      p.get("extract", ""), flags=re.S)
        if len(text) > 300:
            out.append(Source("", "wikipedia", p["title"], p.get("fullurl", ""), "Wikipedia", text[:40000],
                              p.get("touched", "")[:10]))
    return out


# ---------- World Bank ----------

_countries: dict[str, str] | None = None


def country_codes() -> dict[str, str]:
    """name (lower case) -> ISO3 code, for countries and aggregates like 'World'."""
    global _countries
    if _countries is None:
        data = _get("https://api.worldbank.org/v2/country", params={"format": "json", "per_page": 400}).json()[1]
        _countries = {c["name"].lower(): c["id"] for c in data}
        _countries.update({c["id"].lower(): c["id"] for c in data})
        for alias, code in {"usa": "USA", "us": "USA", "united states of america": "USA", "uk": "GBR",
                            "britain": "GBR", "south korea": "KOR", "korea": "KOR", "russia": "RUS",
                            "vietnam": "VNM", "egypt": "EGY", "iran": "IRN", "turkey": "TUR",
                            "global": "WLD", "world": "WLD", "eu": "EUU", "european union": "EUU"}.items():
            _countries.setdefault(alias, code)
    return _countries


def world_bank(indicator: str, country: str, years: int = 6) -> Source | None:
    if indicator not in INDICATORS:
        return None
    code = country_codes().get(country.strip().lower())
    if not code:
        return None
    resp = _get(f"https://api.worldbank.org/v2/country/{code}/indicator/{indicator}",
                params={"format": "json", "mrv": years}).json()
    if len(resp) < 2 or not resp[1]:
        return None
    rows = [r for r in resp[1] if r["value"] is not None]
    if not rows:
        return None
    name = rows[0]["country"]["value"]
    label = INDICATORS[indicator]

    def fmt(v):
        if abs(v) >= 1e9:
            return f"{v / 1e9:,.2f} billion"
        if abs(v) >= 1e6:
            return f"{v / 1e6:,.2f} million"
        return f"{v:,.2f}" if abs(v) < 1000 else f"{v:,.0f}"
    lines = [f"{label}, {name}, {r['date']}: {fmt(r['value'])}" for r in rows]
    text = f"World Bank World Development Indicators. {label} for {name}.\n" + "\n".join(lines)
    return Source("", "world_bank", f"{label}: {name}", f"https://data.worldbank.org/indicator/{indicator}?locations={code}",
                  "World Bank", text, rows[0]["date"])


# ---------- OpenAlex ----------

def openalex(query: str, limit: int = 4) -> list[Source]:
    data = _get("https://api.openalex.org/works", params={
        "search": query, "per-page": limit * 2, "filter": "has_abstract:true",
        "sort": "relevance_score:desc"}).json()["results"]
    out = []
    for w in data:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted(((pos, word) for word, ps in inv.items() for pos in ps))
        abstract = " ".join(word for _, word in words)
        if len(abstract) < 200:
            continue
        authors = ", ".join(a["author"]["display_name"] for a in w.get("authorships", [])[:3])
        venue = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or "research paper"
        url = w.get("doi") or w.get("id")
        text = (f"{w['display_name']} ({w.get('publication_year')}). {authors}. {venue}. "
                f"Cited by {w.get('cited_by_count', 0)}.\nAbstract: {abstract}")
        out.append(Source("", "paper", w["display_name"][:200], url, venue, text[:8000], str(w.get("publication_year") or "")))
        if len(out) >= limit:
            break
    return out


# ---------- user links and optional web search ----------

def _public_url(url: str) -> bool:
    """Refuse non-http(s) and private/loopback addresses (stops the server being used to probe its own network)."""
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        return False
    try:
        for info in socket.getaddrinfo(p.hostname, None):
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
                return False
    except (socket.gaierror, ValueError):
        return False
    return True


def page_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = (soup.title.string or "").strip() if soup.title else ""
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = "\n".join(t.strip() for t in main.get_text("\n").splitlines() if len(t.strip()) > 30)
    return title, text


def web_page(url: str) -> Source | None:
    if not _public_url(url):
        return None
    r = requests.get(url, headers=UA, timeout=TIMEOUT, stream=True, allow_redirects=True)
    r.raise_for_status()
    if "html" not in r.headers.get("Content-Type", "html"):
        return None
    raw = r.raw.read(MAX_PAGE_BYTES, decode_content=True)
    title, text = page_text(raw.decode(r.encoding or "utf-8", errors="replace"))
    if len(text) < 200:
        return None
    host = urlparse(r.url).hostname or ""
    return Source("", "web", title[:200] or host, r.url, host.removeprefix("www."), text[:40000])


def tavily(query: str, limit: int = 5) -> list[Source]:
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return []
    r = requests.post("https://api.tavily.com/search", timeout=30, json={
        "api_key": key, "query": query, "max_results": limit, "include_raw_content": True})
    r.raise_for_status()
    out = []
    for x in r.json().get("results", []):
        text = x.get("raw_content") or x.get("content") or ""
        if len(text) > 200:
            host = urlparse(x["url"]).hostname or ""
            out.append(Source("", "web", x.get("title", host)[:200], x["url"], host.removeprefix("www."), text[:40000]))
    return out


def gather(plan: dict, user_urls: list[str], log=lambda *_: None) -> tuple[list[Source], list[str]]:
    """Run every lookup in parallel. Returns (sources with ids S1.., problems)."""
    jobs = []
    for q in plan.get("wikipedia_queries", [])[:4]:
        jobs.append(("Wikipedia", q, lambda q=q: wikipedia(q)))
    if plan.get("openalex_query"):
        jobs.append(("OpenAlex", plan["openalex_query"], lambda: openalex(plan["openalex_query"])))
    for country in plan.get("countries", [])[:3]:
        for ind in plan.get("indicators", [])[:4]:
            jobs.append(("World Bank", f"{ind} {country}", lambda i=ind, c=country: world_bank(i, c)))
    for q in plan.get("web_queries", [])[:3]:
        if os.getenv("TAVILY_API_KEY"):
            jobs.append(("Web search", q, lambda q=q: tavily(q)))
    for u in user_urls[:5]:
        jobs.append(("Your link", u, lambda u=u: web_page(u)))
    found, problems = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [(name, q, pool.submit(fn)) for name, q, fn in jobs]
        for name, q, f in futures:
            try:
                res = f.result()
                res = [res] if isinstance(res, Source) else (res or [])
                found += res
                if not res and name == "Your link":
                    problems.append(f"Couldn't read {q} (not a public web page, or no article text).")
            except Exception as exc:  # noqa: BLE001 - one failing source never stops the brief
                problems.append(f"{name} lookup failed for '{q}': {type(exc).__name__}")
    unique, seen = [], set()
    for s in found:
        if s.url and s.url not in seen:
            seen.add(s.url)
            unique.append(s)
    for i, s in enumerate(unique, 1):
        s.id = f"S{i}"
    log(f"{len(unique)} sources")
    return unique, problems
