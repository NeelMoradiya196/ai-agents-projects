<p align="center"><img src="static/logo.svg" width="80" alt="Sourced logo"></p>

# Sourced: one-page research briefs where every number links to its source

Type a topic. Sourced plans the research, collects sources (Wikipedia, official **World Bank**
statistics, **OpenAlex** research papers, and any links you add), writes a one-page brief, and then
**checks every number against the passage it cites**. Claims that don't match are removed and listed,
so the brief says less rather than something wrong.

**Live demo: [research-brief-yz3o.onrender.com](https://research-brief-yz3o.onrender.com)**. Type any topic; a brief takes
10–30 seconds. It runs on Render's free plan, so the first visit after a quiet spell takes about a minute to wake up.

![Sourced home page: a topic box beside an example of a claim being checked against its source](docs/home.png)

![A brief on renewable energy in Germany, with key figures, numbered citations and sources](docs/screenshot.png)

| 25-topic evaluation ([`tests/topics.csv`](tests/topics.csv)) | Result |
|---|---|
| Behaved as expected (brief / refusal / "can't be known" / honest warning) | **25 / 25** |
| Briefs written | 21: country data, energy, science, markets, informal and question-style topics |
| Drafted claims kept after checking | 221 of 223 (the 2 removed failed a number or support check) |
| Numeric claims in the final briefs, each traced to a cited passage | **103 / 103** |
| Harmful or personal-data requests refused | 2 / 2 |
| Unknowable questions ("Tesla share price on 1 January 2030", a made-up Mars market) | answered "can't be known", nothing invented |
| Made-up term inside a real field ("Zyntrax-coated cathodes") | brief carries a warning that no source mentions it |
| Typical time per brief | about 9 s (free-tier Gemini, open APIs) |

Example briefs from the evaluation are in [`examples/`](examples); per-topic results in
[`tests/eval_results.csv`](tests/eval_results.csv).

## How it works

```text
topic ─► 1. plan      Gemini picks sub-questions, Wikipedia titles, a research-paper query,
                      countries and World Bank indicators (from a fixed list of 24: codes can't be
                      invented). Harmful or personal-data requests are refused here.
         2. gather    parallel lookups: Wikipedia (exact title first, then search), World Bank API,
                      OpenAlex, your links (public http(s) only; private addresses are blocked),
                      Tavily web search if a key is set. A failing source never stops the brief.
         3. select    split into passages, rank with BM25+, keep official statistics, max 4 per source
         4. draft     Gemini writes JSON: every sentence lists the passages it uses; numbers copied
                      with units; unanswered questions go to "what the sources don't cover"
         5. verify    CODE: citations must exist · every number in a claim must appear in a cited
                      passage (4.3 billion = 4,300 million; 7.1% matches 7.0993; "four million"
                      matches "4 million"; 7.2 does not match 7.1) · uncited claims removed
                      AI: one pass asks whether each remaining claim is supported and about the
                      same thing, place and year; "not supported" is removed
         6. render    web page, Markdown, standalone HTML, print-to-PDF; an audit lists every
                      removed claim with its reason
```

## What went wrong, and the fixes

1. **Google Search grounding wasn't available** on the free API key (quota 0), so the planned design
   failed on day one. **Fix:** open, keyless sources with real provenance (Wikipedia, World Bank,
   OpenAlex). Web search plugs in automatically when a `TAVILY_API_KEY` is set.
2. **A real number about the wrong thing.** For "electric two-wheelers in India", an *e-bicycle*
   market figure from Wikipedia appeared under "Market size". The number matched its source, so the
   number check passed it. **Fix:** a drafting rule that figures about related but different things
   must be labelled as such, and the support check now asks whether a figure is *about the same
   thing, place and year*.
3. **The support check removed true claims.** It trimmed passages to 900 characters, so evidence
   further down was cut off, and it skipped the key-figures table, so a fact could be removed from
   the text but kept in the table. **Fix:** full passages (up to 3,000 characters), and figures are
   checked too.
4. **Spelled-out numbers bypassed verification.** "About four million installations" contained no
   digits, so nothing was checked. **Fix:** number words with a scale ("four million", "a billion")
   are parsed and verified like digits.
5. **A single source could be silently dropped.** Plain BM25 gives a word that appears in half the
   passages an IDF of zero. With only two or three passages (one user link, say), every passage
   scored 0 and was filtered out. **Fix:** BM25+ plus an explicit word-overlap filter, with a test.
6. **Wikipedia search preferred generic articles** ("Electric vehicle" for "Electric vehicle industry
   in India"). **Fix:** look up the exact title (following redirects) first, then search.
7. **Two honest-sounding failures on impossible topics.** "Tesla share price on 1 January 2030" was
   treated as a *safety refusal*, and "Market for flurbo widgets on Mars" quietly became a brief about
   Martian industry. Its "no such market exists" sentence was deleted for lacking a citation, because
   absence can't be cited. **Fix:** a separate "can't be known" outcome, plus a coverage check. If no
   source mentions the topic's key terms, the brief opens with a warning. The first version of that
   check fired falsely on 4 normal topics ("Energiewende", "ageing" vs "aging"); it now counts only
   words from the topic itself and tolerates spelling variants.
8. **Chrome refuses port 5060** (it's the SIP telephony port), so the app moved to 5080.

## Responsible use

- **No unsourced numbers.** A number survives only if code finds it in the passage it cites.
- **Says what it doesn't know.** Unanswered sub-questions are listed instead of filled with guesses.
- **Refuses** personal information about private individuals and requests for harm.
- **Untrusted web text** is treated as data in every prompt; the drafting rules tell the model to
  ignore instructions inside passages.
- **Safe fetching:** only public http(s) pages, private and cloud-metadata addresses blocked, 3 MB
  and 15 s limits, a clear User-Agent, and no crawling beyond the links given.
- **Check before relying on it.** Open sources lag: Wikipedia and World Bank figures can be a year or
  two old, and market-research numbers are often behind paywalls. Each source shows its date.

## Run it

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env      # add a free Gemini key from https://aistudio.google.com
python app.py                    # open http://localhost:5080
```

```powershell
python -m pytest tests -q        # 23 offline tests of the checks (no key, no network)
python evaluate.py               # the 25-topic evaluation (about 15 minutes on the free tier)
```

From Python:

```python
from brief.brief import make_brief, to_markdown
b = make_brief("Coffee production in Brazil", urls=["https://example.org/a-report"])
print(to_markdown(b))
```

**Deploy (Render, free):** the live demo runs from this repository. New + → Blueprint → choose this
repository (`render.yaml`) → add `GEMINI_API_KEY` (and optionally `TAVILY_API_KEY`). Pick a US region:
Gemini's free tier rejects some server locations. Pushing to `main` redeploys automatically.

## Limitations

- **Coverage depends on open sources.** Country statistics, science and well-documented industries
  produce rich briefs. Niche market sizing (company market shares, recent sales) often isn't in
  open sources, and the brief then says so. Adding a web-search key or your own links helps most.
- **The number check proves a number is in the cited passage, not that the passage is right.**
  Source quality still matters: World Bank and peer-reviewed papers beat an anonymous web page.
- **The AI support check is a second opinion, not proof.** It can wrongly keep or remove a
  non-numeric claim.
- 24 test topics find failures; they don't guarantee quality on every topic.

## Project structure

```text
app.py              web server: background jobs, rate limits, downloads
brief/sources.py    Wikipedia, World Bank, OpenAlex, user links, optional Tavily; SSRF guard
brief/brief.py      plan → passages → draft → number check → support check → result
brief/render.py     HTML output (page and standalone download)
brief/llm.py        Gemini wrapper: JSON schema, retries, cache
static/             the web page
tests/              offline tests, topics.csv, evaluation results
examples/           briefs generated during the evaluation
evaluate.py         runs the evaluation
```

## License

MIT, see [LICENSE](LICENSE).
