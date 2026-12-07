<p align="center"><img src="static/logo.svg" alt="Sawal Jawab logo" width="104"></p>

# Sawal Jawab — a campus FAQ agent that says "I don't know"

### 🔗 Live demo: **<https://sawal-jawab-rzn7.onrender.com>**

> The live demo answers from the UGAC website (courses, procedures, events). The PDFs are not
> uploaded there. It runs on Render's free plan, so the first visit after a quiet spell takes
> about a minute to wake up.

Sawal Jawab ("question–answer") answers student questions **only** from a fixed set of
institute sources: 11 PDFs (ordinance, academic handbook, curriculum, fee notices, bus schedule…)
plus the **UG Academic Council website** (<https://ugac.iitmandi.ac.in>), including its
1,041-course catalogue, events, announcements and procedure flowcharts.
Every answer cites the file and page it came from, and when the documents don't contain the
answer it refuses instead of guessing.

Built as the **Campus FAQ agent** exercise from the *"From the 17 October session to practice:
AI-agent skills"* handout. The exercise asks for: grounding, retrieval and refusal behaviour.

![Sawal Jawab answering a question, light mode](screenshots/screenshot-light.png)
![Dark mode](screenshots/screenshot-dark.png)

---

## 1. The problem

Students ask the same questions again and again: *What's the minimum attendance? How many
credits for a minor? When does the shuttle run?* The answers exist, but they are spread across
hundreds of PDF pages. A general chatbot will answer confidently, and is sometimes wrong, because it
doesn't know *this* institute's rules. We wanted an assistant that is **only as smart as the
documents** and is honest about what it doesn't know.

## 2. The approach (Retrieval-Augmented Generation)

```
 PDFs ──────────► extract text ─┐
 UGAC website ──► crawl_site.py ─┴► split into ~1000-char passages (file + page, or URL, kept)
                                         │
 question ──► BM25 keyword search ──► top 8 passages
                                         │
              no passage matches? ──► refuse immediately (no AI call)
                                         │
              Gemini, with strict rules: "answer ONLY from these passages,
              cite them as [n], otherwise say I don't know"
                                         │
              answer + cited sources (file, page, snippet) ──► web page
```

| Part | File | Why this choice |
|---|---|---|
| Text extraction | `retriever.py` (pypdf) | All 11 PDFs have selectable text, so no OCR needed |
| Website | `crawl_site.py` → `web_cache/ugac.json` | Downloaded once, searched offline; see section 5 |
| Search | `retriever.py` (BM25) | Free, offline, fast and explainable: shared rare words score higher. Light stemming (internship = intern) and typo correction ("intership" → "internship") |
| Answering | `agent.py` (Gemini, Groq as a backup) | Free tier; temperature 0.1 for consistent answers |
| Web server | `app.py` (Flask) | Two small JSON endpoints: `/api/ask`, `/api/health` |
| Interface | `static/` (HTML, CSS, JS, no frameworks) | Light + dark mode, glass bars, works on phones |
| Evaluation | `run_tests.py`, `tests/questions.csv` | 27 questions, auto-check + manual verdict column |

## 3. How it was measured

35 test questions in [`tests/questions.csv`](tests/questions.csv):
**30 answerable** (22 from the PDFs, 5 from the website, 3 informal or misspelled phrasings taken
from a real phone session) and **5 unanswerable** (WiFi password,
placement package, another college's fees…), which the agent must refuse.

Auto-check rule: an answerable question passes if the answer contains every expected keyword
and isn't a refusal. An unanswerable one passes if the agent refuses. Keyword checks are only a
first pass, so every answer is also read by hand (`manual_verdict` column in `tests/results.csv`).

| Run | Change | Search found the right document | Answerable correct | Unanswerable refused | Overall |
|---|---|---|---|---|---|
| v1 | first version | 17 / 18 | 19 / 22 | 5 / 5 | **24 / 27** |
| v2 | index file names + accept `[2, 5]` citations | 18 / 18 | 20 / 22 | 5 / 5 | **25 / 27** |
| v3 | + UGAC website, 5 new website questions | 23 / 23 | 26 / 27 | 5 / 5 | **31 / 32** |
| v4 | stemming, typo correction, flowchart paths kept whole; 3 phrasing tests | 26 / 26 | 29 / 30 | 5 / 5 | **34 / 35** |

Full outputs: [`results_v1.csv`](tests/results_v1.csv), [`results_v2.csv`](tests/results_v2.csv),
[`results_v3.csv`](tests/results_v3.csv), [`results.csv`](tests/results.csv) (v4). AI answers vary slightly between runs. The attendance
question (Q1) passed in v3 because the agent reported both documents' numbers, but it has failed
in earlier runs, so treat it as borderline.

## 4. What failed (and what we learned)

1. **A document that never says its own name.** *"Who is the chairperson of SCEE?"* failed
   because the word "SCEE" only appears in the file name `SCEE.pdf`, not in the text.
   **Fix:** index the file name together with every passage. Retrieval went from 17/18 to 18/18.
2. **Citation format drift.** The model sometimes wrote `[2, 8]` instead of `[2][8]`, so the
   sources disappeared from the UI. **Fix:** a clearer prompt rule *and* a parser that accepts both.
3. **Conflicting documents.** The 2022-23 handbook says **70 %** minimum attendance; the 2026
   ordinance says **80 %**. In v1/v2 keyword search ranked the handbook higher, so the agent
   reported only 70 %. With more passages per question and a "mention conflicts" rule, v3 now
   reports both, but not reliably. The real fix is to replace the 2022-23 handbook with the
   **2026 handbook** that the UGAC website links to.
4. **Tables flattened into text.** The academic calendar is a grid; once extracted, dates and
   events are scrambled. *"Last date for makeup exams?"* gets **"I don't know"**. That's the
   *safe* failure: it refuses rather than inventing a date. The restaurant-menu price question
   passed, but table layouts make that answer fragile, so check it against the PDF.
5. **A retired model.** The first model we used was retired for new users mid-project. The
   model name now lives in `.env`, so changing it needs no code edit.
6. **"User location is not supported."** The first deployment worked locally but every answer
   failed online. Gemini's free tier checks the **server's** location, not the user's, and the
   first Render region wasn't supported. **Fix:** redeploy in a US region. The page now explains
   this error instead of showing "something went wrong".
7. **Real users don't type like test questions.** On a phone, *"What to do after getting 6 month
   intern"* and *"…getting intership"* were both refused. Three causes: exact-word search ("intern"
   ≠ "internship", and the typo matched nothing); the internship flowchart was cut into two passages,
   so the 6-month steps arrived without their context; and the flowchart text had lost which steps
   follow which choice. **Fixes:** light stemming, typo correction against the documents' own
   vocabulary, small web pages kept whole, and flowcharts written out path by path ("If you choose:
   6 Months > Onsite: 1. … 10. …"). Both phone questions are now in the test set and pass.

We did **not** tune the code to pass the remaining two tests, because that would only make the
score look better without making the agent better.

## 5. Reading the UGAC website

`ugac.iitmandi.ac.in` is a JavaScript app: the HTML page is empty and the browser builds the
content. A normal "download the page" approach sees nothing, so `crawl_site.py` reads what the
browser reads:

1. **The site's public JSON feeds**: courses (1,041, about half with syllabus links), departments,
   events, announcements and resources. This is clean, structured data.
2. **The procedure flowcharts** (internship approvals, bonafide certificate) live inside the
   site's JavaScript bundle. The crawler turns each flowchart into step-by-step text. This part
   depends on how the site is built, so if the site changes it is skipped with a warning.

Decisions:
- **Downloaded once, not live.** Run `python crawl_site.py` to refresh. Questions never trigger
  web requests, so answers stay fast, testable and reproducible.
- **No open web search.** Only this one official site, so the "answer only from known sources"
  promise still holds and random pages can't inject instructions into the agent.
- **Polite crawling.** One request at a time with a pause and a clear User-Agent. The site has
  no `robots.txt` rules.
- **Faculty-contacts pages are skipped** to keep personal data (names, phones, emails) out.
- Website citations show a **Website** badge and link straight to the page.

## 6. Responsible use

- **No personal data in prompts.** Only public institute documents are used. The PDFs
  themselves are not in this repository; add your own to a `Docs/` folder.
- **Sources always shown.** Each fact links to a file and page; the snippet is one tap away.
- **Refusal over guessing.** If search finds nothing, the AI is never called. If the passages
  don't contain the answer, the reply is a fixed "I don't know" message.
- **A human checks.** Test answers are reviewed by hand, and the page tells users to verify the
  cited page before relying on an answer.
- **Secrets stay local.** API keys live in `.env`, which git ignores.
- **AI assistance:** this project was built with help from an AI coding assistant.
  We reviewed, ran and tested all of it, and the design decisions and evaluation are ours.

## 7. Run it yourself

Requirements: Python 3.10+ and a free Gemini API key from <https://aistudio.google.com>.

```powershell
git clone https://github.com/NeelMoradiya196/sawal_jawab.git
cd sawal_jawab
pip install -r requirements.txt
Copy-Item .env.example .env      # then open .env and paste your key
mkdir Docs                       # put your PDFs here (optional)
python crawl_site.py             # download the UGAC website (about 1 minute)
python app.py                    # open http://localhost:5000
```

**On your phone** (same Wi-Fi): run `$env:HOST="0.0.0.0"; python app.py`, then open
`http://<your-laptop-IP>:5000` on the phone (find the IP with `ipconfig`).

**Run the tests:**

```powershell
python run_tests.py                  # full test, ~27 AI calls (about 3 minutes)
python run_tests.py --retrieval-only # search step only, free and instant
```

**Hit the free-tier limit?** Get a free key at <https://console.groq.com>, then set
`LLM_PROVIDER=groq` and `GROQ_API_KEY=...` in `.env`.

**Deploy your own (Render, free):** connect the repo as a Render web service (the included
`render.yaml` has every setting), add `GEMINI_API_KEY` as an environment variable, and pick a
**US region**. The build runs `crawl_site.py`, so the site answers from the UGAC website.
Public visitors are limited to 8 questions a minute each (30 for the whole site) to protect the
free AI quota, and the key never leaves the server.

## 8. The interface

- **"Blue hour" palette.** Colours were sampled from our mood-board photos of dark rooms lit only by
  blue twilight through a window: navy shadows `#0f1529`, cobalt `#1b429b` and window-glow blue `#4d7bd2`.
  The background has a soft light shaft through vertical blinds, drawn in pure CSS. Light mode is the
  same scene at morning: a periwinkle-tinted background instead of flat white, so it keeps the identity.
  Every text colour passes WCAG AA contrast (4.5:1 or more) in both themes.
- **Light and dark mode.** It follows the device setting, and the moon/sun button overrides it (remembered).
- **Scroll-edge fade.** Answers fade out under the message box instead of colliding with it.
- **Glass only where it belongs.** The top bar and the message box are frosted glass that floats over
  a soft colour backdrop. Answers sit on solid cards so text stays sharp (Apple's Liquid Glass rule:
  glass for controls, not content).
- **Accessible.** WCAG contrast of 4.5:1 or more in both themes, 44 px touch targets, full keyboard use,
  visible focus, screen-reader labels, and respect for *reduce motion*, *reduce transparency* and
  *increase contrast*.
- **Cross-browser.** `-webkit-` prefixes for Safari, a solid fallback where blur isn't supported,
  `100dvh` + safe-area insets for phones with notches, lighter blur on phones for smooth scrolling.

## 9. Project structure

```
app.py            web server
agent.py          prompt, AI call, citation handling
retriever.py      PDF + web loading, chunking, BM25 search
crawl_site.py     downloads the UGAC website into web_cache/
run_tests.py      evaluation script
tests/            questions.csv, results.csv, results_v1.csv
static/           index.html, style.css, app.js
.env.example      settings template (copy to .env)
Docs/             your PDFs (not committed)
web_cache/        downloaded website text (not committed; re-create with crawl_site.py)
```

## Team

Neel Moradiya ([@NeelMoradiya196](https://github.com/NeelMoradiya196))

## License

MIT, see [LICENSE](LICENSE).
