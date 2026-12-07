<p align="center"><img src="static/logo.svg" width="84" alt="Review Sifter logo"></p>

# Review Sifter: turn a pile of reviews into what to fix and what to reply

Upload customer reviews in **any language and any export format**. Review Sifter sets spam and
duplicates aside, masks personal data, finds the themes customers talk about, measures sentiment
per theme, flags urgent and suspicious reviews, writes an executive summary whose numbers are
checked, and drafts polite replies that a person edits and approves. **Nothing is posted automatically.**

**Live demo: [review-sifter.onrender.com](https://review-sifter.onrender.com)**. Click *Use the sample* to see it on 101 messy
reviews, or upload your own export. It runs on Render's free plan, so the first visit after a quiet spell takes
about a minute to wake up.

![Review Sifter home page: an example review with its topic, sentiment and language picked out](docs/home.png)

![Review Sifter results: summary, sentiment, themes](docs/screenshot.png)

| On the labelled test set (101 messy reviews) | AI pipeline | Offline (no key) |
|---|---|---|
| Spam, gibberish, empty and duplicate reviews handled correctly | **101 / 101** | 101 / 101 |
| Sentiment accuracy (positive / negative / mixed / neutral) | **100 %** (macro-F1 1.00) | 91 % (macro-F1 0.87) |
| Theme purity against the true topics | **82 %** (adjusted Rand 0.57) | 32 % |
| Quotes that are verbatim reviews | **34 / 34** | – |
| Prompt injection flagged and not replied to by AI | **yes** | yes |
| Personal data reaching the AI | **0** | – |
| Reply drafts offering compensation | **0** (1 held for editing) | – |

## How it works

```text
upload (CSV / Excel / JSON / text)
  │  ingest.py   find the text, rating, date and id columns by name, then by content;
  │              any encoding and delimiter; 1-5, 1-10 or 0-100 ratings; capped at 2,000
  ▼
clean.py         strip HTML · detect language (incl. Hindi in English letters) · mask emails,
  │              phones, cards, links · set aside empty / gibberish / spam / near-duplicates ·
  │              flag prompt-injection attempts
  ▼
analyse.py       Gemini annotates each review (batches of 25, JSON schema): sentiment, an English
  │              gist, a NEUTRAL topic phrase, aspects, sarcasm, urgency
  │              → embed the topic phrases → k-means, number of themes chosen by silhouette score
  │              → Gemini names each theme; code counts sentiment and picks real quotes
  │              → executive summary, rejected if it contains any number not in the computed stats
  ▼
replies.py       drafts for negative / mixed / urgent reviews, then code checks each one:
  │              compensation, admitting fault, claimed fixes, personal data, placeholders, length
  ▼
web page + Excel export (summary, themes, every review, reply drafts)
```

Every AI step has a non-AI fallback (rating + VADER sentiment, TF-IDF themes, template summary),
so a missing key, an exhausted quota or a network error degrades the result instead of breaking it.
The page says which method was used.

## What went wrong, and the fixes

1. **Themes split by mood, not topic.** The first version clustered the English gists and produced
   just 2 themes, "complaints" and "praise" (purity 21 %), because opinion words dominate the
   embeddings. **Fix:** the annotator also returns a neutral topic phrase ("room cleanliness",
   "wifi connection") and only that is clustered. Purity went from 21 % to 82 %.
2. **The summary's number check had a gap.** It only looked at numbers followed by "%", so
   "46 percent" and "9 out of 14" were never checked. **Fix:** every number in the AI summary
   must now appear in the computed figures, or the summary is regenerated, then replaced by a template.
3. **Duplicates were missed in small batches.** TF-IDF weights depend on the rest of the batch, so
   "…late today" and "…late today!!" didn't match in a batch of three. **Fix:** plain character
   n-gram frequencies on text with punctuation removed.
4. **Keyboard mashing passed the quality check** ("asdfghjkl qwrtyp"). **Fix:** detect runs of five
   or more consonants across most of the words; "strengths" and "rhythm" still pass (see tests).

## Robustness

- **Real exports:** column names like "Guest Comment" or "Score (out of 10)", Excel files with no
  headers that make sense, nested JSON, JSON Lines, semicolon CSVs in Windows-1252 and pasted text all
  work. These are covered by 29 offline tests: `python -m pytest tests -q`.
- **Any language:** reviews are translated into an English gist before clustering, so Hindi, Hinglish,
  Spanish and English complaints about the same thing share a theme.
- **Sarcasm and wrong stars:** "Five stars for the receptionist's ability to ignore guests" is read as
  negative and listed under "Stars don't match the words".
- **Scale and limits:** batching, retries with backoff, a disk cache for repeated runs, an upload cap
  (8 MB, 2,000 reviews), per-visitor rate limits, background jobs with progress, and jobs deleted
  after an hour.
- **Untrusted text:** reviews are wrapped as data in every prompt, injection attempts are flagged by
  a pattern check, and those reviews get no AI-written reply.

## Responsible use

- **A person approves every reply.** Drafts that promise refunds or freebies, admit legal fault, claim
  a fix nobody confirmed, or contain personal data are held for editing. Urgent reviews (safety,
  health, harassment, legal) are marked "escalate to a manager".
- **Privacy:** emails, phone numbers, card-like numbers and links are masked before any AI call. On a
  deployment the cache is off, so uploaded reviews are never written to disk.
- **Honest numbers:** counts, percentages and quotes are computed in code from the reviews; the AI
  only writes words around them, and its numbers are checked.
- **Data:** the sample reviews are fictional and written for this project. If you analyse real reviews,
  make sure you have the right to use them (your own business's reviews, or a dataset whose licence allows it).

## Run it

```powershell
pip install -r requirements.txt
Copy-Item .env.example .env      # add a free Gemini key from https://aistudio.google.com
python app.py                    # open http://localhost:5050
```

Without a key it runs in offline mode. Other commands:

```powershell
python evaluate.py               # score the AI pipeline on the labelled sample
python evaluate.py --offline     # score the offline fallback
python -m pytest tests -q        # 29 robustness tests, no key needed
python data/make_sample.py       # regenerate the sample reviews and labels
```

Use it from Python:

```python
from reviews.pipeline import analyse_file, to_excel
report = analyse_file(open("my_reviews.csv", "rb").read(), "my_reviews.csv", business="My Cafe")
print(report["summary"]); open("summary.xlsx", "wb").write(to_excel(report))
```

**Deploy (Render, free):** the live demo runs from this repository. New + → Blueprint → choose this
repository (`render.yaml` has every setting) → add `GEMINI_API_KEY`. Pick a US region: Gemini's free tier
rejects some server locations. Pushing to `main` redeploys automatically.

## Limitations

- The test set has 101 reviews of one fictional hotel. It finds failures; it doesn't prove accuracy
  on every kind of business. Run `evaluate.py` on your own labelled sample before relying on it.
- AI output varies a little between runs. Theme boundaries in particular can shift (WiFi and noise
  can merge or split).
- Offline themes are weak (keyword clustering on short texts). The offline mode is a safety net, not
  the main path.
- One review belongs to one theme. A review about both food and noise counts under its main topic.

## Project structure

```text
app.py              web server (background jobs, rate limits, Excel download)
reviews/ingest.py   read any upload, detect columns
reviews/clean.py    normalise, language, PII masking, spam / duplicates / injection
reviews/analyse.py  sentiment, themes, checked summary
reviews/replies.py  reply drafts + safety checks
reviews/pipeline.py run everything, Excel export
reviews/llm.py      Gemini wrapper: JSON schema, retries, cache
static/             the web page (plain HTML, CSS, JS)
data/               fictional sample reviews + labels
evaluate.py         scoring against the labels
tests/              robustness tests and saved evaluation results
```

## License

MIT, see [LICENSE](LICENSE).
