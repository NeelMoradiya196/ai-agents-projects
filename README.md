# AI agent projects

Four AI-agent exercises from the winter-break handout *"From the 17 October session to practice:
AI-agent skills"*. Each one is a working application rather than a notebook: it handles messy real
input, keeps the AI behind checks written in code, is measured on a test set, and documents what
went wrong and how it was fixed.

| # | Project | What it does | Try it | Headline result |
|---|---|---|---|---|
| 1 | [**Sawal Jawab**: campus FAQ agent](1-campus-faq-agent) | Answers student questions only from institute documents and the academic council website, cites file and page, and says "I don't know" otherwise | [Live demo](https://sawal-jawab-rzn7.onrender.com) | **34 / 35** test questions, all **5 / 5** unanswerable ones refused |
| 2 | [**Workflow automation**: leave-triage agent](2-workflow-automation) | Turns 183,245 raw desktop-activity events into an automation proposal; a Gemini tool-calling agent checks leave applications against policy and never approves anything itself | Runs locally: `python agent/agent.py --no-llm` | **28 / 28** in 3 of 3 runs (rules alone: 25 / 28) |
| 3 | [**Review Sifter**: review summariser](3-review-summariser) | Turns reviews in any language and export format into themes, sentiment, urgent issues and reply drafts a person approves | [Live demo](https://review-sifter.onrender.com) | Sentiment **100 %**, spam and duplicates **101 / 101**, **0** personal data sent to the AI |
| 4 | [**Sourced**: research brief generator](4-research-brief) | Writes a one-page brief from Wikipedia, World Bank data, research papers and your links, and checks every number against the passage it cites | [Live demo](https://research-brief-yz3o.onrender.com) | **25 / 25** topics handled as expected, **103 / 103** numbers traced to a source |

The live demos run on Render's free plan, so the first visit after a quiet spell takes about a
minute to wake up.

## What the four have in common

- **Guardrails in code, not in the prompt.** The model can suggest; code decides. The leave agent
  can only add flags from a fixed list and its status is computed, Review Sifter checks every
  number in its summary, and Sourced removes any claim whose number isn't in the cited passage.
- **Honest failure.** Sawal Jawab refuses when the documents don't say, Sourced answers "can't be
  known" for questions like a share price in 2030, and the leave agent leaves decisions to a person.
- **Measured, then fixed.** Every project has a test set and a results table, and its README has a
  section on what failed and how it was fixed. One example: Review Sifter's themes went from 21 %
  to 82 % purity once it stopped grouping reviews by mood.
- **Careful with untrusted input.** Prompt-injection attempts are detected and treated as data,
  Review Sifter masks personal data before any AI call, and Sourced only fetches public web pages.

## Run a project

Each folder is self-contained, with its own README, `requirements.txt`, `.env.example` and tests:

```bash
cd 3-review-summariser
pip install -r requirements.txt
cp .env.example .env      # add a free Gemini key from https://aistudio.google.com
python app.py
```

The leave agent (`--no-llm`) and Review Sifter also run without a key, using rule-based fallbacks.

The live demos deploy from each project's standalone repository. To deploy from this one instead,
create a Render web service and set its **Root Directory** to the project's folder.

## Repository layout

```text
1-campus-faq-agent/       Sawal Jawab: retrieval (BM25), grounded answers with citations, refusal
2-workflow-automation/    log segmentation, process discovery, Playwright bot, agent/ (leave triage)
3-review-summariser/      Review Sifter: ingest, clean, analyse, reply drafts, web app
4-research-brief/         Sourced: plan, gather sources, draft, verify numbers, render
```

Each folder was imported with its full commit history, so `git log -- 3-review-summariser` shows
how that project was built.

## Author

Neel Moradiya ([@NeelMoradiya196](https://github.com/NeelMoradiya196))

## License

Projects 1, 3 and 4 are MIT licensed; see the `LICENSE` file in each folder. Project 2 has no
licence file, as in its original repository.
