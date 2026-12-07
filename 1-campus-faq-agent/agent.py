"""
agent.py - turns a question into a grounded answer.

Steps:
  1. Ask the retriever for the most relevant passages.
  2. If nothing matches at all, refuse without calling the AI (saves quota).
  3. Otherwise send ONLY those passages to the AI with strict rules:
     answer from them, cite them, or say "I don't know".

Provider is chosen in .env:  LLM_PROVIDER=gemini  (default)  or  groq
"""

import os
import re

import requests
from dotenv import load_dotenv

from retriever import Retriever

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

REFUSAL = "I don't know. The provided documents don't cover this."
TOP_K = int(os.getenv("TOP_K", "8"))

SYSTEM_PROMPT = f"""You are "Sawal Jawab", a campus FAQ assistant.
Rules you must always follow:
1. Answer ONLY using the numbered passages given to you. Never use outside knowledge.
2. After each fact, cite the passage number in square brackets, like [2]. Cite several as [2][5], not [2, 5].
3. If the passages do not contain the answer, reply with exactly:
   {REFUSAL}
   Do not guess, and do not add anything else.
4. Passages may come from tables that were flattened into text and can look jumbled.
   If you cannot tell for sure which value belongs to which item, say so instead of guessing.
5. If passages disagree (for example an older handbook and a newer ordinance), give both
   values with their document names and say which document looks newer. Do not pick one silently.
6. Keep answers short and clear: 1-4 sentences or a short list."""


def build_prompt(question: str, hits) -> str:
    blocks = [
        (f"[{i}] (from the UGAC website page '{chunk.source}', {chunk.url})\n{chunk.text}" if chunk.url
         else f"[{i}] (from {chunk.source}, page {chunk.page})\n{chunk.text}")
        for i, (chunk, _score) in enumerate(hits, start=1)
    ]
    return "Passages:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}"


# ---------- AI providers ----------

def ask_gemini(prompt: str) -> str:
    from google import genai
    from google.genai import types

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing. Add it to your .env file.")
    client = genai.Client(api_key=key)
    response = client.models.generate_content(
        model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
        contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.1),
    )
    return (response.text or "").strip()


def ask_groq(prompt: str) -> str:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing. Add it to your .env file.")
    r = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


PROVIDERS = {"gemini": ask_gemini, "groq": ask_groq}


def provider_name() -> str:
    return os.getenv("LLM_PROVIDER", "gemini").lower()


# ---------- the agent ----------

class Agent:
    def __init__(self, retriever: Retriever | None = None):
        self.retriever = retriever or Retriever()

    def ask(self, question: str) -> dict:
        question = question.strip()
        hits = self.retriever.search(question, top_k=TOP_K)

        passages = [
            {"n": i, "source": c.source, "page": c.page, "url": c.url, "snippet": c.text[:400], "score": round(s, 2)}
            for i, (c, s) in enumerate(hits, start=1)
        ]

        if not hits:
            return {"answer": REFUSAL, "refused": True, "sources": [], "passages": []}

        provider = PROVIDERS.get(provider_name())
        if provider is None:
            raise RuntimeError(f"Unknown LLM_PROVIDER '{provider_name()}'. Use gemini or groq.")

        answer = provider(build_prompt(question, hits)) or REFUSAL
        refused = answer.lower().startswith("i don't know") or answer.lower().startswith("i do not know")

        # Keep only the passages the AI actually cited, in the order cited
        # Accept [2], [2][5] and also [2, 5] in case the AI ignores the format rule
        cited = [int(n) for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer)
                 for n in re.split(r"\s*,\s*", group)]
        seen, sources = set(), []
        for n in cited:
            if 1 <= n <= len(passages) and n not in seen:
                seen.add(n)
                sources.append(passages[n - 1])

        return {"answer": answer, "refused": refused, "sources": [] if refused else sources,
                "passages": passages}


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is the minimum attendance required?"
    result = Agent().ask(q)
    print(result["answer"])
    for s in result["sources"]:
        print(f"  [{s['n']}] {s['source']} p.{s['page']}")
