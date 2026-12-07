"""
llm.py - one small wrapper around Gemini used by the whole pipeline.

* JSON mode with a schema, so every answer is machine-checked structured output.
* Retries with a growing wait on rate limits and network errors.
* A disk cache keyed by the exact request, so re-running on the same reviews costs nothing.
* available() is False without a key: every stage then has a non-AI fallback.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = Path(os.getenv("CACHE_DIR", ROOT / ".cache"))
_lock = threading.Lock()


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
_client = None


def available() -> bool:
    return bool(os.getenv("GEMINI_API_KEY")) and os.getenv("DISABLE_AI", "") != "1"


def client():
    global _client
    if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def _cache_get(kind: str, payload) -> object | None:
    if os.getenv("DISABLE_CACHE") == "1":          # public deployments: keep no review text on disk
        return None, None
    key = hashlib.sha256(json.dumps([kind, payload], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    f = CACHE_DIR / f"{key}.json"
    return (json.loads(f.read_text(encoding="utf-8")), f) if f.exists() else (None, f)


def _cache_put(f: Path | None, value):
    if f is None:
        return
    with _lock:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _retry(fn, retries: int = 5):
    for attempt in range(retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised unless temporary
            text = str(exc)
            temporary = any(s in text for s in ("429", "RESOURCE_EXHAUSTED", "500", "502", "503", "504",
                                                "UNAVAILABLE", "DEADLINE", "onnection", "imed out",
                                                "10053", "10054", "Disconnected"))
            if not temporary or attempt == retries:
                raise
            time.sleep(min(60, 8 * (attempt + 1)))


def generate_json(prompt: str, schema: dict, system: str = "", temperature: float = 0.1):
    """Ask for JSON that matches `schema` (an OpenAPI-style dict). Returns the parsed object."""
    cached, f = _cache_get("json", [MODEL, system, prompt, schema, temperature])
    if cached is not None:
        return cached
    from google.genai import types
    config = types.GenerateContentConfig(system_instruction=system or None, temperature=temperature,
                                         response_mime_type="application/json", response_schema=schema)
    r = _retry(lambda: client().models.generate_content(model=MODEL, contents=prompt, config=config))
    value = json.loads(r.text)
    _cache_put(f, value)
    return value


def generate_text(prompt: str, system: str = "", temperature: float = 0.2) -> str:
    cached, f = _cache_get("text", [MODEL, system, prompt, temperature])
    if cached is not None:
        return cached
    from google.genai import types
    config = types.GenerateContentConfig(system_instruction=system or None, temperature=temperature)
    r = _retry(lambda: client().models.generate_content(model=MODEL, contents=prompt, config=config))
    value = (r.text or "").strip()
    _cache_put(f, value)
    return value


def embed(texts: list[str], dims: int = 256) -> list[list[float]]:
    """Embeddings for clustering, batched 100 at a time, cached per text."""
    from google.genai import types
    out: list[list[float] | None] = [None] * len(texts)
    todo = []
    for i, t in enumerate(texts):
        cached, f = _cache_get("embed", [EMBED_MODEL, dims, t])
        if cached is not None:
            out[i] = cached
        else:
            todo.append((i, t, f))
    for start in range(0, len(todo), 100):
        batch = todo[start:start + 100]
        r = _retry(lambda: client().models.embed_content(
            model=EMBED_MODEL, contents=[t for _, t, _ in batch],
            config=types.EmbedContentConfig(task_type="CLUSTERING", output_dimensionality=dims)))
        for (i, _, f), e in zip(batch, r.embeddings):
            out[i] = list(e.values)
            _cache_put(f, out[i])
    return out  # type: ignore[return-value]
