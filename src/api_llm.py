"""Unified Claude / GPT / Gemini text interface with an on-disk response cache.

Keys are read from the project's .env file or the environment (STUDY_ANTHROPIC_API_KEY,
STUDY_OPENAI_API_KEY, STUDY_GOOGLE_API_KEY; unprefixed names also work); model IDs come from config/models.json. Every response is
cached in data/api_cache.sqlite keyed by (model, system, user, tag), so re-runs never pay twice.
No sampling parameters are sent to any provider (Claude rejects them), so all three run at
their default sampling; reasoning effort is set to the lowest level each provider allows.
"""
import hashlib
import json
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.load(open(ROOT / "config/models.json"))
_DB = ROOT / "data/api_cache.sqlite"
_lock = threading.Lock()


def load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _key(name):
    """Project keys may be stored as STUDY_<NAME> in .env; those take precedence over ambient ones."""
    return os.environ.get(f"STUDY_{name}") or os.environ.get(name)


def _db():
    _DB.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(_DB, check_same_thread=False, timeout=120)
    con.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, model TEXT, out TEXT, meta TEXT)")
    return con


class APIModel:
    def __init__(self, key):
        load_env()
        self.key = key
        self.provider, self.model = CONFIG[key]["provider"], CONFIG[key]["model"]
        self.workers = CONFIG[key].get("workers", 8)
        self.con = _db()
        if self.provider == "anthropic":
            import anthropic
            # explicit base_url: the shell may carry ANTHROPIC_BASE_URL for an unrelated proxy
            self.client = anthropic.Anthropic(api_key=_key("ANTHROPIC_API_KEY"), base_url="https://api.anthropic.com", max_retries=6)
        elif self.provider == "openai":
            import openai
            self.client = openai.OpenAI(api_key=_key("OPENAI_API_KEY"), base_url="https://api.openai.com/v1", max_retries=6)
        elif self.provider == "google":
            from google import genai
            self.client = genai.Client(api_key=_key("GEMINI_API_KEY") or _key("GOOGLE_API_KEY"))
        self._reasoning_ok = True

    # ---- provider calls -----------------------------------------------------------
    def _anthropic(self, system, user, max_tokens):
        import anthropic
        r = self.client.beta.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        text = "".join(b.text for b in r.content if b.type == "text")
        return text, {"stop": r.stop_reason, "served_by": r.model,
                      "in": r.usage.input_tokens, "out": r.usage.output_tokens}

    def _openai(self, system, user, max_tokens):
        import openai
        kw = dict(model=self.model, instructions=system, input=user, max_output_tokens=max_tokens)
        if self._reasoning_ok:
            try:
                r = self.client.responses.create(reasoning={"effort": "low"}, **kw)
            except openai.BadRequestError as e:
                if "reasoning" not in str(e).lower():
                    raise
                self._reasoning_ok = False
                r = self.client.responses.create(**kw)
        else:
            r = self.client.responses.create(**kw)
        u = r.usage
        return r.output_text, {"stop": r.status, "in": u.input_tokens if u else None, "out": u.output_tokens if u else None}

    def _google(self, system, user, max_tokens):
        from google.genai import types, errors
        cfg = dict(system_instruction=system, max_output_tokens=max_tokens)
        if self._reasoning_ok:
            try:
                r = self.client.models.generate_content(
                    model=self.model, contents=user,
                    config=types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level="low"), **cfg))
            except (errors.ClientError, TypeError, ValueError) as e:
                if "think" not in str(e).lower():
                    raise
                self._reasoning_ok = False
                r = self.client.models.generate_content(model=self.model, contents=user, config=types.GenerateContentConfig(**cfg))
        else:
            r = self.client.models.generate_content(model=self.model, contents=user, config=types.GenerateContentConfig(**cfg))
        um = r.usage_metadata
        fr = r.candidates[0].finish_reason if r.candidates else None
        return (r.text or ""), {"stop": str(fr), "in": um.prompt_token_count if um else None,
                                "out": um.candidates_token_count if um else None}

    # ---- public -------------------------------------------------------------------
    def chat(self, system, user, max_tokens=4000, tag=""):
        k = hashlib.sha256(json.dumps([self.model, system, user, max_tokens, tag]).encode()).hexdigest()
        with _lock:
            row = self.con.execute("SELECT out FROM cache WHERE k=?", (k,)).fetchone()
        if row:
            return row[0]
        fn = {"anthropic": self._anthropic, "openai": self._openai, "google": self._google}[self.provider]
        for attempt in range(6):
            try:
                out, meta = fn(system, user, max_tokens)
                break
            except Exception as e:  # SDK retries handle 429/5xx; this covers transient non-SDK failures
                status = getattr(e, "status_code", None) or getattr(e, "code", None)
                if attempt == 5 or (isinstance(status, int) and 400 <= status < 500 and status != 429):
                    raise
                time.sleep(min(60, 2 ** attempt * 3))
        with _lock:
            self.con.execute("INSERT OR REPLACE INTO cache VALUES (?,?,?,?)", (k, self.model, out, json.dumps(meta)))
            self.con.commit()
        return out

    def map(self, jobs, max_tokens=4000, tag=""):
        """jobs: list of (system, user). Returns outputs in order (None on hard failure)."""
        def run(j):
            try:
                return self.chat(j[0], j[1], max_tokens, tag)
            except Exception as e:
                print(f"[{self.key}] failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
                return None
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(run, jobs))


def usage_summary():
    con = _db()
    rows = con.execute("SELECT model, meta FROM cache").fetchall()
    agg = {}
    for m, meta in rows:
        d = json.loads(meta)
        a = agg.setdefault(m, {"calls": 0, "in": 0, "out": 0})
        a["calls"] += 1
        a["in"] += d.get("in") or 0
        a["out"] += d.get("out") or 0
    return agg


if __name__ == "__main__":
    # smoke test: python src/api_llm.py claude gpt gemini
    import sys
    for key in sys.argv[1:]:
        m = APIModel(key)
        print(key, m.model, "->", repr(m.chat("Reply with exactly one word.", "Say OK.", 2000, tag="smoke")[:80]))
