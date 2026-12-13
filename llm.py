"""One small helper to call the LLM. Every other file uses ask().

Providers, all free:
  1. Groq (if GROQ_API_KEY is set). A key on Groq's free plan has no card attached, so it can't be billed.
  2. OpenRouter free models (ids ending in ":free"), used when Groq isn't set up or is rate limited.
"""
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

load_dotenv()

# ---------- OpenRouter (free models only) ----------
openrouter = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.getenv("OPENROUTER_API_KEY") or "missing")
OR_MODEL = os.getenv("OPENROUTER_MODEL", "google/gemma-4-31b-it:free")
# If that model is busy, OpenRouter tries these instead (all free). Comma-separated in .env.
OR_FALLBACKS = [m.strip() for m in os.getenv(
    "FALLBACK_MODELS", "nvidia/nemotron-3.5-super-vl:free,nvidia/nemotron-3-ultra-550b-a55b:free"
).split(",") if m.strip()]

# ---------- Groq (free plan) ----------
GROQ_KEY = os.getenv("GROQ_API_KEY")
groq = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=GROQ_KEY) if GROQ_KEY else None
GROQ_MODEL = os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b")

# The models the rest of the project uses.
AGENT_MODEL = GROQ_MODEL if groq else os.getenv("AGENT_MODEL", OR_MODEL)
EVAL_MODEL = os.getenv("EVAL_MODEL", AGENT_MODEL)  # ideally a different, stronger model to grade the agent

MIN_GAP = float(os.getenv("MIN_GAP_SECONDS", "2.1" if groq else "3.2"))  # stay under per-minute limits
_last_call = [0.0]
_groq_off_until = [0.0]  # after Groq's daily limit, skip it for a while and use OpenRouter


def _clean(resp):
    text = resp.choices[0].message.content or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()  # drop reasoning, if any
    return text, (resp.usage.total_tokens if resp.usage else 0)


def _call_groq(prompt, max_tokens, model):
    if model.endswith(":free"):  # an OpenRouter id was passed: use the Groq default instead
        model = GROQ_MODEL
    return groq.chat.completions.create(
        model=model, max_tokens=max_tokens, temperature=0,
        messages=[{"role": "user", "content": prompt}],
    )


def _call_openrouter(prompt, max_tokens, model):
    if not model.endswith(":free"):  # a Groq id was passed (Groq fallback): use the OpenRouter default
        model = OR_MODEL
    models = [model] + [m for m in OR_FALLBACKS if m != model]
    for m in models:
        if not m.endswith(":free"):  # demo project: never call a paid model
            raise ValueError(f"Model '{m}' is not free. Use a model id ending in ':free'.")
    return openrouter.chat.completions.create(
        model=model, max_tokens=max_tokens, temperature=0,
        messages=[{"role": "user", "content": prompt}],
        extra_body={
            "models": models,  # OpenRouter falls back down this list if one is busy
            "reasoning": {"enabled": False},  # reasoning models would spend max_tokens thinking
        },
    )


def ask(prompt, max_tokens=1200, model=None):
    """Send one prompt, get back (text, tokens_used). Temperature 0 so runs are comparable."""
    model = model or AGENT_MODEL
    last_error = ""
    for attempt in range(5):
        wait = MIN_GAP - (time.time() - _last_call[0])
        if wait > 0:
            time.sleep(wait)
        _last_call[0] = time.time()
        use_groq = groq is not None and time.time() >= _groq_off_until[0]
        try:
            resp = _call_groq(prompt, max_tokens, model) if use_groq else _call_openrouter(prompt, max_tokens, model)
            return _clean(resp)
        except RateLimitError as e:
            last_error = str(e)
            daily = "per-day" in last_error or "per day" in last_error or "(TPD)" in last_error or "(RPD)" in last_error
            if use_groq and daily:
                _groq_off_until[0] = time.time() + 3600  # Groq used up for today: switch to OpenRouter
                continue
            if not use_groq and "per-day" in last_error:
                raise RuntimeError(
                    "Daily free limit used up"
                    + (" on Groq and OpenRouter" if groq else " on OpenRouter (50 requests)")
                    + ". It resets at midnight UTC."
                ) from None
            time.sleep(5 * (attempt + 1))  # per-minute limit: back off and retry
    raise RuntimeError(f"Rate limited too many times; wait a minute and try again. Last error: {last_error[:200]}")
