"""Provider layer: API calls, retries, model fallback, caching and error classification.

Nothing in this file depends on Streamlit, so it can be tested on its own.
"""
import logging
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("llm_compare")

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and concisely."
REQUEST_TIMEOUT = 40      # seconds allowed for a single API call
PROVIDER_DEADLINE = 75    # max seconds spent on one provider, retries included
MAX_RETRIES = 2           # retries per model for temporary errors
BACKOFF_BASE = 1.5        # seconds, doubles on every retry
CACHE_TTL = 600           # seconds a successful answer is reused


# ---------------------------------------------------------------- errors
class EmptyResponse(Exception):
    """The API call worked but no text came back."""


ERROR_INFO = {
    "auth": ("API key problem",
             "The provider rejected the API key. Check that the key is correct, active, "
             "and has no extra spaces or quotes."),
    "rate_limit": ("Rate limit reached",
                   "The free quota or rate limit of this provider is used up for now. "
                   "Wait a minute and retry."),
    "overloaded": ("Provider is busy",
                   "The provider is overloaded at the moment. Retry in a few seconds."),
    "network": ("Connection problem",
                "The request timed out or the provider could not be reached. "
                "Check your internet connection and retry."),
    "model_not_found": ("Model unavailable",
                        "None of the tried models is available for this key. "
                        "The provider may have retired them."),
    "empty": ("Empty response",
              "The model returned no text. It may have been blocked by a safety filter. "
              "Try rephrasing the prompt."),
    "bad_request": ("Request rejected",
                    "The provider rejected the request. Try a shorter or simpler prompt."),
    "unknown": ("Something went wrong",
                "An unexpected error occurred. Open the technical details for more information."),
}
RETRYABLE = {"rate_limit", "overloaded", "network"}
PRIORITY = ["auth", "rate_limit", "overloaded", "network", "bad_request",
            "model_not_found", "empty", "unknown"]  # most useful error to show first


def classify(exc):
    """Map any SDK exception to one of our error kinds."""
    if isinstance(exc, EmptyResponse):
        return "empty"

    status = getattr(exc, "status_code", None)
    if status is None:
        code = getattr(exc, "code", None)
        status = code if isinstance(code, int) else None
    text = f"{type(exc).__name__} {exc}".lower()

    if status in (401, 403) or any(k in text for k in (
            "api key not valid", "invalid api key", "incorrect api key", "invalid_api_key",
            "unauthorized", "authentication", "permission denied")):
        return "auth"
    if status is None and any(k in text for k in ("timeout", "timed out", "connection", "network", "dns")):
        return "network"
    if status == 404 or any(k in text for k in (
            "not found", "does not exist", "no longer available", "decommissioned", "no endpoints")):
        return "model_not_found"
    if status == 429 or any(k in text for k in (
            "rate limit", "rate_limit", "quota", "resource_exhausted", "too many requests")):
        return "rate_limit"
    if status in (408, 500, 502, 503, 504, 529) or any(k in text for k in (
            "unavailable", "overloaded", "high demand", "temporarily")):
        return "overloaded"
    if status in (400, 422):
        return "bad_request"
    return "unknown"


# ---------------------------------------------------------------- result
@dataclass
class Result:
    name: str
    model: Optional[str] = None
    text: Optional[str] = None
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    attempts: int = 0
    cached: bool = False
    error_kind: Optional[str] = None
    detail: Optional[str] = None  # technical information for the details panel

    @property
    def ok(self):
        return self.error_kind is None

    @property
    def error_title(self):
        return ERROR_INFO.get(self.error_kind, ERROR_INFO["unknown"])[0]

    @property
    def error_message(self):
        return ERROR_INFO.get(self.error_kind, ERROR_INFO["unknown"])[1]


def call_with_fallback(name, candidates, call):
    """Try each candidate model in turn. Retry temporary errors with exponential backoff.

    `call(model)` must return (text, tokens_in, tokens_out).
    """
    start = time.perf_counter()
    failures = []  # (kind, line)
    attempts = 0

    for model in candidates:
        for retry in range(MAX_RETRIES + 1):
            if time.perf_counter() - start > PROVIDER_DEADLINE:
                failures.append(("network", f"{model}: provider deadline of {PROVIDER_DEADLINE}s exceeded"))
                break
            attempts += 1
            try:
                text, tin, tout = call(model)
                if not text or not str(text).strip():
                    raise EmptyResponse("empty text in response")
                return Result(name=name, model=model, text=text, tokens_in=tin, tokens_out=tout,
                              seconds=time.perf_counter() - start, attempts=attempts)
            except Exception as exc:
                kind = classify(exc)
                line = f"{model} -> {kind}: {type(exc).__name__}: {str(exc)[:220]}"
                log.warning("[%s] %s", name, line)
                failures.append((kind, line))

                if kind == "auth":  # every model will fail the same way
                    return _failure(name, failures, start, attempts)
                if kind in RETRYABLE and retry < MAX_RETRIES:
                    time.sleep(BACKOFF_BASE * (2 ** retry) + random.uniform(0, 0.4))
                    continue
                break  # give up on this model, try the next one

    return _failure(name, failures, start, attempts)


def _failure(name, failures, start, attempts):
    kinds = [k for k, _ in failures] or ["unknown"]
    best = min(kinds, key=lambda k: PRIORITY.index(k) if k in PRIORITY else len(PRIORITY))
    return Result(name=name, seconds=time.perf_counter() - start, attempts=attempts,
                  error_kind=best, detail="\n".join(line for _, line in failures) or "No details available.")


# ---------------------------------------------------------------- discovery
_discovery = {}


def _discover(key, fn, ttl=1800):
    """Ask the provider which models exist. Cached, and never raises."""
    hit = _discovery.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    try:
        value = fn()
    except Exception as exc:
        log.warning("Model discovery failed for %s: %s", key, str(exc)[:160])
        return []
    if value:
        _discovery[key] = (time.time(), value)
    return value or []


def _env_first(var, models):
    chosen = os.getenv(var)
    return ([chosen] if chosen else []) + [m for m in models if m != chosen]


# ---------------------------------------------------------------- providers
def _oa_client(key_env, base_url=None):
    from openai import OpenAI

    return OpenAI(api_key=os.getenv(key_env), base_url=base_url,
                  timeout=REQUEST_TIMEOUT, max_retries=0)  # we handle retries ourselves


def _chat(client, model, messages):
    r = client.chat.completions.create(model=model, messages=messages)
    text = r.choices[0].message.content if r.choices else None
    u = getattr(r, "usage", None)
    return text, getattr(u, "prompt_tokens", 0) or 0, getattr(u, "completion_tokens", 0) or 0


# ChatGPT
def _openai_candidates():
    return _env_first("OPENAI_MODEL", ["gpt-4o-mini", "gpt-4.1-mini"])


def _openai_call(model, prompt):
    return _chat(_oa_client("OPENAI_API_KEY"), model,
                 [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])


# Claude
def _claude_candidates():
    return _env_first("ANTHROPIC_MODEL", ["claude-sonnet-5-5", "claude-haiku-5-5"])


def _claude_call(model, prompt):
    import anthropic

    client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"),
                                 timeout=REQUEST_TIMEOUT, max_retries=0)
    r = client.messages.create(model=model, max_tokens=1500, system=SYSTEM_PROMPT,
                               messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
    return text, r.usage.input_tokens, r.usage.output_tokens


# Gemini
def _gemini_client():
    from google import genai
    from google.genai import types

    return genai.Client(api_key=os.getenv("GEMINI_API_KEY"),
                        http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT * 1000))


def _gemini_list():
    skip = ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "veo", "imagen", "native")
    names = []
    client = _gemini_client()  # keep a reference, otherwise the client is closed too early
    for m in client.models.list():
        if "generateContent" in (getattr(m, "supported_actions", None) or []):
            names.append(m.name.replace("models/", ""))
    flash = [m for m in names if "flash" in m and not any(k in m for k in skip)]
    return sorted(flash, key=lambda m: ("preview" in m or "exp" in m, "lite" not in m, m))  # stable + light first


def _gemini_candidates():
    return _env_first("GEMINI_MODEL", _discover("gemini", _gemini_list) or ["gemini-3.5-flash-lite"])


def _gemini_call(model, prompt):
    from google.genai import types

    client = _gemini_client()  # keep a reference, otherwise the client is closed before the request is sent
    r = client.models.generate_content(
        model=model, contents=prompt,
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT))
    u = r.usage_metadata
    return r.text, getattr(u, "prompt_token_count", 0) or 0, getattr(u, "candidates_token_count", 0) or 0


# Groq
GROQ_PREFERRED = ["llama-3.3-70b-versatile", "meta-llama/llama-4-maverick-17b-128e-instruct",
                  "meta-llama/llama-4-scout-17b-16e-instruct", "openai/gpt-oss-120b",
                  "openai/gpt-oss-20b", "qwen/qwen3-32b", "llama-3.1-8b-instant"]
GROQ_SKIP = ("whisper", "guard", "tts", "orpheus", "playai", "embed", "safeguard", "allam")
GROQ_URL = "https://api.groq.com/openai/v1"


def _groq_list():
    available = [m.id for m in _oa_client("GROQ_API_KEY", GROQ_URL).models.list().data]
    ordered = [m for m in GROQ_PREFERRED if m in available]
    return ordered + [m for m in available if m not in ordered and not any(k in m.lower() for k in GROQ_SKIP)]


def _groq_candidates():
    return _env_first("GROQ_MODEL", _discover("groq", _groq_list) or ["openai/gpt-oss-120b"])


def _groq_call(model, prompt):
    return _chat(_oa_client("GROQ_API_KEY", GROQ_URL), model,
                 [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}])


# OpenRouter (free models only)
OPENROUTER_URL = "https://openrouter.ai/api/v1"


def _openrouter_list():
    ids = [m.id for m in _oa_client("OPENROUTER_API_KEY", OPENROUTER_URL).models.list().data
           if m.id.endswith(":free")]
    prefer = ("llama", "gemma", "qwen", "deepseek", "mistral")
    return sorted(ids, key=lambda i: next((n for n, k in enumerate(prefer) if k in i.lower()), len(prefer)))


def _openrouter_candidates():
    return _env_first("OPENROUTER_MODEL", _discover("openrouter", _openrouter_list))


def _openrouter_call(model, prompt):
    # Some free models reject a separate system role, so the instruction goes into the user message.
    return _chat(_oa_client("OPENROUTER_API_KEY", OPENROUTER_URL), model,
                 [{"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{prompt}"}])


@dataclass(frozen=True)
class Provider:
    name: str
    env_key: str
    candidates: Callable
    call: Callable
    max_models: int = 3


PROVIDERS = {p.name: p for p in [
    Provider("ChatGPT", "OPENAI_API_KEY", _openai_candidates, _openai_call, 2),
    Provider("Claude", "ANTHROPIC_API_KEY", _claude_candidates, _claude_call, 2),
    Provider("Gemini", "GEMINI_API_KEY", _gemini_candidates, _gemini_call, 3),
    Provider("Groq", "GROQ_API_KEY", _groq_candidates, _groq_call, 3),
    Provider("OpenRouter", "OPENROUTER_API_KEY", _openrouter_candidates, _openrouter_call, 4),
]}


def active_providers():
    return [name for name, p in PROVIDERS.items() if os.getenv(p.env_key)]


# ---------------------------------------------------------------- cache + runner
_cache = {}


def _cache_get(name, prompt):
    hit = _cache.get((name, prompt))
    if hit and time.time() - hit[0] < CACHE_TTL:
        r = hit[1]
        return Result(name=r.name, model=r.model, text=r.text, tokens_in=r.tokens_in,
                      tokens_out=r.tokens_out, seconds=0.0, attempts=0, cached=True)
    return None


def run_provider(name, prompt, use_cache=True):
    if use_cache:
        cached = _cache_get(name, prompt)
        if cached:
            return cached
    provider = PROVIDERS[name]
    if not os.getenv(provider.env_key):
        return Result(name=name, error_kind="auth", detail=f"{provider.env_key} is not set.")

    try:
        candidates = provider.candidates()[:provider.max_models]
    except Exception as exc:  # discovery must never crash the app
        candidates = []
        log.warning("[%s] could not build the model list: %s", name, exc)
    if not candidates:
        return Result(name=name, error_kind="model_not_found", detail="No models were found for this key.")

    result = call_with_fallback(name, candidates, lambda model: provider.call(model, prompt))
    if result.ok:
        _cache[(name, prompt)] = (time.time(), result)
    return result


def run_all(prompt, names, overall_timeout=PROVIDER_DEADLINE + 15):
    """Run all providers in parallel. A slow or broken provider never blocks the others."""
    pool = ThreadPoolExecutor(max_workers=max(1, len(names)))
    futures = {n: pool.submit(run_provider, n, prompt) for n in names}
    deadline = time.time() + overall_timeout
    results = []
    for name, fut in futures.items():
        try:
            results.append(fut.result(timeout=max(0.1, deadline - time.time())))
        except Exception as exc:
            results.append(Result(name=name, error_kind="network",
                                  detail=f"Gave up waiting for {name}: {type(exc).__name__}"))
    pool.shutdown(wait=False, cancel_futures=True)
    return results


def summary_hint(results):
    """One sentence for the case where every provider failed."""
    if not results or any(r.ok for r in results):
        return None
    kinds = [r.error_kind for r in results]
    top = max(set(kinds), key=lambda k: (kinds.count(k), -PRIORITY.index(k)))
    hints = {
        "rate_limit": "Every provider has hit its rate limit. Free tiers reset over time, so wait a minute and try again.",
        "overloaded": "The providers are busy right now. Try again in a few seconds.",
        "network": "No provider could be reached. Check your internet connection.",
        "auth": "The API keys were rejected. Check the keys in your .env file or Secrets.",
    }
    return hints.get(top, "All providers failed. Open the technical details on each card to see why.")
