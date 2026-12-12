"""LLM layer: optional real providers + deterministic offline fallback.

The platform runs end-to-end with NO API key: the built-in OfflineBrain
(rule/reasoning engine over the sandbox domain, in classifier.py and
conversation.py) is the default. If GEMINI_API_KEY or OPENAI_API_KEY is set
(env or .env), the LLM is asked to *propose* a classification; its output
must pass strict schema validation, otherwise it is discarded, audited and
the OfflineBrain result is used. Every call records latency and an
estimated cost (token counts approximated at ~4 chars/token; prices are
configurable estimates, clearly labelled as such).
"""
import json
import os
import time
import urllib.request

CLASSES = ("bug", "feature", "enhancement", "config_operational", "duplicate")

# Rough public list prices (USD per 1M tokens) — estimates for cost
# awareness only, overridable via env. Offline brain costs 0.
PRICES = {
    "gemini": (0.10, 0.40),
    "openai": (0.15, 0.60),
    "mock_broken": (0.0, 0.0),
    "offline": (0.0, 0.0),
}


def load_dotenv(path=".env"):
    if os.path.exists(path):
        for line in open(path):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip())


def active_provider():
    load_dotenv()
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if forced:
        return forced
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "offline"


def _estimate_cost(provider, prompt, completion):
    price_in, price_out = PRICES.get(provider, (0.0, 0.0))
    return (len(prompt) / 4.0) * price_in / 1e6 + \
           (len(completion) / 4.0) * price_out / 1e6


def _call_gemini(prompt):
    key = os.environ["GEMINI_API_KEY"]
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           "%s:generateContent?key=%s" % (model, key))
    body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode()
    req = urllib.request.Request(url, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode())
    return data["candidates"][0]["content"]["parts"][0]["text"]


def _call_openai(prompt):
    key = os.environ["OPENAI_API_KEY"]
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
    }).encode()
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions", data=body,
        headers={"Content-Type": "application/json",
                 "Authorization": "Bearer " + key})
    with urllib.request.urlopen(req, timeout=20) as resp:
        data = json.loads(resp.read().decode())
    return data["choices"][0]["message"]["content"]


def validate_classification(raw):
    """Strict schema check. Returns dict or raises ValueError."""
    if isinstance(raw, str):
        start, end = raw.find("{"), raw.rfind("}")
        if start < 0 or end < 0:
            raise ValueError("no JSON object in LLM output")
        raw = json.loads(raw[start:end + 1])
    if not isinstance(raw, dict):
        raise ValueError("LLM output is not an object")
    cls = raw.get("class")
    if cls not in CLASSES:
        raise ValueError("invalid class %r" % (cls,))
    confidence = raw.get("confidence")
    if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
        raise ValueError("invalid confidence %r" % (confidence,))
    explanation = raw.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("missing explanation")
    return {"class": cls, "confidence": float(confidence),
            "explanation": explanation.strip()}


def propose_classification(store, issue_id, text):
    """Ask the configured LLM (if any) for a classification proposal.

    Returns a validated dict, or None when offline / on any failure.
    Failures are logged + audited; the caller falls back to OfflineBrain.
    """
    provider = active_provider()
    if provider == "offline":
        return None
    prompt = (
        "Classify this internal product/engineering request into exactly one "
        "of: bug, feature, enhancement, config_operational, duplicate. "
        "Reply with ONLY JSON: {\"class\": ..., \"confidence\": 0.0-1.0, "
        "\"explanation\": \"one sentence\"}.\nRequest: " + text)
    started = time.time()
    try:
        if provider == "gemini":
            raw = _call_gemini(prompt)
        elif provider == "openai":
            raw = _call_openai(prompt)
        elif provider == "mock_broken":
            # Deliberately broken provider for guardrail evaluation: returns
            # malformed, schema-invalid output every time.
            raw = "Sure! I think it's probably a BUG?? confidence: very high {oops"
        else:
            raise ValueError("unknown provider %s" % provider)
        result = validate_classification(raw)
        latency = (time.time() - started) * 1000
        store.log_llm_call(provider, "classify", latency,
                           _estimate_cost(provider, prompt, raw), True, "ok")
        return result
    except Exception as exc:  # network, timeout, schema — all degrade safely
        latency = (time.time() - started) * 1000
        store.log_llm_call(provider, "classify", latency, 0.0, False, str(exc))
        if issue_id is not None:
            store.audit(issue_id, "agent", "llm_output_rejected",
                        "provider=%s error=%s" % (provider, exc),
                        "Invalid/unavailable LLM output discarded; "
                        "OfflineBrain classification used instead.")
        return None
