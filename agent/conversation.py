"""Conversation manager: dynamic requirement gathering.

Not a fixed questionnaire: slots are extracted from whatever the user
volunteers, and the next question is chosen from what is still missing for
the current classification — so two different reports get different
conversations, answered questions are never re-asked, and vague claims
("slow", "incorrect", "improve") are challenged for quantification before
the agent acts.
"""
import re

SLOT_QUESTIONS = {
    "actual": ("What exactly happens — what do you see, and where?",
               ["The numbers are lower than our manual total",
                "It fails every time I try"]),
    "expected": ("What should happen instead (expected behaviour)?",
                 ["It should match the payments we collected today",
                  "It should work like it did before"]),
    "scope": ("Who is affected — just you, your team, or everyone?",
              ["The whole collections team", "All agents", "Only me"]),
    "since_when": ("Since when has this been happening?",
                   ["Since this morning", "Since yesterday", "For the last week"]),
    "impact": ("What is the business impact if this stays unresolved?",
               ["Month-end reconciliation is blocked",
                "Agents cannot finish their call lists"]),
    "problem": ("What is the underlying problem you are trying to solve — "
                "not the solution, the pain?",
                ["Agents spend ~90 seconds writing summaries after every call",
                 "Audits need data we cannot extract today"]),
    "users": ("Who exactly would use this, and how many of them?",
              ["All 40 collections agents", "Ops managers, about 6 people"]),
    "success_metric": ("How will we know it worked — what number should move, "
                       "and by how much?",
                       ["Wrap-up time from 90s to under 30s per call",
                        "Audit prep from 2 days to 1 hour"]),
}

REQUIRED = {
    "bug": ["actual", "scope", "since_when", "impact"],
    "config_operational": ["actual", "scope"],
    "feature": ["problem", "users", "impact", "success_metric"],
    "enhancement": ["problem", "users", "impact"],
    "duplicate": [],
}
# Minimum to act (success_metric may be refined in PRD review).
SUFFICIENT = {
    "bug": ["actual", "scope", "impact"],
    "config_operational": ["actual"],
    "feature": ["problem", "users", "impact"],
    "enhancement": ["problem", "users"],
    "duplicate": [],
}

VAGUE = re.compile(r"\b(slow|incorrect|wrong|not working|improve|better|"
                   r"productivity|issue|problem)\b", re.I)


def _find(pattern, text):
    match = re.search(pattern, text, re.I)
    return match.group(0) if match else None


def extract_slots(text, cls, existing=None):
    """Pull slot values out of a user message; never overwrite known slots."""
    slots = dict(existing or {})
    low = text.lower()

    def set_if_missing(key, value):
        if value and not slots.get(key):
            slots[key] = value.strip()

    if cls in ("bug", "config_operational"):
        set_if_missing("actual", text if len(text) > 15 else None)
        set_if_missing("expected", _find(
            r"[^.]*\b(should|expected|supposed to)\b[^.]*", text))
    else:
        set_if_missing("problem", text if len(text) > 20 else None)

    set_if_missing("scope", _find(
        r"\b(whole|entire|all|every)\s+(team|agents?|users?|collections team)\b|"
        r"\bonly me\b|\bjust me\b|\bmy team\b|\ball agents\b|"
        r"\beveryone\b|\beverybody\b|\ball of us\b|"
        r"\b(collections|ops|operations|support) team\b|"
        r"\bteam (is|are) affected\b|\ball users\b", text))
    set_if_missing("users", _find(
        r"\b(all|about|around)?\s*\d*\s*(collections\s+)?(agents|ops managers|"
        r"managers|team leads|users)\b", text))
    set_if_missing("since_when", _find(
        r"since\s+(this morning|yesterday|last week|monday|today|[\w ]+?)(?:\.|,|$)",
        text) or _find(r"\b(this morning|yesterday|last week)\b", text))
    set_if_missing("impact", _find(
        r"[^.]*\b(blocked|blocking|cannot|can't|losing|reconciliation|audit|"
        r"month-end|revenue|compliance risk|wasting|spend|spends|minutes|hours|"
        r"seconds per)\b[^.]*", text))
    set_if_missing("success_metric", _find(
        r"[^.]*\b(from\s+[\d\w ]+\s+to\s+[\d\w ]+|reduce|increase|under \d+|"
        r"\d+\s*%|\d+\s*(seconds|minutes|hours))\b[^.]*", text))
    if re.search(r"\b(whole|entire|all)\b", low) and cls in ("feature", "enhancement"):
        set_if_missing("users", _find(r"[^.]*\b(all|whole|entire)\b[^.]*", text))
    return slots


def missing_slots(cls, slots):
    return [s for s in REQUIRED.get(cls, []) if not slots.get(s)]


def is_sufficient(cls, slots):
    return all(slots.get(s) for s in SUFFICIENT.get(cls, []))


def next_question(cls, slots, last_text=""):
    """Choose the next question dynamically; challenge vagueness first."""
    missing = missing_slots(cls, slots)
    if not missing:
        return None, []
    # Challenge vague claims before anything else, once.
    if VAGUE.search(last_text or "") and not slots.get("quantified"):
        slot = missing[0]
        question, suggestions = SLOT_QUESTIONS[slot]
        return ("Before I act on that — vague reports lead to wrong fixes. "
                + question), suggestions
    slot = missing[0]
    question, suggestions = SLOT_QUESTIONS[slot]
    known = [k for k in REQUIRED.get(cls, []) if slots.get(k)]
    prefix = ""
    if known:
        prefix = "Noted (%s). " % ", ".join(
            "%s: %s" % (k.replace("_", " "), str(slots[k])[:60]) for k in known)
    return prefix + question, suggestions
