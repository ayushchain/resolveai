"""OfflineBrain classifier: transparent rule/reasoning engine.

Scores each class from weighted signals in the text, consults the
business-rules registry and duplicate detection, and applies adjustments
learned from human feedback (when a human corrects a classification, the
distinctive tokens of that text gain weight toward the correct class).
Every classification carries a human-readable explanation listing the
signals that fired — no black box.
"""
import re
from collections import defaultdict

from . import knowledge

SIGNALS = {
    "bug": [
        (r"\b(not working|broken|error|fails?|failing|crash|incorrect|wrong|"
         r"mismatch|not matching|not allowing|blocked|stuck|down)\b", 2.0),
        (r"\b(please fix|fix this|bug)\b", 2.0),
        (r"\b(showing|shows) (incorrect|wrong)\b", 2.5),
        (r"\b(not receiving|not getting|missing)\b", 1.5),
        (r"\b(slow|sluggish|lagging)\b", 1.0),
    ],
    "feature": [
        (r"\b(we need|need an option|need a|add|introduce|build|create|"
         r"option to|feature)\b", 2.0),
        (r"\b(download|export)\b", 1.5),
        (r"\b(improve|improvement)\b", 1.0),
    ],
    "enhancement": [
        (r"\b(improve|better|faster|enhance|upgrade|optimise|optimize)\b", 1.5),
        (r"\b(existing|current)\b", 0.5),
    ],
    "config_operational": [
        (r"\b(config|configuration|setting|permission|access)\b", 1.5),
        (r"\b(template|window|schedule|timing)\b", 1.5),
        (r"\b(approval|pending approval|not approved)\b", 1.5),
        (r"\b(after \d|before \d|7 pm|19:00)\b", 1.0),
    ],
}


def _feedback_adjustments(store):
    """token -> {class: weight} learned from human corrections."""
    adj = defaultdict(lambda: defaultdict(float))
    if store is None:
        return adj
    for fb in store.feedback():
        for tok in set(knowledge.tokens(fb["text"])):
            adj[tok][fb["correct_class"]] += 1.2
            adj[tok][fb["wrong_class"]] -= 0.8
    return adj


def classify(text, store=None, extra_docs=None, use_duplicates=True):
    low = text.lower()
    scores = defaultdict(float)
    fired = defaultdict(list)
    for cls, patterns in SIGNALS.items():
        for pattern, weight in patterns:
            match = re.search(pattern, low)
            if match:
                scores[cls] += weight
                fired[cls].append("'%s' (+%.1f)" % (match.group(0), weight))

    # Feedback learning.
    adjustments = _feedback_adjustments(store)
    for tok in set(knowledge.tokens(text)):
        for cls, weight in adjustments.get(tok, {}).items():
            scores[cls] += weight
            if weight > 0:
                fired[cls].append("learned from human feedback: '%s' (+%.1f)"
                                  % (tok, weight))

    # Business rules: a request that collides with an intentional rule is
    # likely config/compliance, not a defect.
    rules = knowledge.relevant_rules(text)
    rule_note = ""
    if any(r["id"] == "BR-1" for r in rules) and re.search(r"call|dialer", low):
        scores["config_operational"] += 1.0
        fired["config_operational"].append(
            "matches BR-1 calling-window rule (+1.0)")
        rule_note = (" Note: BR-1 (calling-window compliance) may explain this; "
                     "investigation will confirm before any fix is attempted.")

    # Duplicate detection.
    duplicates = knowledge.find_duplicates(text, extra_docs) if use_duplicates else []
    if duplicates and duplicates[0]["similarity"] >= 0.62:
        scores["duplicate"] = 3.0 + duplicates[0]["similarity"]
        fired["duplicate"].append(
            "similarity %.2f with %s '%s'" % (duplicates[0]["similarity"],
                                              duplicates[0]["id"],
                                              duplicates[0]["title"]))

    if not scores:
        scores["bug"] = 0.5
        fired["bug"].append("no strong signal; defaulting to bug for triage")

    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    best, best_score = ranked[0]
    total = sum(max(s, 0.0) for _, s in ranked) or 1.0
    confidence = round(min(0.95, 0.45 + 0.5 * (best_score / total)), 2)
    explanation = ("Classified as %s (confidence %.2f). Signals: %s.%s"
                   % (best, confidence, "; ".join(fired[best]) or "none", rule_note))
    if len(ranked) > 1 and ranked[1][1] > 0:
        explanation += " Runner-up: %s (score %.1f)." % (ranked[1][0], ranked[1][1])
    return {"class": best, "confidence": confidence, "explanation": explanation,
            "scores": dict(ranked), "duplicates": duplicates,
            "rules": [r["id"] for r in rules]}
