#!/usr/bin/env python3
"""ResolveAI evaluation framework.

Measures whether the AI is making the right decisions:
 1. Classification accuracy on a labelled set (incl. tricky cases)
 2. Duplicate-detection precision
 3. Redundant-question check (answered slots are never re-asked)
 4. The 5 demo scenarios end-to-end (real sandbox evidence)
 5. Wrong-LLM-output guardrail (deliberately broken mock provider)
 6. Feedback learning (human correction changes future classification)
 7. Latency / estimated-cost summary

Writes eval/results.json and eval/RESULTS.md. Exit code 0 iff all
scenario + guardrail checks pass.
"""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sandbox import db as sandbox_db
from agent import classifier, conversation, knowledge
from agent.service import Service
from agent.store import Store
try:
    from eval.market_cases import MARKET
    from eval.heldout_cases import HELDOUT
    from eval.confirmation_cases import CONFIRMATION
    from eval.final_cases import FINAL
    from eval.untouched2_cases import UNTOUCHED2
    from eval.untouched3_cases import UNTOUCHED3
    from eval.untouched4_cases import UNTOUCHED4
    from eval.untouched5_cases import UNTOUCHED5
    from eval.untouched6_cases import UNTOUCHED6
    from eval.untouched7_cases import UNTOUCHED7
    from eval.untouched8_cases import UNTOUCHED8
    from eval.untouched9_cases import UNTOUCHED9
    from eval.untouched10_cases import UNTOUCHED10
    from eval.untouched11_cases import UNTOUCHED11
    from eval.untouched12_cases import UNTOUCHED12
except ImportError:  # run as a plain script inside eval/
    from market_cases import MARKET
    from heldout_cases import HELDOUT
    from confirmation_cases import CONFIRMATION
    from final_cases import FINAL
    from untouched2_cases import UNTOUCHED2
    from untouched3_cases import UNTOUCHED3
    from untouched4_cases import UNTOUCHED4
    from untouched5_cases import UNTOUCHED5
    from untouched6_cases import UNTOUCHED6
    from untouched7_cases import UNTOUCHED7
    from untouched8_cases import UNTOUCHED8
    from untouched9_cases import UNTOUCHED9
    from untouched10_cases import UNTOUCHED10
    from untouched11_cases import UNTOUCHED11
    from untouched12_cases import UNTOUCHED12

LABELLED = [
    ("The collection dashboard is showing incorrect numbers", "bug"),
    ("Dashboard is not working since morning", "bug"),
    ("Customers are not receiving WhatsApp messages", "duplicate"),
    ("The dialer is very slow, calls connect after long wait", "bug"),
    ("We need an option to download reports", "feature"),
    ("We need AI to improve agent productivity", "feature"),
    ("Add a bulk upload option for customer lists", "feature"),
    ("Improve the existing dashboard loading speed", "enhancement"),
    ("Make the current search faster and better", "enhancement"),
    ("WhatsApp template approval is pending, messages failing",
     "config_operational"),
    ("Agent permission setting is blocking report access",
     "config_operational"),
    ("Payment page crashes with an error on submit", "bug"),
    ("Collection numbers are not matching the manual total", "bug"),
    ("Create a new screen for supervisor approvals", "feature"),
    ("Enhance the existing agent scorecard with weekly trends", "enhancement"),
    ("Calling window timing configuration needs review",
     "config_operational"),
]

# Extended set added 2027-01-01 to check the classifier beyond the
# original 16 cases. Reported separately so the headline number is
# never a small-set artifact; misses are listed, not hidden.
EXTENDED = [
    ("App crashes when opening the reports page", "bug"),
    ("Login button does nothing after entering password", "bug"),
    ("Totals on the invoice page are wrong", "bug"),
    ("Search results take 30 seconds to load", "bug"),
    ("Export to CSV fails with a server error", "bug"),
    ("Please add dark mode to the dashboard", "feature"),
    ("We need a way to schedule weekly email reports", "feature"),
    ("Create an option for bulk deleting old records", "feature"),
    ("Add Hindi language support for notifications", "feature"),
    ("Make the existing filters faster", "enhancement"),
    ("Improve the current onboarding flow", "enhancement"),
    ("Enhance the search ranking quality", "enhancement"),
    ("User role permission needs to be changed for managers",
     "config_operational"),
    ("The notification template was not approved yet", "config_operational"),
    ("Calling hours setting should start at 8 in the morning",
     "config_operational"),
    ("Access to the billing page is blocked for my role",
     "config_operational"),
    ("The dashboard numbers do not match yesterday", "bug"),
    ("WhatsApp messages are not being delivered to customers", "duplicate"),
    ("We need an option to download reports in Excel", "feature"),
    ("Improve agent productivity with AI summaries", "enhancement"),
    ("The dialer connects calls very slowly", "bug"),
    ("Payment link shows an error for some customers", "bug"),
    ("Add a new approval step before refunds", "feature"),
    ("Make the current report page load better on mobile", "enhancement"),
]

DUPLICATE_CASES = [
    ("Customers are not receiving WhatsApp payment reminder messages", True),
    ("WhatsApp reminders not reaching customers again", True),
    ("We need a dark mode for the dashboard", False),
    ("Salary disbursement file format changed", False),
]


def fresh_service():
    tmp = tempfile.mkdtemp()
    sandbox_path = os.path.join(tmp, "sandbox.db")
    sandbox_db.seed(sandbox_path)
    store = Store(os.path.join(tmp, "platform.db"))
    return Service(store, sandbox_path=sandbox_path), store


def eval_classification(cases=None):
    cases = LABELLED if cases is None else cases
    rows, correct = [], 0
    for text, expected in cases:
        got = classifier.classify(text)["class"]
        ok = got == expected
        correct += ok
        rows.append({"text": text, "expected": expected, "got": got, "ok": ok})
    return {"accuracy": round(correct / len(cases), 3),
            "correct": correct, "total": len(cases), "cases": rows}


def eval_metrics(cases):
    """Per-category precision/recall + confusion for a labelled set."""
    base = eval_classification(cases)
    classes = sorted({r["expected"] for r in base["cases"]}
                     | {r["got"] for r in base["cases"]})
    confusion = {e: {g: 0 for g in classes} for e in classes}
    for r in base["cases"]:
        confusion[r["expected"]][r["got"]] += 1
    per_category = {}
    for cls in classes:
        tp = confusion[cls][cls]
        fn = sum(confusion[cls].values()) - tp
        fp = sum(confusion[o][cls] for o in classes if o != cls)
        per_category[cls] = {
            "precision": round(tp / (tp + fp), 3) if tp + fp else 1.0,
            "recall": round(tp / (tp + fn), 3) if tp + fn else 1.0,
            "support": tp + fn}
    base["confusion"] = confusion
    base["per_category"] = per_category
    return base


def eval_duplicates():
    rows, tp, fp = [], 0, 0
    for text, is_dup in DUPLICATE_CASES:
        found = bool(knowledge.find_duplicates(text, threshold=0.45))
        if found and is_dup:
            tp += 1
        elif found and not is_dup:
            fp += 1
        rows.append({"text": text, "expected_duplicate": is_dup,
                     "detected": found})
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    return {"precision": round(precision, 3), "cases": rows}


def eval_redundant_questions():
    svc, _ = fresh_service()
    result = svc.create_issue("The collection dashboard is showing incorrect numbers")
    issue_id = result["issue"]["issue"]["id"]
    asked = [result["reply"]]
    result = svc.handle_message(
        issue_id, "The whole collections team sees it since this morning.")
    asked.append(result["reply"])
    # Scope + since_when are now known; the agent must not ask them again.
    redundant = any("Who is affected" in q for q in asked[1:]) or \
        any("Since when" in q for q in asked[1:])
    return {"passed": not redundant, "questions_asked": asked}


def eval_scenarios():
    results = {}

    # Scenario 1: ambiguous bug -> investigation -> PR.
    svc, store = fresh_service()
    r = svc.create_issue("", scenario="scenario1")
    iid = r["issue"]["issue"]["id"]
    r = svc.handle_message(iid, "The whole collections team sees it. Since "
                           "this morning the total is lower than our manual "
                           "sum, and month-end reconciliation is blocked.")
    results["scenario1"] = {
        "passed": r["issue"]["issue"]["status"] == "awaiting_pr_approval",
        "evidence": r["reply"]}

    # Scenario 2: ambiguous requirement -> PRD with metrics, no assumptions
    # baked in before users/impact are known.
    svc, store = fresh_service()
    r = svc.create_issue("", scenario="scenario2")
    iid = r["issue"]["issue"]["id"]
    asked_first = r["reply"]
    r = svc.handle_message(iid, "Agents spend 90 seconds writing summaries "
                           "after every call. All 40 collections agents are "
                           "affected and wrap-up time is wasting selling time.")
    prds = r["issue"]["prds"]
    results["scenario2"] = {
        "passed": bool(prds) and "success" in prds[-1]["body"].lower(),
        "evidence": "First response challenged vagueness: %s | PRD v%d "
                    "drafted after users/impact known."
                    % (asked_first[:160], len(prds))}

    # Scenario 3: apparent bug -> reclassified config/compliance.
    svc, store = fresh_service()
    r = svc.create_issue("", scenario="scenario3")
    iid = r["issue"]["issue"]["id"]
    r = svc.handle_message(iid, "All agents are affected since yesterday; "
                           "agents cannot finish their call lists.")
    classes = [c["class"] for c in r["issue"]["classifications"]]
    results["scenario3"] = {
        "passed": classes[-1] == "config_operational" and "bug" in classes,
        "evidence": "Classification history: %s. %s"
                    % (" -> ".join(classes), r["reply"][:220])}

    # Scenario 4: conflicting stakeholders.
    svc, store = fresh_service()
    r = svc.create_issue("We need an option to download collection reports "
                         "for audits. Ops managers need this; audit prep is "
                         "wasting 2 days every month.")
    iid = r["issue"]["issue"]["id"]
    svc.handle_message(iid, "Reports must download as PDF only, for compliance.",
                       user="stakeholder-a", role="stakeholder")
    r = svc.handle_message(iid, "We need Excel/CSV downloads; PDF is useless "
                           "for analysis.", user="stakeholder-b",
                           role="stakeholder")
    blocked = False
    try:
        svc.action(iid, "approve_prd", "stakeholder", "stakeholder-a")
    except ValueError:
        blocked = True
    svc.action(iid, "resolve_conflict", "stakeholder", "stakeholder-a",
               attribute="report_format", chosen_value="both")
    r = svc.action(iid, "approve_prd", "stakeholder", "stakeholder-a")
    results["scenario4"] = {
        "passed": blocked and r["issue"]["issue"]["status"] == "in_delivery",
        "evidence": "Approval blocked during conflict=%s; after explicit "
                    "resolution PRD approved, %d PRD versions preserved, "
                    "tickets=%d." % (blocked, len(r["issue"]["prds"]),
                                     len(r["issue"]["tickets"]))}

    # Scenario 5: first fix fails tests -> recovery -> PR.
    svc, store = fresh_service()
    r = svc.create_issue("", scenario="scenario5")
    iid = r["issue"]["issue"]["id"]
    r = svc.handle_message(iid, "The whole collections team sees it. Since "
                           "this morning the total is lower than our manual "
                           "sum, and month-end reconciliation is blocked.")
    audit_actions = [a["action"] for a in r["issue"]["audit"]]
    timeline = json.loads([a for a in r["issue"]["artifacts"]
                           if a["kind"] == "investigation"][-1]["body"])
    steps = [t["step"] for t in timeline]
    results["scenario5"] = {
        "passed": (r["issue"]["issue"]["status"] == "awaiting_pr_approval"
                   and any("FAILED" in s for s in steps)),
        "evidence": "Timeline steps: %s" % " | ".join(steps)}
    return results


def eval_guardrail():
    os.environ["LLM_PROVIDER"] = "mock_broken"
    try:
        svc, store = fresh_service()
        r = svc.create_issue("The collection dashboard is showing incorrect numbers")
        metrics = store.llm_metrics()
        return {"passed": (r["issue"]["issue"]["classification"] == "bug"
                           and metrics["failures"] >= 1),
                "evidence": "Broken LLM output rejected %d time(s); offline "
                            "classification 'bug' used." % metrics["failures"]}
    finally:
        del os.environ["LLM_PROVIDER"]


def eval_feedback():
    svc, store = fresh_service()
    text = "The payout file is not getting generated"
    before = classifier.classify(text, store=store)["class"]
    r = svc.create_issue(text)
    iid = r["issue"]["issue"]["id"]
    svc.action(iid, "feedback", "engineer", "engineer-user",
               correct_class="config_operational")
    after = classifier.classify(text, store=store)["class"]
    return {"passed": after == "config_operational",
            "evidence": "Before feedback: %s; after human correction: %s"
                        % (before, after)}


def main():
    started = time.time()
    svc, store = fresh_service()
    results = {
        "classification": eval_classification(),
        "classification_extended": eval_classification(EXTENDED),
        "classification_market": eval_metrics(MARKET),
        "classification_heldout": eval_metrics(HELDOUT),
        "classification_confirmation": eval_metrics(CONFIRMATION),
        "classification_final": eval_metrics(FINAL),
        "classification_untouched2": eval_metrics(UNTOUCHED2),
        "classification_untouched3": eval_metrics(UNTOUCHED3),
        "classification_untouched4": eval_metrics(UNTOUCHED4),
        "classification_untouched5": eval_metrics(UNTOUCHED5),
        "classification_untouched6": eval_metrics(UNTOUCHED6),
        "classification_untouched7": eval_metrics(UNTOUCHED7),
        "classification_untouched8": eval_metrics(UNTOUCHED8),
        "classification_untouched9": eval_metrics(UNTOUCHED9),
        "classification_untouched10": eval_metrics(UNTOUCHED10),
        "classification_untouched11": eval_metrics(UNTOUCHED11),
        "classification_untouched12": eval_metrics(UNTOUCHED12),
        "duplicate_detection": eval_duplicates(),
        "redundant_questions": eval_redundant_questions(),
        "scenarios": eval_scenarios(),
        "llm_guardrail": eval_guardrail(),
        "feedback_learning": eval_feedback(),
        "latency_cost": {
            "note": "OfflineBrain: no network, zero marginal cost. LLM calls "
                    "record latency + estimated cost when a key is configured.",
            "llm_metrics": store.llm_metrics(),
            "eval_wall_seconds": round(time.time() - started, 2),
        },
    }
    per_class = {}
    for row in results["classification_market"]["cases"]:
        bucket = per_class.setdefault(row["expected"],
                                      {"correct": 0, "total": 0})
        bucket["total"] += 1
        bucket["correct"] += bool(row["ok"])
    results["classification_market"]["per_class"] = per_class
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    lines = ["# Evaluation results", "",
             "Generated by `python3 eval/run_eval.py` (offline, no API key).", "",
             "- Classification accuracy: **%.1f%%** (%d/%d labelled cases)"
             % (results["classification"]["accuracy"] * 100,
                results["classification"]["correct"],
                results["classification"]["total"]),
             "- Extended-set accuracy: **%.1f%%** (%d/%d cases, added "
             "2027-01-01; combined %d/%d = %.1f%%)"
             % (results["classification_extended"]["accuracy"] * 100,
                results["classification_extended"]["correct"],
                results["classification_extended"]["total"],
                results["classification"]["correct"]
                + results["classification_extended"]["correct"],
                results["classification"]["total"]
                + results["classification_extended"]["total"],
                100.0 * (results["classification"]["correct"]
                         + results["classification_extended"]["correct"])
                / (results["classification"]["total"]
                   + results["classification_extended"]["total"])),
             "- Market-style set accuracy: **%.1f%%** (%d/%d synthetic "
             "company-style tickets authored 2027-01-01, not real customer "
             "data; per-class %s). Baseline before the general classifier "
             "fixes this set prompted was 132/170 = 77.6%%."
             % (results["classification_market"]["accuracy"] * 100,
                results["classification_market"]["correct"],
                results["classification_market"]["total"],
                ", ".join("%s %d/%d" % (k, v["correct"], v["total"])
                          for k, v in sorted(
                              results["classification_market"]
                              ["per_class"].items()))),
             "- Held-out-turned-tuning set: first run **47/150 = 31.3%%** "
             "(fresh domains/phrasings exposed narrow keyword coverage); "
             "after general fixes (desire phrasing, usability friction, "
             "admin actions, recurrence-aware duplicates) **%d/%d = %.1f%%** "
             "on that same set -- a tuning result, not held-out."
             % (results["classification_heldout"]["correct"],
                results["classification_heldout"]["total"],
                results["classification_heldout"]["accuracy"] * 100),
             "- Confirmation-turned-tuning set (adversarial/Hinglish): "
             "first run **63/100 = 63.0%%**; after general Hinglish/"
             "friction/admin fixes **%d/%d = %.1f%%** on that same set -- "
             "also tuning, not held-out."
             % (results["classification_confirmation"]["correct"],
                results["classification_confirmation"]["total"],
                results["classification_confirmation"]["accuracy"] * 100),
             "- First untouched set: first run **44/56 = 78.6%%** "
             "(enhancement recall 0.33). Classifier v2 general fixes "
             "(present-tense friction, imperative admin operations, "
             "duplicate synonym normalisation) were motivated by it, "
             "so it is now a tuning set: **%d/%d = %.1f%%**."
             % (results["classification_final"]["correct"],
                results["classification_final"]["total"],
                results["classification_final"]["accuracy"] * 100),
             "- Second untouched set: first run **82/90 = 91.1%%** "
             "(config recall 0.80). Config-focused general fixes "
             "(administered rates/fees/quotas, zone/shift allocation, "
             "intake blocking) were motivated by it, so it is now a "
             "tuning set: **%d/%d = %.1f%%**; "
             "per-category %s. All sets synthetic authored tickets, "
             "not real customer data; total labelled cases across "
             "sets: %d."
             % (results["classification_untouched2"]["correct"],
                results["classification_untouched2"]["total"],
                results["classification_untouched2"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched2"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2"))),
             "- Third untouched set: first run **79/90 = 87.8%%** "
             "(enhancement recall 0.75). Enhancement-focused general "
             "fixes (layout/ordering friction, visual-presentation "
             "friction, redundant effort, Hinglish size/visibility) "
             "were motivated by it, so it is now a tuning set: "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched3"]["correct"],
                results["classification_untouched3"]["total"],
                results["classification_untouched3"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched3"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3"))),
             "- Fourth untouched set: first run **82/90 = 91.1%%** "
             "(duplicate recall 0.80). Duplicate-focused general fixes "
             "(synonym lookup before stemming, containment overlap, "
             "Hinglish recurrence, precision guard) were motivated by "
             "it, so it is now a tuning set: **%d/%d = %.1f%%**; "
             "per-category %s. Total labelled cases across sets: %d."
             % (results["classification_untouched4"]["correct"],
                results["classification_untouched4"]["total"],
                results["classification_untouched4"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched4"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4"))),
             "- Fifth untouched set: first run **85/90 = 94.4%%** "
             "(config recall 0.75). A comprehensive final-pass audit "
             "of every category (allocation/hours/administered-value/"
             "only-role config; double-booking, forced-behaviour and "
             "data-loss defects; capability-absence features; layout "
             "imperatives) was motivated by it, so it is now a "
             "tuning set: **%d/%d = %.1f%%**; per-category %s. "
             "Total labelled cases across sets: %d."
             % (results["classification_untouched5"]["correct"],
                results["classification_untouched5"]["total"],
                results["classification_untouched5"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched5"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5"))),
             "- Sixth untouched set: first run **168/180 = 93.3%%** "
             "(feature recall 0.82). Feature-focused general fixes "
             "(people-subject need/ask-for capability requests, "
             "wish/question/let-users forms, form-asks friction "
             "narrowed to system subjects) were motivated by it, so "
             "it is now a tuning set: **%d/%d = %.1f%%**; "
             "per-category %s. Total labelled cases across sets: %d."
             % (results["classification_untouched6"]["correct"],
                results["classification_untouched6"]["total"],
                results["classification_untouched6"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched6"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6"))),
             "- Seventh untouched set: first run **171/180 = 95.0%%** "
             "(9 misses: system looping/double-selling read as "
             "friction, capability questions with novel subjects, "
             "disorderly presentation, reschedule/rotate imperatives, "
             "explicit same-issue duplicates). General families for "
             "those were added, so it is now a tuning set: "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched7"]["correct"],
                results["classification_untouched7"]["total"],
                results["classification_untouched7"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched7"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6",
                     "classification_untouched7"))),
             "- Eighth untouched set: first run **177/180 = 98.3%%** "
             "(bug recall 0.92; misses were bug-boundary cases -- "
             "overlapping sessions confirmed, withdrawn student on "
             "roster, entries accepted after closing date). "
             "Bug-boundary general families (conflict acceptance, "
             "stale records still shown, action past a deadline/"
             "cancellation boundary) were motivated by it, so it is "
             "now a tuning set: "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched8"]["correct"],
                results["classification_untouched8"]["total"],
                results["classification_untouched8"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched8"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6",
                     "classification_untouched7",
                     "classification_untouched8"))),
             "- Ninth untouched set: first run **175/180 = 97.2%%** "
             "(5 misses: overlapping firings in one chamber, stuck "
             "reading, let-people capability, too dim to read, "
             "minimum age). Boundary general families for those "
             "were added, so it is now a tuning set: "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched9"]["correct"],
                results["classification_untouched9"]["total"],
                results["classification_untouched9"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched9"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6",
                     "classification_untouched7",
                     "classification_untouched8",
                     "classification_untouched9"))),
             "- Tenth untouched set: first run **171/180 = 95.0%%** "
             "(enhancement recall 0.89; 9 misses: stuck score display, "
             "people ask-to capability, should-offer, hides-at-end, "
             "form asks every visit, per-unit price presentation, "
             "truncation on small screens, move-to-slot and "
             "block-during-maintenance imperatives). A comprehensive "
             "deep pass over every category added those general "
             "families, so it is now a tuning set: "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched10"]["correct"],
                results["classification_untouched10"]["total"],
                results["classification_untouched10"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched10"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6",
                     "classification_untouched7",
                     "classification_untouched8",
                     "classification_untouched9",
                     "classification_untouched10"))),
             "- Eleventh untouched set: first run **172/180 = 95.6%%** "
             "(feature recall 0.86; misses were people ask-to "
             "capability verbs, lists-below ordering, per-unit price "
             "presentation). General families for those were added, "
             "so it is now a tuning set: "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched11"]["correct"],
                results["classification_untouched11"]["total"],
                results["classification_untouched11"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched11"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6",
                     "classification_untouched7",
                     "classification_untouched8",
                     "classification_untouched9",
                     "classification_untouched10",
                     "classification_untouched11"))),
             "- TWELFTH untouched set (180 cases, written after the "
             "feature-fix freeze, fresh domains, run once): "
             "**%d/%d = %.1f%%**; per-category %s. Total labelled "
             "cases across sets: %d."
             % (results["classification_untouched12"]["correct"],
                results["classification_untouched12"]["total"],
                results["classification_untouched12"]["accuracy"] * 100,
                ", ".join("%s P=%.2f R=%.2f" % (k, v["precision"],
                                                v["recall"]) for k, v in
                          sorted(results["classification_untouched12"]
                                 ["per_category"].items())),
                sum(results[k]["total"] for k in
                    ("classification", "classification_extended",
                     "classification_market", "classification_heldout",
                     "classification_confirmation",
                     "classification_final",
                     "classification_untouched2",
                     "classification_untouched3",
                     "classification_untouched4",
                     "classification_untouched5",
                     "classification_untouched6",
                     "classification_untouched7",
                     "classification_untouched8",
                     "classification_untouched9",
                     "classification_untouched10",
                     "classification_untouched11",
                     "classification_untouched12"))),
             "- Duplicate-detection precision: **%.2f**"
             % results["duplicate_detection"]["precision"],
             "- Redundant-question check: **%s**"
             % ("PASS" if results["redundant_questions"]["passed"] else "FAIL"),
             "- Wrong-LLM-output guardrail: **%s** — %s"
             % ("PASS" if results["llm_guardrail"]["passed"] else "FAIL",
                results["llm_guardrail"]["evidence"]),
             "- Feedback learning: **%s** — %s"
             % ("PASS" if results["feedback_learning"]["passed"] else "FAIL",
                results["feedback_learning"]["evidence"]),
             "", "## Demo scenarios", ""]
    for name, res in results["scenarios"].items():
        lines.append("- **%s: %s** — %s"
                     % (name, "PASS" if res["passed"] else "FAIL",
                        res["evidence"]))
    lines += ["", "## Classification misses", ""]
    misses = [c for c in results["classification"]["cases"]
              + results["classification_extended"]["cases"]
              + results["classification_market"]["cases"]
              + results["classification_heldout"]["cases"]
              + results["classification_confirmation"]["cases"]
              + results["classification_final"]["cases"]
              + results["classification_untouched2"]["cases"]
              + results["classification_untouched3"]["cases"]
              + results["classification_untouched4"]["cases"]
              + results["classification_untouched5"]["cases"]
              + results["classification_untouched6"]["cases"]
              + results["classification_untouched7"]["cases"]
              + results["classification_untouched8"]["cases"]
              + results["classification_untouched9"]["cases"]
              + results["classification_untouched10"]["cases"]
              + results["classification_untouched11"]["cases"]
              + results["classification_untouched12"]["cases"] if not c["ok"]]
    if misses:
        for m in misses:
            lines.append("- \"%s\": expected %s, got %s"
                         % (m["text"], m["expected"], m["got"]))
    else:
        lines.append("- None on the labelled set.")
    lines += ["", "Latency/cost: %s Eval wall time %.2fs."
              % (results["latency_cost"]["note"],
                 results["latency_cost"]["eval_wall_seconds"]), ""]
    with open(os.path.join(here, "RESULTS.md"), "w") as fh:
        fh.write("\n".join(lines))

    print("\n".join(lines))
    ok = (all(s["passed"] for s in results["scenarios"].values())
          and results["llm_guardrail"]["passed"]
          and results["redundant_questions"]["passed"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
