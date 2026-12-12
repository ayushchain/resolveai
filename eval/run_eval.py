#!/usr/bin/env python3
"""ResolveAI evaluation framework.

Measures whether the AI is making the right decisions:
 1. Classification accuracy on a labelled set (incl. tricky cases)
 2. Duplicate-detection precision
 3. Redundant-question check (answered slots are never re-asked)
 4. The 5 mandatory scenarios end-to-end (real sandbox evidence)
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


def eval_classification():
    rows, correct = [], 0
    for text, expected in LABELLED:
        got = classifier.classify(text)["class"]
        ok = got == expected
        correct += ok
        rows.append({"text": text, "expected": expected, "got": got, "ok": ok})
    return {"accuracy": round(correct / len(LABELLED), 3),
            "correct": correct, "total": len(LABELLED), "cases": rows}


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
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "results.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    lines = ["# Evaluation results", "",
             "Generated by `python3 eval/run_eval.py` (offline, no API key).", "",
             "- Classification accuracy: **%.1f%%** (%d/%d labelled cases)"
             % (results["classification"]["accuracy"] * 100,
                results["classification"]["correct"],
                results["classification"]["total"]),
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
             "", "## Mandatory scenarios", ""]
    for name, res in results["scenarios"].items():
        lines.append("- **%s: %s** — %s"
                     % (name, "PASS" if res["passed"] else "FAIL",
                        res["evidence"]))
    lines += ["", "## Classification misses", ""]
    misses = [c for c in results["classification"]["cases"] if not c["ok"]]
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
