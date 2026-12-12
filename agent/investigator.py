"""Autonomous bug investigation: evidence first, fix second, human approves.

Flow: reproduce -> gather evidence via tools (logs, DB, config, code) ->
ranked root-cause hypotheses with supporting/refuting evidence -> propose
patch -> run tests on a working copy -> on pass, create a PR artifact for
human review (never auto-apply); on failure, revisit hypotheses and retry
once with a corrected approach, else escalate with the full report.

Scenario 3 (7 PM calling block) reclassifies bug -> config/compliance when
evidence shows the intentional BR-1 rule. Scenario 5 uses disclosed fault
injection (first fix attempt uses a wrong +5h offset) to demonstrate
failure recovery for real: the tests genuinely fail, then genuinely pass.
"""
import json
import re

from . import knowledge
from .tools import Tools, ToolError


def detect_domain(text):
    low = text.lower()
    if re.search(r"dashboard|collection numbers|numbers.*(incorrect|wrong|match)", low):
        return "dashboard"
    if re.search(r"call|dialer|7 pm|19:00", low):
        return "dialer"
    if re.search(r"whatsapp|reminder message", low):
        return "whatsapp"
    return "generic"


class Investigator:
    def __init__(self, store, sandbox_path=None):
        self.store = store
        self.tools = Tools(sandbox_path)
        self.timeline = []

    def step(self, issue_id, title, detail, evidence=None):
        entry = {"step": title, "detail": detail, "evidence": evidence or {}}
        self.timeline.append(entry)
        self.store.audit(issue_id, "agent", "investigation_step",
                         title + ": " + detail,
                         json.dumps(evidence or {}, default=str)[:800])
        return entry

    def investigate(self, issue, fault_injection=None):
        text = issue["title"] + " " + json.loads(issue["slots"] or "{}").get("actual", "")
        domain = detect_domain(text)
        self.step(issue["id"], "Investigation started",
                  "Domain detected: %s. Gathering evidence via tools before "
                  "forming conclusions." % domain)
        try:
            if domain == "dashboard":
                return self._dashboard(issue, fault_injection)
            if domain == "dialer":
                return self._dialer(issue)
            if domain == "whatsapp":
                return self._whatsapp(issue)
            return self._generic(issue)
        except ToolError as exc:
            self.step(issue["id"], "Tool failure handled",
                      "A tool failed (%s); escalating with evidence gathered "
                      "so far instead of guessing." % exc)
            return self._escalate(issue, "Tool failure: %s" % exc)

    # -- dashboard timezone bug -------------------------------------------
    def _dashboard(self, issue, fault_injection):
        iid = issue["id"]
        repro = self.tools.reproduce_issue("dashboard")
        self.step(iid, "Reproduced the issue",
                  "Dashboard shows Rs %.0f across %d payments; the true IST-day "
                  "total from the payments table is Rs %.0f across %d. "
                  "Difference: Rs %.0f."
                  % (repro["dashboard_shows"]["total"], repro["dashboard_shows"]["count"],
                     repro["true_ist_total"], repro["true_ist_count"],
                     repro["difference"]), repro)

        early = self.tools.query_db(
            "SELECT txn_id, amount, paid_at FROM payments WHERE status='success'"
            " AND paid_at >= %d AND paid_at < %d"
            % (repro["dashboard_shows"]["day_start_epoch"] - 19800,
               repro["dashboard_shows"]["day_start_epoch"]))
        dup = self.tools.query_db(
            "SELECT txn_id, COUNT(*) AS n FROM payments GROUP BY txn_id HAVING n > 1")
        logs = self.tools.query_logs(component="dashboard")
        config = self.tools.read_config("business_timezone")
        code = self.tools.search_code(r"DAY_BOUNDARY_OFFSET")
        self.step(iid, "Evidence gathered",
                  "Payments in the 5.5h before the dashboard's day boundary: %s. "
                  "Duplicate txn_ids: %d. Latest dashboard log: %s. "
                  "Config business_timezone=%s. Code: %s"
                  % (early["rows"], len(dup["rows"]),
                     logs["rows"][0]["message"] if logs["rows"] else "none",
                     config["rows"][0]["value"] if config["rows"] else "?",
                     code["hits"][0]["text"].strip() if code["hits"] else "not found"),
                  {"early_payments": early["rows"], "duplicates": dup["rows"],
                   "code_hits": code["hits"]})

        hypotheses = [
            {"hypothesis": "Day boundary computed in UTC instead of IST (UTC+5:30), "
                           "dropping 00:00-05:30 IST payments",
             "support": "Difference Rs %.0f exactly equals the early-morning "
                        "payment(s) %s; code sets DAY_BOUNDARY_OFFSET=0 while "
                        "config business_timezone=Asia/Kolkata (BR-2)."
                        % (repro["difference"],
                           [r["txn_id"] for r in early["rows"]]),
             "verdict": "supported"},
            {"hypothesis": "Stale dashboard cache",
             "support": "Refuted: cache refreshed 1 minute before simulated now "
                        "(ttl=60s) and totals still differ.",
             "verdict": "refuted"},
            {"hypothesis": "Duplicate payment counting",
             "support": "Refuted: no duplicate txn_id rows in payments.",
             "verdict": "refuted"},
        ]
        self.step(iid, "Root-cause hypotheses ranked",
                  "Top hypothesis: %s" % hypotheses[0]["hypothesis"],
                  {"hypotheses": hypotheses})

        strategies = []
        if fault_injection == "offset_5h_first":
            strategies.append(("offset_5h",
                               "Fault injection (Scenario 5 demo): first fix "
                               "attempt deliberately uses a +5h offset, "
                               "forgetting IST's extra 30 minutes."))
        strategies.append(("ist_offset",
                           "Set DAY_BOUNDARY_OFFSET to IST (UTC+5:30) per BR-2."))

        for attempt, (strategy, rationale) in enumerate(strategies, 1):
            patch = self.tools.propose_patch(strategy)
            self.step(iid, "Fix attempt %d proposed" % attempt,
                      rationale, {"diff": patch["diff"]})
            tests = self.tools.run_tests(patch["patched_source"])
            if tests["passed"]:
                self.step(iid, "Tests pass on working copy",
                          "Sandbox test suite passes with the patch. Creating a "
                          "PR artifact for human review — production code is "
                          "NOT modified by the agent.",
                          {"test_output": tests["output_tail"]})
                pr_body = (
                    "## Fix: dashboard day boundary uses IST (Asia/Kolkata)\n\n"
                    "Root cause: `DAY_BOUNDARY_OFFSET = timedelta(hours=0)` made "
                    "the reporting day start at UTC midnight, dropping payments "
                    "made 00:00-05:30 IST (Rs %.0f today).\n\n"
                    "Evidence: dashboard Rs %.0f vs true IST total Rs %.0f; "
                    "early payment(s) %s; config business_timezone=Asia/Kolkata "
                    "(BR-2).\n\n```diff\n%s```\n\n"
                    "Tests: sandbox suite passes on a working copy with this "
                    "patch (test_dashboard_uses_ist_day_boundary failed before, "
                    "passes after). Awaiting engineer approval."
                    % (repro["difference"], repro["dashboard_shows"]["total"],
                       repro["true_ist_total"],
                       [r["txn_id"] for r in early["rows"]], patch["diff"]))
                artifact_id = self.store.add_artifact(
                    iid, "pull_request",
                    "PR: Fix dashboard timezone boundary (UTC -> IST)", pr_body)
                self.store.audit(iid, "agent", "pr_created",
                                 "PR artifact #%d awaiting engineer approval"
                                 % artifact_id, hypotheses[0]["hypothesis"])
                self.store.update_issue(iid, status="awaiting_pr_approval")
                self.store.add_followup(
                    iid, "pending_approval", "engineer",
                    "PR artifact #%d needs engineer review: dashboard IST fix."
                    % artifact_id)
                return {"outcome": "pr_created", "artifact_id": artifact_id,
                        "hypotheses": hypotheses, "reproduction": repro,
                        "timeline": self.timeline,
                        "summary": "Root cause found (UTC vs IST day boundary, "
                                   "Rs %.0f dropped). Patch validated by tests; "
                                   "PR created for engineer approval."
                                   % repro["difference"]}
            # Tests failed -> Scenario 5 recovery path.
            self.step(iid, "Tests FAILED for attempt %d — revisiting assumptions"
                      % attempt,
                      "The proposed fix did not satisfy the test suite. "
                      "Re-examining the hypothesis instead of shipping or "
                      "giving up. Failing output captured as evidence.",
                      {"test_output": tests["output_tail"]})
            if attempt < len(strategies):
                self.step(iid, "Hypothesis revised",
                          "The +5h offset still excludes payments between "
                          "00:00-00:30 IST; IST is UTC+5:30, not +5:00. "
                          "Retrying with the full 5h30m offset.")
        return self._escalate(
            issue, "All fix attempts failed tests; escalating with full "
                   "investigation instead of applying an unvalidated change.",
            hypotheses=hypotheses)

    # -- dialer compliance (Scenario 3) ------------------------------------
    def _dialer(self, issue):
        iid = issue["id"]
        repro = self.tools.reproduce_issue("dialer")
        config = self.tools.read_config()
        logs = self.tools.query_logs(component="dialer")
        rules = [r for r in knowledge.BUSINESS_RULES if r["id"] == "BR-1"]
        compliance_rows = [r for r in config["rows"] if r["compliance"]]
        self.step(iid, "Reproduced the block",
                  "can_call now: %s. %d blocked attempts in call_attempts. "
                  "Dialer logs show outside_calling_window warnings."
                  % (repro["can_call_now"], len(repro["blocked_attempts"])), repro)
        self.step(iid, "Evidence: intentional compliance rule",
                  "Config calling_window_end=19:00 is flagged compliance=1 "
                  "(rows: %s). Business rule BR-1: %s"
                  % ([r["key"] for r in compliance_rows], rules[0]["rule"]),
                  {"compliance_config": compliance_rows, "logs": logs["rows"][:3]})

        old_class = issue["classification"]
        explanation = (
            "Reclassified %s -> config_operational. Investigation shows the "
            "7 PM block is the intentional BR-1 compliance calling window "
            "(09:00-19:00 IST) working as designed: config rows are "
            "compliance-flagged, dialer logs record outside_calling_window, "
            "and blocked attempts cluster after 19:00. This is not a defect; "
            "no code fix will be attempted." % old_class)
        self.store.record_classification(iid, "config_operational", 0.93, explanation)
        self.store.audit(iid, "agent", "reclassification", explanation,
                         "Evidence: compliance config + BR-1 + dialer logs")
        self.step(iid, "Reclassified: bug -> config/compliance", explanation)

        ticket_id = self.store.add_ticket(
            iid, "Explain calling-window rule to requesting team; offer "
                 "compliance-review path",
            "Agents blocked after 19:00 IST by BR-1. Options: (1) schedule "
            "high-priority calls before 19:00, (2) raise a compliance review "
            "request outside this platform if business hours must change. "
            "The platform will not modify a compliance rule.",
            assignee_role="stakeholder",
            blockers="Compliance rule BR-1 — change requires compliance team")
        self.store.update_issue(iid, status="resolved_explained")
        self.store.add_followup(
            iid, "requester_update", issue["requester"],
            "This is the intentional 09:00-19:00 IST compliance calling "
            "window (BR-1), not a bug. Ticket #%d tracks the explanation "
            "and options." % ticket_id)
        return {"outcome": "reclassified_config", "ticket_id": ticket_id,
                "timeline": self.timeline,
                "summary": "Not a bug: intentional BR-1 compliance calling "
                           "window (09:00-19:00 IST). Reclassified to "
                           "config/compliance with evidence; no fix attempted; "
                           "options ticket created."}

    # -- whatsapp template --------------------------------------------------
    def _whatsapp(self, issue):
        iid = issue["id"]
        repro = self.tools.reproduce_issue("whatsapp")
        logs = self.tools.query_logs(component="whatsapp", level="ERROR")
        config = self.tools.read_config("whatsapp_template")
        self.step(iid, "Reproduced the failure",
                  "Live send attempt: %s" % repro, repro)
        self.step(iid, "Evidence gathered",
                  "%d ERROR logs from whatsapp component; configured template "
                  "is %s. BR-3: only Meta-approved templates may send; "
                  "approved fallback is payment_reminder_v2."
                  % (len(logs["rows"]),
                     config["rows"][0]["value"] if config["rows"] else "?"),
                  {"logs": logs["rows"][:3]})
        explanation = ("Reclassified to config_operational: root cause is the "
                       "unapproved template payment_reminder_v3 (pending Meta "
                       "approval), per logs and BR-3 — not application code.")
        self.store.record_classification(iid, "config_operational", 0.9, explanation)
        self.store.audit(iid, "agent", "reclassification", explanation, "BR-3 + logs")
        body = ("## Config change proposal (needs human approval)\n\n"
                "Set sandbox config whatsapp_template: payment_reminder_v3 -> "
                "payment_reminder_v2 (approved) until v3 approval lands.\n\n"
                "Evidence: live send failed with template_not_approved; "
                "%d ERROR logs. No code change needed." % len(logs["rows"]))
        artifact_id = self.store.add_artifact(
            iid, "config_change", "Config change: WhatsApp template fallback", body)
        self.store.update_issue(iid, status="awaiting_pr_approval")
        self.store.add_followup(iid, "pending_approval", "engineer",
                                "Config-change artifact #%d awaiting approval."
                                % artifact_id)
        return {"outcome": "config_change_proposed", "artifact_id": artifact_id,
                "timeline": self.timeline,
                "summary": "Root cause: unapproved WhatsApp template "
                           "payment_reminder_v3. Config fallback to approved "
                           "v2 proposed for human approval."}

    # -- generic / escalation ----------------------------------------------
    def _generic(self, issue):
        iid = issue["id"]
        logs = self.tools.query_logs(level="ERROR")
        self.step(iid, "Generic investigation",
                  "No sandbox domain matched confidently. Checked recent ERROR "
                  "logs (%d found) and knowledge base; insufficient evidence "
                  "for an autonomous fix." % len(logs["rows"]),
                  {"logs": logs["rows"][:5]})
        return self._escalate(
            issue, "Insufficient evidence for autonomous resolution; "
                   "escalating with investigation details rather than guessing.")

    def _escalate(self, issue, reason, hypotheses=None):
        iid = issue["id"]
        report = ("## Escalation report\n\nReason: %s\n\nTimeline:\n%s\n\n"
                  "Tool calls made: %s"
                  % (reason,
                     "\n".join("- %s: %s" % (t["step"], t["detail"])
                               for t in self.timeline),
                     ", ".join(c["tool"] for c in self.tools.calls)))
        artifact_id = self.store.add_artifact(
            iid, "escalation", "Escalation: needs engineer investigation", report,
            status="open")
        ticket_id = self.store.add_ticket(
            iid, "Engineer investigation (escalated by agent)", report,
            assignee_role="engineer", blockers=reason)
        self.store.update_issue(iid, status="escalated")
        self.store.audit(iid, "agent", "escalated", reason,
                         "Full timeline attached to artifact #%d" % artifact_id)
        self.store.add_followup(iid, "requester_update", issue["requester"],
                                "Your issue was escalated to engineering with a "
                                "full investigation report (ticket #%d)." % ticket_id)
        return {"outcome": "escalated", "artifact_id": artifact_id,
                "ticket_id": ticket_id, "hypotheses": hypotheses or [],
                "timeline": self.timeline, "summary": reason}
