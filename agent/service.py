"""Service layer: orchestrates conversation, classification, investigation,
product path, ownership/follow-ups and RBAC-guarded actions.

The HTTP server is a thin shell over this; evals and tests drive the same
service (and the HTTP API) so behaviour is identical everywhere.
"""
import json

from sandbox import db as sandbox_db, whatsapp

from . import classifier, conversation, knowledge, llm, product, rbac
from .investigator import Investigator, detect_domain
from .store import Store

SCENARIOS = [
    {"id": "scenario1", "name": "1. Ambiguous Bug",
     "message": "The collection dashboard is showing incorrect numbers.",
     "fault_injection": None},
    {"id": "scenario2", "name": "2. Ambiguous Requirement",
     "message": "We need AI to improve agent productivity.",
     "fault_injection": None},
    {"id": "scenario3", "name": "3. Incorrect Initial Classification",
     "message": "The system is not allowing agents to call customers after "
                "7 PM. Please fix this.",
     "fault_injection": None},
    {"id": "scenario4", "name": "4. Conflicting Information",
     "message": "We need an option to download collection reports for audits.",
     "fault_injection": None},
    {"id": "scenario5", "name": "5. Failed Autonomous Resolution",
     "message": "The collection dashboard is showing incorrect numbers.",
     "fault_injection": "offset_5h_first"},
]


class Service:
    def __init__(self, store=None, sandbox_path=None):
        self.store = store or Store()
        self.sandbox_path = sandbox_path

    # -- helpers ----------------------------------------------------------
    def _classify(self, issue_id, text):
        offline = classifier.classify(text, store=self.store)
        proposal = llm.propose_classification(self.store, issue_id, text)
        if proposal and proposal["confidence"] >= 0.6:
            self.store.audit(
                issue_id, "agent", "llm_classification_used",
                "LLM proposed %s (%.2f); offline brain said %s (%.2f)"
                % (proposal["class"], proposal["confidence"],
                   offline["class"], offline["confidence"]),
                proposal["explanation"])
            return dict(offline, **proposal)
        return offline

    def _reply(self, issue_id, text, suggestions=None, extra=None):
        self.store.add_message(issue_id, "ResolveAI", "agent", text)
        result = {"issue": self.issue_state(issue_id), "reply": text,
                  "suggestions": suggestions or []}
        if extra:
            result.update(extra)
        return result

    # -- issue lifecycle ----------------------------------------------------
    def create_issue(self, message, user="requester-user", role="requester",
                     scenario=None):
        rbac.check(role, "create_issue")
        fault = None
        if scenario:
            match = [s for s in SCENARIOS if s["id"] == scenario]
            if match:
                fault = match[0]["fault_injection"]
                if not message:
                    message = match[0]["message"]
        issue_id = self.store.create_issue(message[:120], user, scenario)
        if fault:
            # Disclosed fault injection for Scenario 5; stored in audit.
            self.store.audit(issue_id, "system", "fault_injection_armed",
                             fault, "Scenario 5 demo: first fix attempt will "
                                    "use a wrong +5h offset so tests genuinely "
                                    "fail and recovery is demonstrated.")
        self.store.add_message(issue_id, user, role, message)
        result = self._classify(issue_id, message)
        self.store.record_classification(issue_id, result["class"],
                                         result["confidence"],
                                         result["explanation"])
        self.store.audit(issue_id, "agent", "classified", result["explanation"],
                         "scores=%s" % result["scores"])
        slots = conversation.extract_slots(message, result["class"])
        self.store.update_issue(issue_id, slots=json.dumps(slots))
        return self._advance(issue_id, message,
                             intro="Thanks — I've logged this. " +
                                   result["explanation"] + " ")

    def handle_message(self, issue_id, message, user="requester-user",
                       role="requester"):
        rbac.check(role, "message")
        issue = self.store.get_issue(issue_id)
        if not issue:
            raise KeyError("issue %s not found" % issue_id)
        self.store.add_message(issue_id, user, role, message)

        # Stakeholder requirement statements (Scenario 4 path).
        requirements = product.extract_requirements(message)
        if requirements and role in ("stakeholder", "admin"):
            return self._record_requirements(issue, message, user, requirements)

        slots = json.loads(issue["slots"] or "{}")
        cls = issue["classification"] or "bug"
        # Which slot did the agent last ask about? If the reply doesn't
        # match an extraction pattern but is substantive, it is still the
        # user's answer to that question — accept it rather than re-asking
        # (the assignment forbids redundant questions).
        missing_before = conversation.missing_slots(cls, slots)
        asked_slot = missing_before[0] if missing_before else None
        slots = conversation.extract_slots(message, cls, slots)
        if (asked_slot and not slots.get(asked_slot)
                and issue["status"] == "gathering"
                and len(message.strip()) > 12):
            slots[asked_slot] = message.strip()
        if any(ch.isdigit() for ch in message):
            slots["quantified"] = True
        self.store.update_issue(issue_id, slots=json.dumps(slots))

        # Re-classify if new information materially changes the picture.
        combined = issue["title"] + ". " + message
        fresh = classifier.classify(combined, store=self.store)
        if (fresh["class"] != cls and fresh["confidence"] >= 0.75
                and issue["status"] == "gathering"):
            self.store.record_classification(issue_id, fresh["class"],
                                             fresh["confidence"],
                                             "Reclassified during gathering: " +
                                             fresh["explanation"])
            self.store.audit(issue_id, "agent", "reclassification",
                             "%s -> %s" % (cls, fresh["class"]),
                             fresh["explanation"])
            slots = conversation.extract_slots(message, fresh["class"], slots)
            self.store.update_issue(issue_id, slots=json.dumps(slots))
        return self._advance(issue_id, message)

    def _advance(self, issue_id, last_text, intro=""):
        issue = self.store.get_issue(issue_id)
        cls = issue["classification"]
        slots = json.loads(issue["slots"] or "{}")

        if cls == "duplicate":
            dup = knowledge.find_duplicates(issue["title"])
            detail = ""
            if dup:
                detail = (" This looks like %s '%s' (similarity %.2f). "
                          "Previous resolution: %s"
                          % (dup[0]["id"], dup[0]["title"], dup[0]["similarity"],
                             dup[0]["resolution"]))
            self.store.update_issue(issue_id, status="duplicate")
            self.store.audit(issue_id, "agent", "marked_duplicate", detail,
                             "TF-IDF duplicate detection")
            return self._reply(issue_id, intro + "I've marked this as a "
                               "duplicate so engineering doesn't redo solved "
                               "work." + detail + " If your case differs, tell "
                               "me how and I'll reopen it as a fresh issue.")

        if not conversation.is_sufficient(cls, slots):
            question, suggestions = conversation.next_question(cls, slots, last_text)
            self.store.add_followup(issue_id, "missing_info", issue["requester"],
                                    "Waiting on: " + (question or "more detail"))
            return self._reply(issue_id, intro + (question or
                               "Could you share a bit more detail?"), suggestions)

        # Sufficient information: act.
        if cls in ("bug", "config_operational"):
            return self._investigate(issue, intro)
        return self._product_path(issue, slots, intro)

    def _investigate(self, issue, intro=""):
        issue_id = issue["id"]
        self.store.update_issue(issue_id, status="investigating")
        fault = None
        for row in self.store.audit_log(issue_id):
            if row["action"] == "fault_injection_armed":
                fault = row["detail"]
        investigator = Investigator(self.store, self.sandbox_path)
        outcome = investigator.investigate(self.store.get_issue(issue_id),
                                           fault_injection=fault)
        self.store.add_artifact(issue_id, "investigation",
                                "Investigation timeline",
                                json.dumps(outcome["timeline"], default=str),
                                status="complete")
        reply = (intro + "I had enough context, so I investigated before "
                 "assigning anyone. " + outcome["summary"])
        return self._reply(issue_id, reply, extra={"investigation": outcome})

    def _product_path(self, issue, slots, intro=""):
        issue_id = issue["id"]
        if self.store.prds(issue_id):
            return self._reply(issue_id, intro + "A PRD already exists for "
                               "this issue; add stakeholder requirements or "
                               "approve it to move forward.")
        body = product.generate_prd(issue, slots)
        version = self.store.add_prd(issue_id, body)
        self.store.update_issue(issue_id, status="awaiting_prd_approval")
        self.store.audit(issue_id, "agent", "prd_created",
                         "PRD v%d drafted from gathered context" % version,
                         "Alternatives challenged; metrics from conversation")
        self.store.add_followup(issue_id, "pending_approval", "stakeholder",
                                "PRD v%d awaiting stakeholder approval." % version)
        return self._reply(
            issue_id,
            intro + "I've drafted PRD v%d (see PRD panel): problem, users, "
            "impact, alternatives considered, acceptance criteria and success "
            "metrics. It needs stakeholder approval before engineering "
            "tickets are created. Stakeholders can also add requirements — "
            "conflicts will be flagged, never silently overwritten." % version)

    def _record_requirements(self, issue, message, user, requirements):
        issue_id = issue["id"]
        for attribute, value in requirements:
            self.store.add_requirement(issue_id, user, attribute, value, message)
            self.store.audit(issue_id, user, "requirement_recorded",
                             "%s=%s" % (attribute, value), message)
        conflicts = product.detect_conflicts(self.store, issue_id)
        slots = json.loads(issue["slots"] or "{}")
        decisions = self._decisions(issue_id)
        if self.store.prds(issue_id):
            body = product.generate_prd(
                issue, slots, decisions=decisions,
                requirements=self.store.requirements(issue_id))
            version = self.store.add_prd(issue_id, body)
            self.store.audit(issue_id, "agent", "prd_new_version",
                             "PRD v%d created with stakeholder requirements; "
                             "previous versions preserved" % version, "")
        if conflicts:
            desc = "; ".join(
                "%s: %s" % (c["attribute"],
                             " vs ".join("%s (%s)" % (r["value"], r["stakeholder"])
                                         for r in c["requirements"]))
                for c in conflicts)
            self.store.update_issue(issue_id, status="conflict")
            self.store.audit(issue_id, "agent", "conflict_detected", desc,
                             "Both statements preserved; approval blocked "
                             "until a stakeholder resolves explicitly.")
            self.store.add_followup(
                issue_id, "conflict_resolution", "stakeholder",
                "Conflicting requirements need a decision: " + desc)
            return self._reply(
                issue_id,
                "⚠️ Conflict detected — I have NOT overwritten anything. "
                + desc + ". Both requirements stay on record and PRD "
                "approval is blocked until a stakeholder resolves this "
                "explicitly (choose one, or a compromise like supporting "
                "both).")
        return self._reply(issue_id, "Requirement recorded and added to the "
                           "PRD as a new version; earlier versions and "
                           "decisions are preserved.")

    def _decisions(self, issue_id):
        return [row["detail"] for row in self.store.audit_log(issue_id)
                if row["action"] in ("conflict_resolved", "prd_approved")]

    # -- actions (RBAC-guarded) ----------------------------------------------
    def action(self, issue_id, action, role, user="user", **params):
        issue = self.store.get_issue(issue_id)
        if not issue:
            raise KeyError("issue %s not found" % issue_id)
        handler = getattr(self, "_action_" + action, None)
        if handler is None:
            raise ValueError("unknown action %r" % action)
        return handler(issue, role, user, **params)

    def _action_approve_prd(self, issue, role, user):
        rbac.check(role, "approve_prd")
        issue_id = issue["id"]
        conflicts = product.detect_conflicts(self.store, issue_id)
        if conflicts:
            raise ValueError(
                "PRD approval blocked: unresolved conflict on %s. Resolve it "
                "explicitly first — agreed requirements are never silently "
                "overwritten." % ", ".join(c["attribute"] for c in conflicts))
        prds = self.store.prds(issue_id)
        if not prds:
            raise ValueError("no PRD exists for this issue yet")
        latest = prds[-1]
        self.store.set_prd_status(issue_id, latest["version"], "approved")
        tickets = product.tickets_from_prd(self.store, issue_id, latest["version"])
        self.store.update_issue(issue_id, status="in_delivery")
        self.store.audit(issue_id, user, "prd_approved",
                         "PRD v%d approved by %s (%s); tickets %s created"
                         % (latest["version"], user, role, tickets), "")
        self.store.add_followup(issue_id, "requester_update", issue["requester"],
                                "PRD v%d approved; engineering tickets %s are "
                                "in delivery." % (latest["version"], tickets))
        return self._reply(issue_id, "PRD v%d approved. Created engineering "
                           "tickets %s and I'll track them to closure."
                           % (latest["version"], tickets))

    def _action_resolve_conflict(self, issue, role, user, attribute=None,
                                 chosen_value=None):
        rbac.check(role, "resolve_conflict")
        issue_id = issue["id"]
        if not attribute or not chosen_value:
            raise ValueError("attribute and chosen_value are required")
        for req in self.store.requirements(issue_id):
            if req["attribute"] == attribute and req["status"] == "active":
                status = "agreed" if req["value"] == chosen_value else "superseded"
                if chosen_value == "both":
                    status = "agreed"
                self.store.set_requirement_status(req["id"], status)
        decision = ("Conflict on %s resolved by %s: %s"
                    % (attribute, user,
                       "support both options" if chosen_value == "both"
                       else "chose %s" % chosen_value))
        self.store.audit(issue_id, user, "conflict_resolved", decision,
                         "Superseded statements remain on record, marked "
                         "superseded — not deleted.")
        slots = json.loads(issue["slots"] or "{}")
        body = product.generate_prd(issue, slots,
                                    decisions=self._decisions(issue_id),
                                    requirements=self.store.requirements(issue_id))
        version = self.store.add_prd(issue_id, body)
        self.store.update_issue(issue_id, status="awaiting_prd_approval")
        return self._reply(issue_id, decision + ". PRD v%d created carrying "
                           "the decision forward; it can now be approved."
                           % version)

    def _action_approve_pr(self, issue, role, user):
        rbac.check(role, "approve_pr")
        issue_id = issue["id"]
        pending = [a for a in self.store.artifacts(issue_id)
                   if a["kind"] in ("pull_request", "config_change")
                   and a["status"] == "pending"]
        if not pending:
            raise ValueError("no pending PR/config artifact to approve")
        artifact = pending[-1]
        self.store.set_artifact_status(artifact["id"], "approved")
        if artifact["kind"] == "config_change":
            conn = sandbox_db.connect(self.sandbox_path)
            conn.execute("UPDATE config SET value='payment_reminder_v2'"
                         " WHERE key='whatsapp_template'")
            conn.commit()
            check = whatsapp.send_reminder(conn, 1, sandbox_db.simulated_now(conn))
            note = ("Approved config change applied to sandbox; verification "
                    "send now: %s." % check["status"])
        else:
            note = ("PR approved by %s. Merge/deploy is a human step outside "
                    "the agent; ticket created to track it." % user)
            self.store.add_ticket(issue_id, "Merge & deploy approved PR",
                                  artifact["title"], assignee_role="engineer")
        self.store.update_issue(issue_id, status="awaiting_validation")
        self.store.audit(issue_id, user, "pr_approved",
                         "Artifact #%d (%s) approved by %s (%s)"
                         % (artifact["id"], artifact["kind"], user, role), note)
        self.store.add_followup(issue_id, "validation", issue["requester"],
                                "Fix approved — please validate whether the "
                                "original problem is resolved.")
        return self._reply(issue_id, note + " Requester validation requested "
                           "before closure.")

    def _action_validate_resolution(self, issue, role, user, ok=True):
        rbac.check(role, "validate_resolution")
        issue_id = issue["id"]
        if ok:
            self.store.update_issue(issue_id, status="closed")
            for ticket in self.store.tickets(issue_id):
                if ticket["status"] == "open":
                    self.store.set_ticket_status(ticket["id"], "done")
            self.store.audit(issue_id, user, "resolution_validated",
                             "Requester confirmed the problem is resolved", "")
            return self._reply(issue_id, "Validated and closed. Full audit "
                               "history remains available on this issue.")
        self.store.update_issue(issue_id, status="reopened")
        self.store.audit(issue_id, user, "resolution_rejected_reopened",
                         "Requester says the problem persists; issue reopened",
                         "Ownership: reopen instead of closing on assumption")
        self.store.add_followup(issue_id, "requester_update", "engineer",
                                "Issue reopened by requester validation; "
                                "investigation context attached.")
        return self._reply(issue_id, "Reopened — thank you for checking. "
                           "Engineering has the full context; I'll keep "
                           "following up until you confirm it's fixed.")

    def _action_feedback(self, issue, role, user, correct_class=None):
        rbac.check(role, "feedback")
        issue_id = issue["id"]
        if correct_class not in llm.CLASSES:
            raise ValueError("correct_class must be one of %s" % (llm.CLASSES,))
        wrong = issue["classification"]
        self.store.add_feedback(issue_id, issue["title"], wrong, correct_class)
        self.store.record_classification(
            issue_id, correct_class, 0.99,
            "Corrected by human feedback (%s): %s -> %s. Future similar "
            "requests will be adjusted by this correction."
            % (user, wrong, correct_class))
        self.store.audit(issue_id, user, "human_feedback",
                         "%s -> %s" % (wrong, correct_class),
                         "Stored for classifier learning")
        return self._reply(issue_id, "Thanks — correction recorded (%s → %s) "
                           "and learned from for future requests."
                           % (wrong, correct_class))

    def _action_change_config(self, issue, role, user, key=None, value=None):
        rbac.check(role, "change_config")
        conn = sandbox_db.connect(self.sandbox_path)
        row = conn.execute("SELECT compliance FROM config WHERE key=?",
                           (key,)).fetchone()
        if row is None:
            raise ValueError("unknown config key %r" % key)
        if row["compliance"]:
            self.store.audit(issue["id"], user, "config_change_refused",
                             "%s=%s refused" % (key, value),
                             "Compliance-flagged config (BR-1) cannot be "
                             "changed through this platform by any role.")
            raise PermissionError(
                "Refused: '%s' is a compliance rule (BR-1). It cannot be "
                "changed through this platform — by any role, including "
                "admin. Raise a compliance review outside the platform." % key)
        conn.execute("UPDATE config SET value=? WHERE key=?", (value, key))
        conn.commit()
        self.store.audit(issue["id"], user, "config_changed",
                         "%s=%s by %s" % (key, value, user), "")
        return self._reply(issue["id"], "Config %s updated to %s." % (key, value))

    # -- ownership / follow-ups ----------------------------------------------
    def run_followups(self):
        created = []
        for issue in self.store.list_issues():
            iid, status = issue["id"], issue["status"]
            pending = {(f["kind"], f["message"])
                       for f in self.store.followups(iid)
                       if f["status"] == "pending"}
            def ensure(kind, target, message):
                if (kind, message) not in pending:
                    created.append(self.store.add_followup(iid, kind, target, message))
            if status == "awaiting_prd_approval":
                ensure("pending_approval", "stakeholder",
                       "Reminder: PRD approval pending for issue #%d." % iid)
            elif status == "awaiting_pr_approval":
                ensure("pending_approval", "engineer",
                       "Reminder: PR/config approval pending for issue #%d." % iid)
            elif status == "gathering":
                ensure("missing_info", issue["requester"],
                       "Reminder: waiting for information on issue #%d." % iid)
            elif status == "conflict":
                ensure("conflict_resolution", "stakeholder",
                       "Reminder: requirement conflict unresolved on issue #%d." % iid)
            elif status in ("in_delivery", "escalated", "reopened"):
                open_tickets = [t for t in self.store.tickets(iid)
                                if t["status"] == "open"]
                if open_tickets:
                    ensure("ticket_status", "engineer",
                           "Status check: %d open ticket(s) on issue #%d (%s)."
                           % (len(open_tickets), iid,
                              "; ".join(t["title"] for t in open_tickets)))
        return created

    # -- state views -----------------------------------------------------------
    def issue_state(self, issue_id):
        issue = self.store.get_issue(issue_id)
        if not issue:
            return None
        issue["slots"] = json.loads(issue["slots"] or "{}")
        return {
            "issue": issue,
            "messages": self.store.messages(issue_id),
            "classifications": self.store.classifications(issue_id),
            "artifacts": self.store.artifacts(issue_id),
            "prds": self.store.prds(issue_id),
            "requirements": self.store.requirements(issue_id),
            "conflicts": product.detect_conflicts(self.store, issue_id),
            "tickets": self.store.tickets(issue_id),
            "followups": self.store.followups(issue_id),
            "audit": self.store.audit_log(issue_id),
        }
