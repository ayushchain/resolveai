"""Product path: PRD generation/versioning, stakeholder conflicts, tickets.

PRDs are versioned and never silently overwritten: every change creates a
new version and previously agreed decisions are carried forward in a
"Decisions" section. Contradictory stakeholder requirements are detected
(attribute/value extraction), both statements are preserved, approval is
blocked, and only an explicit stakeholder resolution moves forward.
"""
import re

# Attribute ontology for conflict detection: attribute -> {value: patterns}
ATTRIBUTES = {
    "report_format": {
        "pdf": r"\bpdf\b",
        "excel_csv": r"\b(excel|csv|xlsx|spreadsheet)\b",
    },
    "access_scope": {
        "admins_only": r"\b(admins? only|only admins?|restricted to admin)",
        "all_agents": r"\b(all agents|every agent|everyone|all users)\b",
    },
    "data_freshness": {
        "real_time": r"\b(real[- ]?time|live data|instant)\b",
        "daily_batch": r"\b(daily batch|once a day|overnight|end of day)\b",
    },
}


def extract_requirements(text):
    """Return [(attribute, value)] asserted in a stakeholder statement."""
    low = text.lower()
    found = []
    for attribute, values in ATTRIBUTES.items():
        for value, pattern in values.items():
            if re.search(pattern, low):
                # "PDF is useless, we need Excel" asserts excel, rejects pdf.
                if re.search(r"\b(not|no|never|useless|don't|do not)\b[^.]{0,25}"
                             + pattern, low):
                    continue
                if re.search(pattern + r"[^.;]{0,25}\b(useless|not needed|"
                             r"won't work|doesn't work)\b", low):
                    continue
                found.append((attribute, value))
    return found


def detect_conflicts(store, issue_id):
    """Active requirements with same attribute but different values."""
    active = [r for r in store.requirements(issue_id) if r["status"] == "active"]
    conflicts = []
    by_attr = {}
    for req in active:
        by_attr.setdefault(req["attribute"], []).append(req)
    for attribute, reqs in by_attr.items():
        values = {r["value"] for r in reqs}
        if len(values) > 1:
            conflicts.append({"attribute": attribute, "requirements": reqs,
                              "values": sorted(values)})
    return conflicts


ALTERNATIVES = {
    "productivity": [
        ("AI call summaries + auto-disposition",
         "Draft the post-call summary/disposition for agent review; saves the "
         "~90s manual wrap-up per call (per product docs)."),
        ("Next-best-action prompts",
         "Suggest the next step during the call; higher build cost, needs "
         "call-transcript pipeline."),
        ("Smart callback scheduling",
         "Prioritise callbacks by promise-to-pay likelihood; no in-call AI."),
    ],
    "download": [
        ("CSV/Excel export with role-restricted access",
         "Matches audit workflows; needs PII controls per BR-4."),
        ("Scheduled emailed report",
         "No in-app download; weaker audit trail, PII in inboxes."),
        ("PDF snapshot export",
         "Tamper-evident for audits; not analysable in spreadsheets."),
    ],
    "default": [
        ("Minimal in-app capability",
         "Smallest change that addresses the stated problem."),
        ("Process/workaround change",
         "No build; documented workaround with owner and review date."),
    ],
}


def _alternatives_for(text):
    low = text.lower()
    for key, options in ALTERNATIVES.items():
        if key in low:
            return options
    return ALTERNATIVES["default"]


def generate_prd(issue, slots, decisions=None, requirements=None):
    title = issue["title"]
    alternatives = _alternatives_for(title + " " + slots.get("problem", ""))
    lines = [
        "# PRD: %s" % title,
        "",
        "## Problem",
        slots.get("problem") or title,
        "",
        "## Affected users",
        slots.get("users") or "To be confirmed with stakeholders.",
        "",
        "## Business impact & expected outcome",
        slots.get("impact") or "To be quantified before build.",
        "",
        "## Proposed solution (challenged)",
        "The request as stated was challenged during gathering: the underlying "
        "problem above — not the first proposed solution — is what this PRD "
        "commits to. Alternatives considered:",
    ]
    for name, desc in alternatives:
        lines.append("- **%s** — %s" % (name, desc))
    lines += [
        "",
        "## Scope",
        "- In scope: smallest end-to-end slice addressing the problem for the "
        "affected users.",
        "- Out of scope: anything not needed to measure the success metric.",
        "",
        "## Edge cases & open questions",
        "- Permissions/PII: who may access this, and is access audited (BR-4)?",
        "- Failure mode: what does the user see when the capability is down?",
        "- Rollout: pilot group vs all users; rollback plan.",
        "",
        "## Acceptance criteria",
        "- [ ] Affected users can complete the core task without engineering help.",
        "- [ ] Access is role-restricted and audited.",
        "- [ ] Failure states are explicit, never silent.",
        "",
        "## Success metrics",
        "- Primary: %s" % (slots.get("success_metric")
                           or "define a measurable metric before build"),
        "- Guardrail: no increase in related support tickets after rollout.",
        "",
        "## Stakeholder requirements on record",
    ]
    if requirements:
        for req in requirements:
            lines.append("- [%s] %s=%s — \"%s\" (status: %s)"
                         % (req["stakeholder"], req["attribute"], req["value"],
                            req["statement"], req["status"]))
    else:
        lines.append("- None recorded yet.")
    lines += ["", "## Decisions (preserved across versions)"]
    if decisions:
        for decision in decisions:
            lines.append("- %s" % decision)
    else:
        lines.append("- None yet. Agreed decisions will be carried forward "
                     "verbatim in every future version.")
    return "\n".join(lines)


def tickets_from_prd(store, issue_id, prd_version):
    """Create actionable engineering tickets from an approved PRD."""
    created = []
    specs = [
        ("Backend: implement core capability behind role checks",
         "Implement the PRD v%d core slice with RBAC + audit logging." % prd_version),
        ("Frontend: user flow + explicit failure states",
         "Build the UI flow from PRD v%d acceptance criteria." % prd_version),
        ("QA: acceptance tests + success-metric instrumentation",
         "Cover acceptance criteria; instrument the primary success metric."),
    ]
    for title, desc in specs:
        created.append(store.add_ticket(issue_id, title, desc))
    return created
