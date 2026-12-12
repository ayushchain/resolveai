# Known limitations & unresolved problems

Honest list — what this system does **not** do, and why.

1. **OfflineBrain is domain-scoped, not a general LLM.** Classification,
   slot extraction and investigation reasoning are transparent rules tuned to
   the collections sandbox (dashboard / dialer / WhatsApp / reports). A
   genuinely novel domain will be classified approximately and, if evidence
   is insufficient, escalated rather than solved. With a Gemini/OpenAI key,
   classification proposals improve, but investigation remains tool-driven
   over the sandbox.
2. **Investigation covers three sandbox domains deeply** (dashboard timezone,
   dialer compliance, WhatsApp template). Other bug reports get log checks +
   escalation with context, not autonomous fixes. Patch generation currently
   supports the dashboard boundary fix family; arbitrary code repair is out
   of scope for a 7-day build.
3. **Scenario 5 uses disclosed fault injection** for the first fix attempt
   (wrong +5h offset). The failure/recovery are real, but a naturally
   occurring wrong first fix would depend on the domain; the mechanism is
   labelled in the audit log and timeline.
4. **Conflict detection uses a small attribute ontology** (report format,
   access scope, data freshness). Contradictions outside it (e.g. budget,
   timelines in prose) are not auto-detected; both statements still land in
   the PRD for human review.
5. **Duplicate detection is TF-IDF over a small past-issue corpus.** It is
   precise on the eval set but will miss paraphrases with little token
   overlap; embeddings would be the production upgrade.
6. **Classification accuracy is measured on a 16-case labelled set**
   (see `eval/RESULTS.md`, including the one miss and why). That is a smoke
   signal, not a production benchmark.
7. **No real integrations.** Logs/DB/config/code are the sandbox's; there is
   no Jira/GitHub/Slack wiring, no auth provider (role is asserted per
   request for demo purposes — RBAC checks are real, identity proof is not),
   and merge/deploy after PR approval is a tracked human step.
8. **Follow-ups are generated on demand** (`POST /api/followups/run` / UI
   button), not by a background scheduler or notifications channel.
9. **LLM cost figures are estimates** (chars/4 token approximation, list
   prices in `agent/llm.py`), suitable for cost awareness, not billing.
10. **Single-process SQLite state.** Fine for demo/evaluation; production
    would need a real database, queueing for long investigations, and
    per-tenant isolation.

## Implemented vs not (assignment §7: communicate clearly)

Implemented end-to-end: requirement gathering, classification +
reclassification, bug investigation with tools/evidence/hypotheses/patch/
tests/PR/escalation, PRD generation + versioning + conflict handling +
approval + tickets, ownership/follow-ups/validation/reopen, knowledge base
+ duplicate detection + feedback learning, RBAC, audit chain, eval
framework, optional LLM with guardrail, all 5 mandatory scenarios.

Not implemented (deliberately, per above): real third-party integrations,
general-purpose code repair, embedding search, background scheduler,
production auth/deployment hardening.
