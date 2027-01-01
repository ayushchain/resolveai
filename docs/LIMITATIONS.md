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
   supports the dashboard boundary fix family; arbitrary code repair is
   out of scope for this reference implementation.
3. **Scenario 5 uses disclosed fault injection** for the first fix attempt
   (wrong +5h offset). The failure/recovery are real, but a naturally
   occurring wrong first fix would depend on the domain; the mechanism is
   labelled in the audit log and timeline.
4. **Conflict detection uses a small attribute ontology** (report format,
   access scope, data freshness). Contradictions outside it (e.g. budget,
   timelines in prose) are not auto-detected; both statements still land in
   the PRD for human review.
5. **Duplicate detection is TF-IDF + containment overlap over a small
   past-issue corpus, with synonym/Hinglish normalisation.** It is
   precise on the eval set but will miss paraphrases with little token
   overlap; embeddings would be the production upgrade.
6. **Classification accuracy is measured on synthetic authored cases**
   (2136 tickets across seventeen sets; see `eval/RESULTS.md`, including
   every miss). Fresh-domain and adversarial/Hinglish sets first
   scored 47/150 and 63/100, prompting general fixes; those sets are
   now tuning sets, not held-out benchmarks. A first untouched set
   scored 44/56 = 78.6% (enhancement recall 0.33), prompting
   classifier v2; a second untouched set written after v2 froze
   scored 82/90 = 91.1% (config recall 0.80), prompting
   config-focused general fixes; a third untouched set scored
   79/90 = 87.8% (enhancement recall 0.75), prompting
   enhancement-focused general fixes; a fourth untouched set
   scored 82/90 = 91.1% (duplicate recall 0.80), prompting
   duplicate-focused general fixes (synonym lookup before stemming,
   containment overlap, Hinglish recurrence, precision guard); a
   fifth untouched set scored 85/90 = 94.4% (config recall
   0.75), prompting one comprehensive final-pass audit of every
   category; a sixth untouched set of 180 cases written after
   that freeze scored 168/180 = 93.3% (feature recall 0.82),
   prompting feature-focused general fixes; a seventh untouched
   set of 180 cases scored 171/180 = 95.0%, prompting general
   families for its 9 misses (system looping/double-selling,
   capability questions, disorderly presentation,
   reschedule/rotate imperatives, explicit same-issue
   duplicates); an eighth untouched set scored 177/180 =
   98.3% (bug recall 0.92), prompting bug-boundary general
   families (conflict acceptance, stale records still shown,
   action past a deadline/cancellation boundary); a ninth
   untouched set scored 175/180 = 97.2% (5 boundary misses),
   prompting general boundary families (overlapping use of
   one physical resource, stuck reading, let-people
   capability, too dim to read, minimum age); a tenth
   untouched set of 180 cases scored 171/180 = 95.0%
   (enhancement recall 0.89), prompting one comprehensive
   deep pass over every category; a twelfth untouched set
   of 180 cases written after that freeze and run once
   scored 179/180 = 99.4% (duplicate recall/precision 1.00,
   config recall 1.00, enhancement and feature recall 1.00,
   bug recall 0.97; its 1 miss are listed and were
   not tuned on). Misses still happen
   because short tickets are genuinely ambiguous -- the same
   words ("overlapping", "roster", "accepts after closing")
   can describe a defect, a presentation flaw or an
   operational setting, and a rule engine cannot ask the
   reporter which they meant; the agent's missing-context
   questions and human feedback loop exist for exactly that.
   None of this is real customer data; treat it as a smoke signal,
   not a production benchmark.
7. **No real integrations.** Logs/DB/config/code are the sandbox's; there is
   no Jira/GitHub/Slack wiring, no auth provider (role is asserted per
   request for demo purposes — RBAC checks are real, identity proof is not),
   and merge/deploy after PR approval is a tracked human step.
8. **Follow-ups are generated on demand** (`POST /api/followups/run` / UI
   button), not by a background scheduler or notifications channel.
9. **LLM cost figures are estimates** (chars/4 token approximation, list
   prices in `agent/llm.py`), suitable for cost awareness, not billing.
10. **Single-process SQLite state.** Fine for demo use; production
    would need a real database, queueing for long investigations, and
    per-tenant isolation.

## Implemented vs not

Implemented end-to-end: requirement gathering, classification +
reclassification, bug investigation with tools/evidence/hypotheses/patch/
tests/PR/escalation, PRD generation + versioning + conflict handling +
approval + tickets, ownership/follow-ups/validation/reopen, knowledge base
+ duplicate detection + feedback learning, RBAC, audit chain, eval
framework, optional LLM with guardrail, all 5 demo scenarios.

Not implemented (deliberately, per above): real third-party integrations,
general-purpose code repair, embedding search, background scheduler,
production auth/deployment hardening.
