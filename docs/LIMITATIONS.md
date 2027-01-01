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
   (4116 tickets across thirty sets; see `eval/RESULTS.md`, including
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
   deep pass over every category; an eleventh untouched
   set scored 172/180 = 95.6% (feature recall 0.86),
   prompting general families for people ask-to capability
   verbs, lists-below ordering and per-unit price
   presentation; a twelfth untouched set first scored
   179/180 = 99.4% (1 miss: a playlist repeating the same
   song all evening read as enhancement), prompting a
   general content-loop family, so it is now a tuning set
   at 180/180; a thirteenth untouched set of 180 clean
   fresh-domain cases written after that freeze and run
   once scored 178/180 = 98.9% (2 misses listed, not
   tuned on); and a fourteenth realistic untouched set
   of 150 deliberately messy cases (Hinglish, typos,
   fragments, ambiguous wording; labels fixed before
   first run, classifier frozen) scored only
   70/150 = 46.7% (bug recall 0.90, feature 0.57,
   config 0.53, enhancement 0.33, duplicate 0.00;
   all 80 misses listed). a fifteenth realistic set of 150 messy cases, written after that freeze and run once, scored 128/150 = 85.3% (enhancement recall 0.57; general Hinglish friction/admin/capability fixes followed, so it is now a tuning set rerun at 150/150); and a sixteenth realistic set of 150 messy, almost entirely Hinglish cases, written after that freeze and run once, scored only 67/150 = 44.7% (bug recall 0.93, duplicate 0.50, feature 0.30, config 0.27, enhancement 0.23; 83 misses listed); general Hinglish grammar/verb-family and English-mixed fixes followed, so it is now a tuning set rerun at 150/150; and a seventeenth realistic set of 150 messy cases, mostly Hinglish with some English-mixed, written after that freeze and run once, scored 122/150 = 81.3% (bug recall 0.97, feature 0.90, config 0.83, enhancement 0.80, duplicate 0.57; 28 misses listed); general duplicate-recurrence and both-language fixes followed, so it is now a tuning set rerun at 150/150; and an eighteenth realistic set of 150 messy cases, written after that freeze and run once, scored 110/150 = 73.3% (duplicate recall 0.40, enhancement 0.60; general duplicate/presentation/capability/admin fixes in both languages followed, so it is now a tuning set rerun at 150/150); and a nineteenth realistic set of 150 messy cases, written after that freeze and run once, scored 96/150 = 64.0% (config recall 0.33, duplicate 0.23; grammar/intent-structure fixes followed -- prior-reference + continuation for duplicate follow-ups, administered object + directive/policy mood for config changes, capability object + provision mood for features, presentation object + arrangement for enhancements -- so it is now a tuning set rerun at 150/150); and a twentieth realistic set of 150 messy cases, mostly Hinglish with some English-mixed as real users write, written after that freeze and run once, scored 144/150 = 96.0% (bug recall 0.97, feature 0.97, enhancement 0.87, config 1.00, duplicate 1.00; 6 misses listed); general presentation-element + comparative/format/visibility directive, double-deduction and beforehand-information fixes were motivated by it, so it is now a tuning set rerun at 150/150; and a twenty-first realistic set of 150 harder messy cases, written after that freeze and run once, scored 118/150 = 78.7% (enhancement recall 0.57; general separation/spacing/ordering/plain-language enhancement, pending-case duplicate, administered charge/daam/zimmedari/route config and capability-question feature grammar in both languages followed, so it is now a tuning set rerun at 150/150); and a twenty-second realistic set of 150 harder messy cases, written after that freeze and run once, scored 137/150 = 91.3% (duplicate recall 0.83; general prior-speech/already-open duplicate, capability-noun provision feature, schedule-cutoff config and address-readability enhancement grammar in both languages followed, so it is now a tuning set rerun at 150/150); and a twenty-third realistic set of 150 harder messy cases, written after that freeze and run once, scored 143/150 = 95.3% (feature recall 0.90; general preview-before-commit feature, catalogue-adjacency enhancement, board-replacement config and long-running/shared-trouble duplicate grammar in both languages, plus bounded distinctive-token feedback learning, followed, so it is now a tuning set rerun at 150/150); and a twenty-fourth realistic set of 150 harder messy cases, mostly Hinglish with some English-mixed as real users write, written after that freeze and run once, scored 145/150 = 96.7% (bug recall 1.00, feature 0.97, enhancement 0.97, config 0.90, duplicate 1.00; 5 misses listed); general administered-money (advance/keemat/katauti/seema) config, self-service pause/reschedule feature, amount-display enhancement grammar in both languages and calibrated weak-signal confidence followed, so it is now a tuning set rerun at 150/150; and a brand-new twenty-fifth realistic untouched set of 150 harder messy cases, mostly Hinglish with some English-mixed as real users write, new domains/phrasing, written after that freeze and run once, scored **146/150 = 97.3%** (bug recall 0.97, feature 1.00, enhancement 0.93, config 1.00, duplicate 0.97; 4 misses listed, not tuned on). That twenty-fifth-set number -- not the clean-set scores -- is the honest headline for messy Hinglish/English-mixed tickets; enhancement phrasing variants remain weakest, and the set is still authored/synthetic with intent structures similar to earlier sets, not real customer data, so real-world accuracy will differ. Clean-set scores overstate messy performance.
   Misses still happen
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
