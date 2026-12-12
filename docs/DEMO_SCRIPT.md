# Demonstration video script (target: 4–5 minutes)

Record at 1080p, browser full-screen. Before recording: `python3 server.py`,
open http://localhost:8000, click **Reset demo** for a clean state.

## Shot list & narration

**0:00 — Intro (15s).** Show the UI.
> "ResolveAI is an autonomous product and engineering agent. A user describes
> a problem in plain language; the agent gathers context, classifies it,
> investigates or writes a PRD, and owns it to closure. It runs with zero API
> keys — deterministic offline brain — and optionally uses Gemini or OpenAI
> with schema validation and fallback."

**0:15 — Scenario 1: ambiguous bug (75s).** Click *1. Ambiguous Bug*. Point at
the classification card (bug, confidence, signals) and the clarifying question.
Reply: "The whole collections team sees it. Since this morning the total is
lower than our manual sum, and month-end reconciliation is blocked."
> "It challenged the vague report instead of guessing. With enough context it
> investigated: dashboard shows ₹53,949, true IST total is ₹66,449 — exactly
> the ₹12,500 payment made at 00:15 IST. Hypotheses: timezone boundary
> supported; stale cache and duplicate counting refuted with evidence. It
> proposed a patch, ran the sandbox tests on a working copy — they pass —
> and created a PR for human approval. Production is never touched."
Switch role to **engineer**, click *Approve PR*. Switch to **requester**,
click *Validate: fixed*.

**1:30 — Scenario 3: wrong initial classification (45s).** Click *3*. Reply:
"All agents are affected since yesterday; agents cannot finish their call lists."
> "It started as an apparent bug. Evidence — compliance-flagged config, rule
> BR-1, dialer logs — shows the 7 PM block is the intentional compliance
> calling window. It reclassified to config/compliance, attempted no fix, and
> created an options ticket. Compliance config can't be changed through the
> platform by any role."

**2:15 — Scenario 2 + 4: requirement & conflict (75s).** Click *2*. Show the
vagueness challenge; reply with users/impact; show PRD v1 (alternatives,
metrics). Then click *4*, answer context, switch to **stakeholder**, type
"Reports must download as PDF only, for compliance." Then again as stakeholder:
"We need Excel/CSV downloads; PDF is useless for analysis."
> "Conflict detected. Both statements preserved, nothing overwritten, approval
> blocked." Click *Support both*, then *Approve PRD* — show tickets created
> and PRD versions preserved.

**3:30 — Scenario 5: failed fix & recovery (45s).** Click *5*, same reply as
Scenario 1. Scroll the timeline to *Tests FAILED*.
> "First fix attempt used +5 hours — tests genuinely fail. The agent revisits
> its assumption: IST is +5:30. Corrected patch, tests pass, PR created. If it
> still failed, it would escalate with the full report instead of shipping."

**4:15 — Ownership, audit, eval (30s).** Click *Run follow-ups*, show
follow-ups panel and audit log with hash chain.
> "Every decision is in an append-only, hash-chained audit log. Evaluation:
> classification accuracy, duplicate precision, redundant-question and
> broken-LLM guardrail checks, and all five scenarios — measured in
> eval/RESULTS.md. Limitations are documented honestly in docs/LIMITATIONS.md."

**4:45 — Close (10s).**
> "Working end-to-end, standard library only, one command to run. Thank you."
