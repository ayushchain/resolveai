# Agensi listing draft (for Ayush's approval — not submitted)

**Title:** ResolveAI Triage — paste a vague internal request, get it owned end-to-end

**One-line value:** Your agent stops creating tickets and starts owning
requests: it asks only the missing questions, classifies with a visible
explanation, investigates bugs with evidence, drafts versioned PRDs, and
follows up until the requester validates closure.

**Tags:** triage, bug-investigation, product-management, prd, incident,
internal-tools, agent-workflow, hinglish

**Price:** $14.99 one-time — kept. Rationale: this is a comprehensive
workflow (skill + references + runnable reference implementation + eval
report + demo), above a single-prompt listing, but it has **no reviews
yet** and its hardest-set accuracy is 97.3% on synthetic data (below), so
pricing it in the $20–50 comprehensive band before any buyer validation
would over-claim. $14.99 sits at the top of Agensi's typical $5–15 band;
raise it only after real reviews. Creator keeps 70% (≈ $10.49 per sale
before any taxes/fees).

**Listing assets (local, regenerated 2027-01-01):**
- Poster: `demo/poster.png` (1600×1000, product + honest-numbers strip;
  no personal or college information)
- Demo video: `demo/resolveai-demo.mp4` (88s, 1280×720, voice-over;
  generated from live scenario output + `eval/results.json`)
- GIF preview: `demo/resolveai-demo.gif` (640×360)
- Upload package: `agensi/resolveai-triage.zip`

## Buyer-facing description

### The real problem

Internal requests don't arrive as clean tickets. They arrive messy —
Hinglish and English mixed, half the context missing: "dashboard numbers
look wrong", "we need AI for productivity", "fix this, calls stop after
7 PM". A duplicate follow-up reads like a fresh bug. A config or admin
change reads like a defect. An intentional compliance rule gets "fixed".
Generic triage prompts label the ticket and move on; nobody owns the
request to a validated outcome.

### What ResolveAI does instead

Paste the vague request and your agent owns it end-to-end:

- **Asks only what's missing** — context gathering without re-asking
  what the requester already said.
- **Classifies with a visible explanation** — bug / feature /
  enhancement / config-operational / duplicate, parsing intent structure
  (prior reference + continuation, administered object + directive/policy
  mood, capability + provision, presentation + arrangement) in both
  Hinglish and English, so you can see *why*, not just the label.
- **Investigates bugs with evidence** before assigning anyone — and
  refuses to "fix" intentional compliance rules; it reclassifies with
  evidence and opens an options ticket instead.
- **Drafts versioned PRDs** for features, with alternatives, acceptance
  criteria and success metrics. Stakeholder conflicts are preserved,
  never overwritten, and approval stays blocked until an explicit
  resolution is recorded.
- **Follows up to validated closure** — the requester confirms the
  outcome; the agent doesn't just close the ticket.
- **Learns from human corrections — bounded, not poisonable** — a
  correction teaches its distinctive tokens (gated on shared evidence,
  influence capped, latest correction wins), so paraphrases improve
  without one correction flipping unrelated requests. Verified in the
  eval: paraphrase generalises, unrelated stays, conflicts resolve.
- **Honest confidence** — weak/no-signal requests report low
  confidence (capped), never near-certain, so a human knows when to
  look closer instead of trusting a default.
- **Guardrails throughout:** human approval before any fix, RBAC, a
  hash-chained audit trail, and honest metrics (below).

### What you get

- The **ResolveAI Triage skill** (`SKILL.md` + references): the full
  workflow for Claude Code / Codex / Cursor-style agents.
- A **runnable open-source reference implementation**
  (github.com/ayushchain/resolveai): Python standard library only, zero
  API keys, one command to run, sandbox app, 5 demo scenarios, 41 unit
  tests (the single failure is the seeded sandbox bug, by design), a
  generated eval report, and the 89-second voice-over demo above — so
  you can verify the behaviour yourself before trusting it in your stack.

### Who it's for

- Teams whose internal/support requests arrive in messy Hinglish,
  English-mixed, or otherwise informal phrasing.
- Agent builders who want triage that owns outcomes — investigation,
  PRDs, conflict handling, validated closure — not just labelling.
- Anyone who wants guardrails (human approval, audit trail, disclosed
  limits) baked into an agent workflow rather than bolted on.

### Who it's not for

- You need a hosted SaaS helpdesk or a drop-in Zendesk/Jira replacement —
  this is an agent skill plus a reference implementation you run/adapt.
- You need guaranteed production accuracy on your own ticket stream —
  see the honest numbers below; validate on your data first.
- Your requests are already clean, structured, English-only tickets —
  simpler triage will do; ResolveAI's edge is messy phrasing.

### Measured, not marketed — read this before buying

Classification was tested on **4,116 synthetic authored tickets across
30 sets**. The honest headline is the hardest test: a brand-new
**twenty-fifth realistic untouched set** of 150 harder messy cases
(mostly Hinglish, some English-mixed, new domains/phrasing; labels fixed
before the first run, classifier frozen, run once, not tuned on) scored
**146/150 = 97.3%**.

- Per-category recall on that set: bug 0.97, duplicate 0.97,
  feature 1.00, config 1.00, **enhancement 0.93 — the weakest spot**
  (enhancement phrasing variants are where it still misses most).
- **Duplicate precision 1.00** on that set, duplicate recall 0.97.
- **All 4 misses are listed** in the eval report, not hidden.
- **Synthetic caveat:** every ticket is authored/synthetic, with intent
  structures similar to earlier sets — **not real customer data**.
  Real-world accuracy on your tickets will differ; treat these numbers
  as a smoke signal, not a production benchmark. Limits are disclosed in
  the skill references.
- All 5 demo scenarios pass end-to-end.
- **No reviews yet** — this is a new listing, priced accordingly.

Earlier history, for completeness (not the headline): clean untouched
sets scored up to 178/180 = 98.9%, but the first deliberately messy
realistic set scored only 70/150 = 46.7%; general messy-language fixes
followed each realistic set (fifteenth 128/150, sixteenth 67/150,
seventeenth 122/150, eighteenth 110/150, nineteenth 96/150, twentieth
144/150 = 96.0%, twenty-first 118/150 = 78.7%, twenty-second
137/150 = 91.3%, twenty-third 143/150 = 95.3%, twenty-fourth
145/150 = 96.7%), and each of those sets then became a tuning set. That
is exactly why the untouched twenty-fifth set above — not any clean or
tuning score — is the number to judge this listing by.

## Before submitting (internal checklist — not buyer-facing)

- [ ] Ayush approves this draft, price ($14.99) and poster/demo.
- [ ] Create Agensi account, Creator Mode on, payout method set up
      (Stripe Connect or Zoneless USDC for India).
- [ ] Upload `resolveai-triage.zip`, poster `demo/poster.png`, and demo
      `demo/resolveai-demo.mp4` (GIF as preview if supported).
- [ ] Security review 24–48h; nothing is submitted until Ayush says so.
