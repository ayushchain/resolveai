# Agensi listing draft (for Ayush's approval — not submitted)

**Title:** ResolveAI Triage — paste a vague internal request, get it owned end-to-end
**One-line value:** Your agent stops creating tickets and starts owning requests: it asks only the missing questions, classifies with a visible explanation, investigates bugs with evidence, drafts versioned PRDs, and follows up until the requester validates closure.
**Tags:** triage, bug-investigation, product-management, prd, incident, internal-tools, agent-workflow
**Suggested price:** $14.99 one-time (comprehensive workflow; Agensi guide: $5–15 typical, $20–50 comprehensive — start mid, raise after real reviews). Creator keeps 70%.

**What the buyer gets**
- The ResolveAI Triage skill (SKILL.md + references): full workflow for
  Claude Code / Codex / Cursor-style agents — context gathering without
  re-asking, explained classification (bug / feature / enhancement /
  config / duplicate), evidence-first bug investigation, versioned PRDs,
  stakeholder-conflict handling, follow-ups to validated closure,
  guardrails (human approval, RBAC, audit trail, honest metrics).
- A runnable open-source reference implementation
  (github.com/ayushchain/resolveai): Python standard library only, zero
  API keys, sandbox app, 5 demo scenarios, 38 unit tests, generated
  eval report, and a 55-second voice-over demo video (`demo/resolveai-demo.mp4`).

**Description:**
Paste a vague internal request — "dashboard numbers look wrong", "we need
AI for productivity", "fix this, calls stop after 7 PM" — and ResolveAI
owns it end-to-end: asks only the missing questions, classifies
bug/feature/enhancement/config/duplicate with a visible explanation,
investigates bugs with evidence before assigning anyone, refuses to
"fix" intentional compliance rules, drafts versioned PRDs, blocks
approval on stakeholder conflicts, and follows up until the requester
validates closure.

Measured, not marketed: classification tested on 2136 synthetic
authored tickets with misses listed -- 170/170 on a market-style
tuning set, 100/100 on an adversarial/Hinglish set after general
fixes, 82/90 = 91.1% on a second untouched set (config recall
0.80, prompting config-focused fixes), and 79/90 = 87.8% on a
third untouched set (enhancement recall 0.75, prompting
enhancement-focused fixes), 82/90 = 91.1% on a fourth
untouched set (duplicate recall 0.80, prompting duplicate-focused
fixes), 85/90 = 94.4% on a fifth untouched set (config recall 0.75,
prompting one comprehensive final-pass audit of every
category), 168/180 = 93.3% on a sixth untouched set (feature recall
0.82, prompting feature-focused fixes), 171/180 = 95.0% on a
seventh untouched set (prompting general families for its
9 misses), 177/180 = 98.3% on an eighth untouched set (bug
recall 0.92, prompting bug-boundary general families), and
175/180 = 97.2% on a ninth untouched set (5 boundary misses,
prompting general boundary families), 171/180 = 95.0% on a
tenth untouched set (enhancement recall 0.89, prompting one
comprehensive deep pass over every category), and
179/180 = 99.4% on a twelfth untouched set of 180 cases
written after that freeze and run once (duplicate
recall/precision 1.00, config recall 1.00,
enhancement and feature recall 1.00, bug recall 0.97; 1 miss
listed, not tuned on). Duplicate
precision 1.00, all 5 demo scenarios pass. Synthetic sets are a
smoke signal, not a production benchmark -- limits disclosed in the
skill references. No reviews yet; this is a new listing.

**Before submitting:** create Agensi account, Creator Mode on, payout
method (Stripe Connect or Zoneless USDC for India), upload
`resolveai-triage.zip`, security review 24–48h.
