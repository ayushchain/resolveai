# ResolveAI — Autonomous AI Product & Engineering Agent

An AI-native platform that takes responsibility for internal product/engineering
requests end-to-end: it gathers context conversationally (no fixed questionnaire),
classifies the request with an explanation, investigates bugs against a real
sandbox application using tools (logs, DB, config, source code), proposes and
test-validates fixes as PR artifacts for human approval, behaves like a product
manager for feature requests (versioned PRDs, conflict handling, tickets), and
owns follow-ups until the requester validates closure. Every decision is written
to an append-only, hash-chained audit log.

**No API key required.** The platform runs end-to-end with a built-in
deterministic "OfflineBrain" (transparent rule/reasoning engine over the sandbox
domain). If `GEMINI_API_KEY` or `OPENAI_API_KEY` is set, the LLM may *propose*
classifications — output is schema-validated and discarded with fallback to the
offline brain on any invalid response. Latency and estimated cost are tracked
per call.

**Author:** Ayush Raj — NIT Patna (B.Tech + M.Tech dual degree, CSE)

## Who it is for

Internal product/engineering teams drowning in vague requests: "dashboard
numbers look wrong", "we need AI for productivity", "fix this, calls stop
after 7 PM". ResolveAI asks only the missing questions, classifies with a
visible explanation, investigates with evidence before assigning anyone,
and never silently fixes something that is actually a compliance rule.

## Measured results (offline, reproducible)

Run `python3 eval/run_eval.py` — numbers are generated, not hand-written:

- Classification, tested hard on 2136 synthetic authored tickets
  (not real customer data; every miss listed in `eval/RESULTS.md`):
  40/40 original+extended; 170/170 market-style tuning set
  (baseline 132/170 before its fixes); a fresh-domain held-out set
  first scored only 47/150 = 31.3%, exposing narrow keyword coverage
  -- after general fixes it is 150/150, now a tuning result; an
  adversarial/Hinglish set first scored 63/100, now 100/100 after
  general Hinglish/friction/admin fixes, also tuning; a first
  untouched set scored 44/56 = 78.6% (enhancement recall 0.33),
  prompting classifier v2 general fixes (present-tense friction,
  imperative admin operations, duplicate synonym normalisation;
  a trained Naive Bayes vote was tested and rejected -- it lowered
  accuracy); and a second untouched set scored 82/90 = 91.1%
  (config recall 0.80), prompting config-focused general fixes
  (administered rates/fees/quotas, zone/shift allocation, intake
  blocking); a third untouched set scored 79/90 = 87.8%
  (enhancement recall 0.75), prompting enhancement-focused general
  fixes (layout/ordering friction, visual-presentation friction,
  redundant effort, Hinglish size/visibility); a fourth untouched set
  scored 82/90 = 91.1% (duplicate recall 0.80), prompting
  duplicate-focused general fixes (synonym lookup before stemming,
  containment overlap, Hinglish recurrence, precision guard so fresh
  bugs resembling past issues are not swallowed); and a **fifth
  untouched set scored 85/90 = 94.4% (config recall 0.75),
  prompting one comprehensive final-pass audit of every category
  (allocation/hours/administered-value/only-role config;
  double-booking, forced-behaviour and data-loss defects;
  capability-absence features; layout imperatives); and a
  sixth untouched set of 180 cases scored 168/180 = 93.3%
  (feature recall 0.82 -- bare "need <noun>" / "ask for"
  phrasing), prompting feature-focused general fixes
  (people-subject need/ask-for capability requests, wish/question/
  let-users forms, form-asks friction narrowed to system
  subjects); a seventh untouched set of 180 cases scored
  171/180 = 95.0% (9 misses: system looping/double-selling read
  as friction, capability questions with novel subjects,
  disorderly presentation, reschedule/rotate imperatives,
  explicit same-issue duplicates), prompting general families
  for those; an eighth untouched set scored 177/180 = 98.3%
  (bug recall 0.92), prompting bug-boundary general families
  (conflict acceptance, stale records still shown, action past
  a deadline/cancellation boundary); a ninth untouched set
  scored 175/180 = 97.2% (5 boundary misses: overlapping use
  of one physical resource, stuck reading, let-people
  capability, too dim to read, minimum age), prompting
  general boundary families; a tenth untouched set scored
  171/180 = 95.0% (enhancement recall 0.89), prompting one
  comprehensive deep pass over every category (stuck-display
  defects, people ask-to / should-offer capability requests,
  hides-at-end / form-asks-every-visit / per-unit / truncation
  friction, move-to-slot / block-during-maintenance config);
  and an **twelfth untouched set of 180 cases, written after
  that freeze in fresh domains and run once, scored
  179/180 = 99.4%** (duplicate recall/precision 1.00, config recall 1.00, enhancement and feature recall 1.00, bug recall 0.97 -- 1 remaining miss listed, not tuned on). Synthetic sets
  are a smoke signal, not a production benchmark
  (see `docs/LIMITATIONS.md`).
- Demo: `demo/resolveai-demo.mp4` (55s with voice-over, generated
  from live scenario output by `demo/make_demo.py --voiceover`;
  GIF + poster + narration script alongside).
- Duplicate-detection precision: 1.00 on the eval cases.
- All 5 demo scenarios pass end-to-end; wrong-LLM-output guardrail and
  human-feedback learning checks pass.
- 38 unit tests; the single failure is the seeded sandbox bug the agent's
  patch is validated against (by design, explained below).

## Run it (<5 steps, zero installs — Python 3 standard library only)

```bash
python3 server.py          # -> http://localhost:8000
```

That's it. Open the URL, click a scenario button (or type a problem),
answer the agent's questions (suggestion chips help), switch roles to approve
PRDs/PRs, and watch classification, investigation evidence, PRD versions,
follow-ups and the audit log update live.

Optional LLM: `cp .env.example .env` and add a Gemini/OpenAI key.

## Tests & evaluation

```bash
python3 -m unittest discover -s tests -v   # sandbox + agent suites
python3 eval/run_eval.py                   # writes eval/results.json + RESULTS.md
```

Note: `tests.test_sandbox.test_dashboard_uses_ist_day_boundary` **fails on the
seeded sandbox bug by design** — that failing test is what the agent's fix is
validated against on a working copy (it passes after the patch). All other
tests pass; see `eval/RESULTS.md` for measured numbers.

## How it works

| Capability | Implementation |
|---|---|
| A. Requirement gathering | `agent/conversation.py` — slot extraction from whatever the user volunteers, dynamic next-question choice, vagueness challenged, answered slots never re-asked, sufficiency check before acting |
| B. Classification | `agent/classifier.py` — bug / feature / enhancement / config-operational / duplicate with signals, confidence, runner-up; re-classification on new evidence (Scenario 3) |
| C. Autonomous bug resolution | `agent/investigator.py` + `agent/tools.py` — reproduce, query logs/DB/config/code, ranked hypotheses with evidence, patch diff, tests on a working copy, PR artifact for human approval, escalation with full report. Never modifies production; ticket is not the default |
| D. Product requirement management | `agent/product.py` — PRD with problem/users/impact/alternatives/edge cases/acceptance criteria/metrics, versioning without overwriting, stakeholder approval, engineering tickets |
| E. Ownership & follow-ups | `agent/service.py` — ticket store, follow-up engine (pending approvals, missing info, status checks), requester validation, reopen on failure, hash-chained audit (`agent/store.py`) |
| F. Knowledge & learning | `agent/knowledge.py` — past issues, product docs, business-rules registry (BR-1…BR-4), TF-IDF duplicate detection, human-feedback learning in the classifier |
| Technical expectations | Persistent SQLite state across conversations, tool calling with contracts, RBAC (`agent/rbac.py`), human-in-the-loop approvals, failure handling + LLM guardrail, eval framework, latency/cost tracking |
| Sandbox sample app | `sandbox/` — mini collections platform: seeded UTC-vs-IST dashboard bug, compliance calling window, WhatsApp template failure, no report download |

### Demo scenarios

Use the scenario buttons in the UI (they seed the conversation; the agent does
the real work):

1. **Ambiguous Bug** — "dashboard showing incorrect numbers" → questions →
   reproduction (₹53,949 shown vs ₹66,449 true IST total) → hypotheses
   (timezone supported; stale cache and duplicates refuted with evidence) →
   patch → tests pass on working copy → PR artifact.
2. **Ambiguous Requirement** — "We need AI to improve agent productivity" →
   vagueness challenged → problem/users/impact gathered → PRD with alternatives
   and success metrics, no unsupported assumptions baked in.
3. **Incorrect Initial Classification** — "cannot call after 7 PM, fix this" →
   starts as apparent bug → evidence (compliance-flagged config, BR-1, dialer
   logs) → reclassified config/compliance, no fix attempted, options ticket.
   Compliance config changes are refused for every role, with explanation.
4. **Conflicting Information** — download-reports PRD; stakeholder A: "PDF
   only", stakeholder B: "Excel/CSV, PDF useless" → conflict flagged, both
   preserved, approval blocked → explicit resolution (choose / support both) →
   new PRD version carrying the decision → approval → tickets.
5. **Failed Autonomous Resolution** — disclosed fault injection: first fix
   attempt uses a wrong +5h offset → sandbox tests genuinely fail → agent
   revisits the hypothesis (IST is +5:30) → corrected patch → tests pass → PR.

## Demo walkthrough (5 minutes)

1. `python3 server.py`, open http://localhost:8000.
2. Click **Scenario 1**, answer with the suggestion chips / one rich sentence
   ("whole team, since this morning, reconciliation blocked"). Show the
   investigation timeline, evidence numbers and PR diff. Switch role to
   **engineer**, approve the PR; switch to **requester**, validate closure.
3. Click **Scenario 3** — show classification history bug → config/compliance.
4. Click **Scenario 4** — as stakeholder, add the two conflicting requirements
   (type them in chat), show approval blocked, resolve "support both", approve.
5. Click **Scenario 5** — show the FAILED test step and hypothesis revision.
6. Show the audit log + "Run follow-ups"; mention `eval/RESULTS.md` numbers.

See `docs/DEMO_SCRIPT.md` for the recordable video script.

## Project layout

```
server.py            stdlib HTTP server + JSON API
agent/               conversation, classifier, investigator, tools, product,
                     knowledge, rbac, llm, store (audit), service
sandbox/             sample collections app (dashboard/dialer/whatsapp/reports)
static/              vanilla JS/CSS single-page frontend
tests/               unittest suites (sandbox + agent)
eval/                evaluation framework + generated results + market set
demo/                generated demo video/GIF/poster + generator
docs/                ARCHITECTURE, DECISION_LOG, LIMITATIONS, DEMO_SCRIPT
data/                runtime SQLite DBs (gitignored, auto-created/seeded)
```
