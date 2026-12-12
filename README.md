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

> Note: git identity in this repo is set to `Sarwjeet Kumar
> <sarwjeet.kumar@example.com>` — change it to your real name/email before
> pushing (`git config user.name "..."`, `git config user.email "..."`).

## Run it (<5 steps, zero installs — Python 3 standard library only)

```bash
python3 server.py          # -> http://localhost:8000
```

That's it. Open the URL, click a mandatory-scenario button (or type a problem),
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

## How the assignment maps to this implementation

| Assignment | Implementation |
|---|---|
| A. Requirement gathering | `agent/conversation.py` — slot extraction from whatever the user volunteers, dynamic next-question choice, vagueness challenged, answered slots never re-asked, sufficiency check before acting |
| B. Classification | `agent/classifier.py` — bug / feature / enhancement / config-operational / duplicate with signals, confidence, runner-up; re-classification on new evidence (Scenario 3) |
| C. Autonomous bug resolution | `agent/investigator.py` + `agent/tools.py` — reproduce, query logs/DB/config/code, ranked hypotheses with evidence, patch diff, tests on a working copy, PR artifact for human approval, escalation with full report. Never modifies production; ticket is not the default |
| D. Product requirement management | `agent/product.py` — PRD with problem/users/impact/alternatives/edge cases/acceptance criteria/metrics, versioning without overwriting, stakeholder approval, engineering tickets |
| E. Ownership & follow-ups | `agent/service.py` — ticket store, follow-up engine (pending approvals, missing info, status checks), requester validation, reopen on failure, hash-chained audit (`agent/store.py`) |
| F. Knowledge & learning | `agent/knowledge.py` — past issues, product docs, business-rules registry (BR-1…BR-4), TF-IDF duplicate detection, human-feedback learning in the classifier |
| Technical expectations | Persistent SQLite state across conversations, tool calling with contracts, RBAC (`agent/rbac.py`), human-in-the-loop approvals, failure handling + LLM guardrail, eval framework, latency/cost tracking |
| Sandbox sample app | `sandbox/` — mini collections platform: seeded UTC-vs-IST dashboard bug, compliance calling window, WhatsApp template failure, no report download |

### The 5 mandatory scenarios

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
eval/                evaluation framework + generated results
docs/                ARCHITECTURE, DECISION_LOG, LIMITATIONS, DEMO_SCRIPT
data/                runtime SQLite DBs (gitignored, auto-created/seeded)
```
