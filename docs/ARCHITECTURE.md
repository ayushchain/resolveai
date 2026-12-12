# Architecture

## Components

```
Browser (static/ vanilla JS)
   │  JSON over HTTP
server.py  (stdlib http.server, ThreadingHTTPServer)
   │
agent/service.py        orchestration: lifecycle, actions, follow-up engine
   ├── agent/conversation.py   slot extraction, dynamic questions, sufficiency
   ├── agent/classifier.py     OfflineBrain classification + feedback learning
   ├── agent/llm.py            optional Gemini/OpenAI proposals, schema
   │                           validation, latency/cost tracking, fallback
   ├── agent/investigator.py   evidence → hypotheses → patch → tests → PR /
   │                           reclassify / escalate
   ├── agent/tools.py          tool-calling layer (only path to the sandbox)
   ├── agent/product.py        PRD generation/versioning, conflicts, tickets
   ├── agent/knowledge.py      past issues, docs, business rules, TF-IDF
   ├── agent/rbac.py           role permissions, enforced server-side
   └── agent/store.py          SQLite state + append-only hash-chained audit
sandbox/                sample collections app the agent investigates
   ├── db.py            schema + deterministic seed (simulated 20:30 IST)
   ├── dashboard.py     seeded UTC-vs-IST day-boundary bug
   ├── dialer.py        compliance calling window 09:00–19:00 IST
   ├── whatsapp.py      unapproved-template send failures
   └── reports.py       dashboard-only reporting (no download feature)
```

## Data flow (bug path)

1. User describes a problem → issue created, classified with explanation,
   slots extracted, missing context asked dynamically.
2. When sufficient (actual + scope + impact for bugs), the investigator
   reproduces the issue by calling sandbox functions, then gathers evidence
   via tools: `query_logs`, `query_db` (SELECT-only guard), `read_config`,
   `search_code`.
3. Hypotheses are ranked with supporting/refuting evidence (e.g. timezone
   boundary vs stale cache vs duplicate counting — each checked against data).
4. `propose_patch` emits a unified diff; `run_tests` applies it to a
   throwaway working copy and runs the sandbox unittest suite.
5. Pass → PR artifact awaiting engineer approval (production never touched).
   Fail → hypothesis revision + one corrected retry, else escalation with the
   full investigation report. Compliance evidence → reclassification, no fix.
6. Engineer approves → requester validates → closed, or reopened. Follow-up
   engine tracks pending approvals/info/tickets throughout.

## State model

SQLite (`data/resolveai.db`, auto-created): `issues` (status, classification,
slots JSON), `messages`, `classifications` (full history), `artifacts`
(PR/config-change/escalation/investigation), `prds` (versioned),
`requirements` (stakeholder statements + status), `tickets`, `followups`,
`feedback`, `llm_calls`, `audit`.

Issue statuses: `gathering → investigating → awaiting_pr_approval →
awaiting_validation → closed | reopened`; product path:
`gathering → awaiting_prd_approval → (conflict) → in_delivery`;
plus `duplicate`, `escalated`, `resolved_explained`.

## Tool contract

Each tool is a named function with a declared contract (`TOOL_CONTRACTS` in
`agent/tools.py`); every call is recorded in the investigation timeline and
audit log. Guards: `query_db` rejects non-SELECT/multi-statement SQL;
`propose_patch` only diffs; `run_tests` only touches a temp working copy;
config changes go through RBAC and compliance-flagged keys are refused for
all roles.

## Guardrails

- **Human-in-the-loop:** PRs, config changes and PRDs require role-correct
  human approval; the agent never applies production changes.
- **LLM guardrail:** LLM output is a *proposal*; strict schema validation,
  confidence gate, audit on rejection, deterministic offline fallback.
  `LLM_PROVIDER=mock_broken` demonstrates this in evals.
- **Auditability:** append-only audit with SHA-256 hash chain
  (`verify_audit_chain`, exposed at `/api/health` and `/api/audit`).
- **Failure handling:** tool errors/timeouts escalate with evidence gathered
  so far instead of guessing; invalid LLM output degrades to OfflineBrain.
- **RBAC:** requester / stakeholder / engineer / admin, checked server-side
  on every action (403 with explanation on denial).
- **Cost/latency awareness:** every LLM call logs latency + estimated cost
  (token approximation, configurable price table — labelled estimates);
  offline mode is zero-cost and sub-second.

## API

`GET /api/health|scenarios|issues|issues/{id}|tickets|followups|audit|knowledge|metrics`
`POST /api/issues`, `POST /api/issues/{id}/message`,
`POST /api/issues/{id}/action` (`approve_prd`, `resolve_conflict`,
`approve_pr`, `validate_resolution`, `feedback`, `change_config`),
`POST /api/followups/run`, `POST /api/reset`.
