# Decision log

Approaches considered, rejected and implemented — with reasoning.

## 1. Stack: Python standard library only
- **Considered:** FastAPI + React; Node/Express; LangChain-style agent framework.
- **Chosen:** Python 3 stdlib (`http.server`, `sqlite3`, `urllib`, `unittest`)
  + vanilla JS. Zero pip installs means the evaluator can run it anywhere with
  one command, and every line is explainable in a live discussion. The
  assignment says "how you solve the problem, not how many frameworks".
- **Trade-off:** hand-rolled routing/ORM; acceptable at this scale.

## 2. Brain: deterministic OfflineBrain + optional LLM proposals
- **Considered:** LLM-only agent (needs a paid key; non-deterministic demos);
  pure rules with no LLM path.
- **Chosen:** a transparent rule/reasoning engine over the sandbox domain as
  the default, with Gemini/OpenAI as *proposal* sources when a key exists.
  LLM output is schema-validated, confidence-gated, audited on rejection, and
  falls back to the offline brain — which also demonstrates "what happens when
  the AI produces an incorrect response" (see `mock_broken` in evals).
- **Trade-off:** OfflineBrain is domain-scoped, not a general LLM (stated in
  LIMITATIONS). In exchange: reproducible demos, zero cost, explainable
  classifications with fired signals.

## 3. Sandbox with real seeded conditions
- **Considered:** mocking investigation results; connecting to a real app.
- **Chosen:** a mini collections platform containing a genuine UTC-vs-IST
  dashboard bug, a compliance calling window, and an unapproved WhatsApp
  template. Findings are earned from evidence (reproduction numbers, logs,
  config, code), and the fix is validated by a test that fails before and
  passes after the patch.
- **Trade-off:** investigation domains are the sandbox's; unknown domains
  escalate honestly instead of fabricating a fix.

## 4. Fix = patch + tests on a working copy + PR artifact
- **Considered:** auto-applying fixes; only suggesting fixes in prose.
- **Chosen:** diff artifact, tests run on a throwaway copy, human engineer
  approval before anything is "merged". Directly implements "must not make
  unauthorised production changes" while still resolving autonomously.
- **Trade-off:** merge/deploy remains a human step (tracked as a ticket).

## 5. Scenario 5 via disclosed fault injection
- **Considered:** hoping the first fix fails; scripting a fake failure.
- **Chosen:** the scenario arms a wrong first patch (+5h instead of +5:30).
  The test failure is real, the hypothesis revision is real, the recovery is
  real — and the injection is disclosed in the audit log, UI timeline and
  docs. Evaluators "may deliberately introduce failures"; this is the same
  mechanism, owned openly.

## 6. PRDs: versioned, decisions carried forward, conflicts block approval
- **Considered:** editing one PRD document in place; last-writer-wins.
- **Chosen:** every change creates a new version; stakeholder requirements
  are stored as attribute/value statements; contradictions are detected,
  both sides preserved, approval blocked until explicit resolution
  (choose one or support both); superseded statements are marked, not deleted.

## 7. Classification: scored signals + rules registry + TF-IDF + feedback
- **Considered:** LLM-only classification; single keyword matching.
- **Chosen:** weighted signal scoring with explanation and runner-up,
  business-rules consultation (BR-1 nudges calling complaints toward
  config/compliance, confirmed later by investigation), TF-IDF duplicate
  detection over past issues, and token-weight adjustments learned from human
  corrections. Measured in `eval/` (accuracy, duplicate precision, feedback
  learning before/after).

## 8. Audit: append-only hash chain in SQLite
- **Considered:** plain log table; external observability stack.
- **Chosen:** every decision/action hashed with the previous row's hash —
  tamper-evident history with zero infrastructure, verifiable via API.

## 9. RBAC enforced server-side; compliance config refused for all roles
- **Considered:** UI-only role hiding; admin override for everything.
- **Chosen:** permission checks in the service layer; compliance-flagged
  config cannot be changed through the platform by anyone, with an
  explanation and an outside-platform review path — because BR-1 is a
  compliance rule, not a preference.
