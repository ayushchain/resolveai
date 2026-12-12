#!/usr/bin/env python3
"""ResolveAI server — Python standard library only.

Run:  python3 server.py            -> http://localhost:8000
Env:  PORT (default 8000), GEMINI_API_KEY / OPENAI_API_KEY (optional;
      without them the deterministic OfflineBrain handles everything).
"""
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from sandbox import db as sandbox_db
from agent import knowledge, llm, rbac
from agent.service import SCENARIOS, Service
from agent.store import Store

ROOT = os.path.dirname(os.path.abspath(__file__))
STATIC = os.path.join(ROOT, "static")

store = Store()
service = Service(store)


def ensure_sandbox():
    if not os.path.exists(sandbox_db.DEFAULT_PATH):
        sandbox_db.seed()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    # -- plumbing ---------------------------------------------------------
    def _send(self, code, body, content_type="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, default=str))

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode() or "{}")
        except json.JSONDecodeError:
            return {}

    # -- routes -------------------------------------------------------------
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path in ("/", "/index.html"):
                return self._send(200, open(os.path.join(STATIC, "index.html"), "rb").read(),
                                  "text/html; charset=utf-8")
            if path.startswith("/static/"):
                name = os.path.basename(path)
                full = os.path.join(STATIC, name)
                if not os.path.exists(full):
                    return self._json(404, {"error": "not found"})
                ctype = ("text/css" if name.endswith(".css") else
                         "application/javascript" if name.endswith(".js") else
                         "text/html")
                return self._send(200, open(full, "rb").read(), ctype)
            if path == "/api/health":
                return self._json(200, {"ok": True, "llm_provider": llm.active_provider(),
                                        "audit_chain_valid": store.verify_audit_chain()})
            if path == "/api/scenarios":
                return self._json(200, {"scenarios": SCENARIOS})
            if path == "/api/issues":
                return self._json(200, {"issues": store.list_issues()})
            if path.startswith("/api/issues/"):
                issue_id = int(path.split("/")[3])
                state = service.issue_state(issue_id)
                if state is None:
                    return self._json(404, {"error": "issue not found"})
                return self._json(200, state)
            if path == "/api/tickets":
                return self._json(200, {"tickets": store.tickets()})
            if path == "/api/followups":
                return self._json(200, {"followups": store.followups()})
            if path == "/api/audit":
                issue_id = parse_qs(parsed.query).get("issue", [None])[0]
                return self._json(200, {
                    "audit": store.audit_log(int(issue_id) if issue_id else None),
                    "chain_valid": store.verify_audit_chain()})
            if path == "/api/knowledge":
                return self._json(200, {"business_rules": knowledge.BUSINESS_RULES,
                                        "past_issues": knowledge.PAST_ISSUES,
                                        "product_docs": knowledge.PRODUCT_DOCS})
            if path == "/api/metrics":
                return self._json(200, {"llm": store.llm_metrics(),
                                        "provider": llm.active_provider()})
            return self._json(404, {"error": "not found"})
        except Exception as exc:
            return self._json(500, {"error": str(exc)})

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._body()
        role = body.get("role", "requester")
        user = body.get("user", role + "-user")
        try:
            if path == "/api/issues":
                result = service.create_issue(
                    body.get("message", ""), user=user, role=role,
                    scenario=body.get("scenario"))
                return self._json(201, result)
            if path.startswith("/api/issues/") and path.endswith("/message"):
                issue_id = int(path.split("/")[3])
                result = service.handle_message(issue_id, body.get("message", ""),
                                                user=user, role=role)
                return self._json(200, result)
            if path.startswith("/api/issues/") and path.endswith("/action"):
                issue_id = int(path.split("/")[3])
                params = {k: v for k, v in body.items()
                          if k not in ("action", "role", "user")}
                result = service.action(issue_id, body.get("action", ""),
                                        role, user, **params)
                return self._json(200, result)
            if path == "/api/followups/run":
                created = service.run_followups()
                return self._json(200, {"created": created,
                                        "followups": store.followups()})
            if path == "/api/reset":
                rbac.check(role, "reset_demo")
                for suffix in ("", "-wal", "-shm"):
                    for base in (store.path, sandbox_db.DEFAULT_PATH):
                        if os.path.exists(base + suffix):
                            os.remove(base + suffix)
                globals()["store"] = Store()
                globals()["service"] = Service(globals()["store"])
                sandbox_db.seed()
                return self._json(200, {"ok": True, "reset": True})
            return self._json(404, {"error": "not found"})
        except rbac.PermissionDenied as exc:
            return self._json(403, {"error": str(exc)})
        except PermissionError as exc:
            return self._json(403, {"error": str(exc)})
        except KeyError as exc:
            return self._json(404, {"error": str(exc)})
        except ValueError as exc:
            return self._json(400, {"error": str(exc)})
        except Exception as exc:
            return self._json(500, {"error": str(exc)})


def main():
    ensure_sandbox()
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("ResolveAI running at http://localhost:%d (LLM provider: %s)"
          % (port, llm.active_provider()))
    server.serve_forever()


if __name__ == "__main__":
    main()
