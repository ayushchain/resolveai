"""Persistent platform state (SQLite) + append-only audit log.

Every decision/action the agent takes is written to `audit` with a hash
chain (each row hashes the previous row's hash + its own content), so the
history is tamper-evident. There is deliberately no update/delete path for
audit rows anywhere in the codebase.
"""
import hashlib
import json
import os
import sqlite3
import time

DEFAULT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "resolveai.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (
    id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT, status TEXT,
    classification TEXT, confidence REAL, slots TEXT DEFAULT '{}',
    requester TEXT, scenario TEXT, created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, sender TEXT,
    role TEXT, text TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS classifications (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, class TEXT,
    confidence REAL, explanation TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, actor TEXT,
    action TEXT, detail TEXT, reasoning TEXT, prev_hash TEXT, hash TEXT,
    created_at REAL);
CREATE TABLE IF NOT EXISTS artifacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, kind TEXT,
    title TEXT, body TEXT, status TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS prds (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, version INTEGER,
    body TEXT, status TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS requirements (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, stakeholder TEXT,
    attribute TEXT, value TEXT, statement TEXT, status TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, title TEXT,
    description TEXT, status TEXT, assignee_role TEXT, blockers TEXT,
    created_at REAL, updated_at REAL);
CREATE TABLE IF NOT EXISTS followups (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, kind TEXT,
    target TEXT, message TEXT, status TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT, issue_id INTEGER, text TEXT,
    wrong_class TEXT, correct_class TEXT, created_at REAL);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, provider TEXT, purpose TEXT,
    latency_ms REAL, est_cost_usd REAL, ok INTEGER, detail TEXT, created_at REAL);
"""


class Store:
    def __init__(self, path=None):
        self.path = path or DEFAULT_PATH
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    # -- issues ---------------------------------------------------------
    def create_issue(self, title, requester, scenario=None):
        now = time.time()
        cur = self.conn.execute(
            "INSERT INTO issues (title, status, requester, scenario, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?)", (title, "gathering", requester, scenario, now, now))
        self.conn.commit()
        return cur.lastrowid

    def get_issue(self, issue_id):
        row = self.conn.execute("SELECT * FROM issues WHERE id=?", (issue_id,)).fetchone()
        return dict(row) if row else None

    def list_issues(self):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM issues ORDER BY id DESC").fetchall()]

    def update_issue(self, issue_id, **fields):
        fields["updated_at"] = time.time()
        cols = ", ".join("%s=?" % k for k in fields)
        self.conn.execute("UPDATE issues SET %s WHERE id=?" % cols,
                          list(fields.values()) + [issue_id])
        self.conn.commit()

    def add_message(self, issue_id, sender, role, text):
        self.conn.execute(
            "INSERT INTO messages (issue_id, sender, role, text, created_at)"
            " VALUES (?,?,?,?,?)", (issue_id, sender, role, text, time.time()))
        self.conn.commit()

    def messages(self, issue_id):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM messages WHERE issue_id=? ORDER BY id", (issue_id,)).fetchall()]

    def record_classification(self, issue_id, cls, confidence, explanation):
        self.conn.execute(
            "INSERT INTO classifications (issue_id, class, confidence, explanation, created_at)"
            " VALUES (?,?,?,?,?)", (issue_id, cls, confidence, explanation, time.time()))
        self.conn.commit()
        self.update_issue(issue_id, classification=cls, confidence=confidence)

    def classifications(self, issue_id):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM classifications WHERE issue_id=? ORDER BY id",
            (issue_id,)).fetchall()]

    # -- audit (append-only, hash-chained) -------------------------------
    def audit(self, issue_id, actor, action, detail, reasoning=""):
        prev = self.conn.execute(
            "SELECT hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = prev["hash"] if prev else "GENESIS"
        now = time.time()
        payload = "|".join([prev_hash, str(issue_id), actor, action, detail,
                            reasoning, str(now)])
        digest = hashlib.sha256(payload.encode()).hexdigest()
        self.conn.execute(
            "INSERT INTO audit (issue_id, actor, action, detail, reasoning,"
            " prev_hash, hash, created_at) VALUES (?,?,?,?,?,?,?,?)",
            (issue_id, actor, action, detail, reasoning, prev_hash, digest, now))
        self.conn.commit()
        return digest

    def audit_log(self, issue_id=None):
        if issue_id is None:
            rows = self.conn.execute("SELECT * FROM audit ORDER BY id").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM audit WHERE issue_id=? ORDER BY id", (issue_id,)).fetchall()
        return [dict(r) for r in rows]

    def verify_audit_chain(self):
        prev = "GENESIS"
        for row in self.audit_log():
            payload = "|".join([row["prev_hash"], str(row["issue_id"]), row["actor"],
                                row["action"], row["detail"], row["reasoning"],
                                str(row["created_at"])])
            if row["prev_hash"] != prev:
                return False
            if hashlib.sha256(payload.encode()).hexdigest() != row["hash"]:
                return False
            prev = row["hash"]
        return True

    # -- artifacts / prds / requirements / tickets / followups -----------
    def add_artifact(self, issue_id, kind, title, body, status="pending"):
        cur = self.conn.execute(
            "INSERT INTO artifacts (issue_id, kind, title, body, status, created_at)"
            " VALUES (?,?,?,?,?,?)", (issue_id, kind, title, body, status, time.time()))
        self.conn.commit()
        return cur.lastrowid

    def artifacts(self, issue_id):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM artifacts WHERE issue_id=? ORDER BY id", (issue_id,)).fetchall()]

    def set_artifact_status(self, artifact_id, status):
        self.conn.execute("UPDATE artifacts SET status=? WHERE id=?", (status, artifact_id))
        self.conn.commit()

    def add_prd(self, issue_id, body, status="draft"):
        row = self.conn.execute(
            "SELECT COALESCE(MAX(version),0) AS v FROM prds WHERE issue_id=?",
            (issue_id,)).fetchone()
        version = row["v"] + 1
        self.conn.execute(
            "INSERT INTO prds (issue_id, version, body, status, created_at)"
            " VALUES (?,?,?,?,?)", (issue_id, version, body, status, time.time()))
        self.conn.commit()
        return version

    def prds(self, issue_id):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM prds WHERE issue_id=? ORDER BY version", (issue_id,)).fetchall()]

    def set_prd_status(self, issue_id, version, status):
        self.conn.execute("UPDATE prds SET status=? WHERE issue_id=? AND version=?",
                          (status, issue_id, version))
        self.conn.commit()

    def add_requirement(self, issue_id, stakeholder, attribute, value, statement):
        cur = self.conn.execute(
            "INSERT INTO requirements (issue_id, stakeholder, attribute, value,"
            " statement, status, created_at) VALUES (?,?,?,?,?,?,?)",
            (issue_id, stakeholder, attribute, value, statement, "active", time.time()))
        self.conn.commit()
        return cur.lastrowid

    def requirements(self, issue_id):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM requirements WHERE issue_id=? ORDER BY id",
            (issue_id,)).fetchall()]

    def set_requirement_status(self, req_id, status):
        self.conn.execute("UPDATE requirements SET status=? WHERE id=?", (status, req_id))
        self.conn.commit()

    def add_ticket(self, issue_id, title, description, assignee_role="engineer",
                   blockers=""):
        now = time.time()
        cur = self.conn.execute(
            "INSERT INTO tickets (issue_id, title, description, status, assignee_role,"
            " blockers, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (issue_id, title, description, "open", assignee_role, blockers, now, now))
        self.conn.commit()
        return cur.lastrowid

    def tickets(self, issue_id=None):
        if issue_id is None:
            rows = self.conn.execute("SELECT * FROM tickets ORDER BY id DESC").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM tickets WHERE issue_id=? ORDER BY id", (issue_id,)).fetchall()
        return [dict(r) for r in rows]

    def set_ticket_status(self, ticket_id, status, blockers=None):
        if blockers is None:
            self.conn.execute("UPDATE tickets SET status=?, updated_at=? WHERE id=?",
                              (status, time.time(), ticket_id))
        else:
            self.conn.execute(
                "UPDATE tickets SET status=?, blockers=?, updated_at=? WHERE id=?",
                (status, blockers, time.time(), ticket_id))
        self.conn.commit()

    def add_followup(self, issue_id, kind, target, message):
        cur = self.conn.execute(
            "INSERT INTO followups (issue_id, kind, target, message, status, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (issue_id, kind, target, message, "pending", time.time()))
        self.conn.commit()
        return cur.lastrowid

    def followups(self, issue_id=None):
        if issue_id is None:
            rows = self.conn.execute(
                "SELECT * FROM followups ORDER BY id DESC").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM followups WHERE issue_id=? ORDER BY id",
                (issue_id,)).fetchall()
        return [dict(r) for r in rows]

    # -- feedback / llm metrics ------------------------------------------
    def add_feedback(self, issue_id, text, wrong_class, correct_class):
        self.conn.execute(
            "INSERT INTO feedback (issue_id, text, wrong_class, correct_class, created_at)"
            " VALUES (?,?,?,?,?)", (issue_id, text, wrong_class, correct_class, time.time()))
        self.conn.commit()

    def feedback(self):
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM feedback ORDER BY id").fetchall()]

    def log_llm_call(self, provider, purpose, latency_ms, est_cost_usd, ok, detail):
        self.conn.execute(
            "INSERT INTO llm_calls (provider, purpose, latency_ms, est_cost_usd, ok,"
            " detail, created_at) VALUES (?,?,?,?,?,?,?)",
            (provider, purpose, latency_ms, est_cost_usd, 1 if ok else 0, detail,
             time.time()))
        self.conn.commit()

    def llm_metrics(self):
        rows = [dict(r) for r in self.conn.execute(
            "SELECT * FROM llm_calls ORDER BY id").fetchall()]
        total_cost = sum(r["est_cost_usd"] for r in rows)
        avg_latency = (sum(r["latency_ms"] for r in rows) / len(rows)) if rows else 0.0
        return {"calls": len(rows), "avg_latency_ms": round(avg_latency, 2),
                "total_est_cost_usd": round(total_cost, 6),
                "failures": sum(1 for r in rows if not r["ok"]), "recent": rows[-10:]}
