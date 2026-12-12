"""Tool-calling layer: the only way the agent touches the sandbox.

Each tool is a named, auditable function with a declared contract. The
investigator records every call (tool, arguments, result summary) into the
issue timeline and audit log. query_db enforces a read-only SQL guard;
propose_patch only ever produces a diff artifact applied to a throwaway
working copy — production code is never modified by the agent.
"""
import difflib
import os
import re
import shutil
import subprocess
import sys
import tempfile

from sandbox import dashboard, db as sandbox_db, dialer, whatsapp

ROOT = os.path.join(os.path.dirname(__file__), "..")
SANDBOX_DIR = os.path.join(ROOT, "sandbox")

TOOL_CONTRACTS = {
    "query_logs": "query_logs(component?, level?) -> recent sandbox app_logs rows",
    "query_db": "query_db(sql) -> rows; SELECT-only, single statement",
    "read_config": "read_config(key?) -> sandbox config entries incl. compliance flags",
    "search_code": "search_code(pattern) -> matching lines in sandbox source",
    "reproduce_issue": "reproduce_issue(kind) -> runs sandbox functions live",
    "propose_patch": "propose_patch(strategy) -> unified diff for dashboard.py",
    "run_tests": "run_tests(patch_text?) -> unittest result on a working copy",
}


class ToolError(Exception):
    pass


class Tools:
    def __init__(self, sandbox_path=None):
        self.conn = sandbox_db.connect(sandbox_path)
        self.now = sandbox_db.simulated_now(self.conn)
        self.calls = []

    def _record(self, name, args, summary):
        self.calls.append({"tool": name, "args": args, "result": summary})
        return summary

    def query_logs(self, component=None, level=None, limit=20):
        sql = "SELECT ts, level, component, message FROM app_logs WHERE 1=1"
        params = []
        if component:
            sql += " AND component=?"
            params.append(component)
        if level:
            sql += " AND level=?"
            params.append(level)
        sql += " ORDER BY ts DESC LIMIT ?"
        params.append(limit)
        rows = [dict(r) for r in self.conn.execute(sql, params).fetchall()]
        return self._record("query_logs", {"component": component, "level": level},
                            {"rows": rows})

    def query_db(self, sql):
        cleaned = sql.strip().rstrip(";")
        if ";" in cleaned:
            raise ToolError("query_db: multiple statements are not allowed")
        if not re.match(r"(?is)^\s*select\b", cleaned):
            raise ToolError("query_db: read-only guard — only SELECT is allowed")
        if re.search(r"(?i)\b(insert|update|delete|drop|alter|attach|pragma)\b",
                     cleaned):
            raise ToolError("query_db: read-only guard — write keyword detected")
        rows = [dict(r) for r in self.conn.execute(cleaned).fetchall()]
        return self._record("query_db", {"sql": cleaned}, {"rows": rows})

    def read_config(self, key=None):
        if key:
            rows = [dict(r) for r in self.conn.execute(
                "SELECT key, value, compliance FROM config WHERE key=?",
                (key,)).fetchall()]
        else:
            rows = [dict(r) for r in self.conn.execute(
                "SELECT key, value, compliance FROM config").fetchall()]
        return self._record("read_config", {"key": key}, {"rows": rows})

    def search_code(self, pattern):
        hits = []
        for name in sorted(os.listdir(SANDBOX_DIR)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(SANDBOX_DIR, name)
            for lineno, line in enumerate(open(path), 1):
                if re.search(pattern, line):
                    hits.append({"file": "sandbox/" + name, "line": lineno,
                                 "text": line.rstrip()})
        return self._record("search_code", {"pattern": pattern}, {"hits": hits})

    def reproduce_issue(self, kind):
        if kind == "dashboard":
            shown = dashboard.today_collections(self.conn, self.now)
            ist_start = dashboard.day_start_epoch(
                self.now, offset=__import__("datetime").timedelta(hours=5, minutes=30))
            row = self.conn.execute(
                "SELECT COALESCE(SUM(amount),0) AS total, COUNT(*) AS n FROM payments"
                " WHERE status='success' AND paid_at>=? AND paid_at<=?",
                (ist_start, self.now)).fetchone()
            result = {"dashboard_shows": shown,
                      "true_ist_total": row["total"], "true_ist_count": row["n"],
                      "difference": round(row["total"] - shown["total"], 2)}
        elif kind == "dialer":
            allowed, reason = dialer.can_call(self.conn, self.now)
            blocked = [dict(r) for r in self.conn.execute(
                "SELECT * FROM call_attempts WHERE outcome='blocked'").fetchall()]
            result = {"can_call_now": allowed, "reason": reason,
                      "blocked_attempts": blocked}
        elif kind == "whatsapp":
            result = whatsapp.send_reminder(self.conn, 1, self.now)
        else:
            raise ToolError("reproduce_issue: unknown kind %r" % kind)
        return self._record("reproduce_issue", {"kind": kind}, result)

    # -- patch + tests ----------------------------------------------------
    PATCH_STRATEGIES = {
        # Correct fix: IST = UTC+5:30.
        "ist_offset": "timedelta(hours=5, minutes=30)",
        # Plausible but WRONG fix (forgets the 30 minutes) — used to
        # demonstrate Scenario 5 failure/recovery via fault injection.
        "offset_5h": "timedelta(hours=5)",
    }

    def propose_patch(self, strategy="ist_offset"):
        if strategy not in self.PATCH_STRATEGIES:
            raise ToolError("propose_patch: unknown strategy %r" % strategy)
        path = os.path.join(SANDBOX_DIR, "dashboard.py")
        with open(path) as fh:  # small source file
            original = fh.read()
        patched = original.replace(
            "DAY_BOUNDARY_OFFSET = timedelta(hours=0)",
            "DAY_BOUNDARY_OFFSET = %s" % self.PATCH_STRATEGIES[strategy])
        if patched == original:
            raise ToolError("propose_patch: anchor line not found")
        diff = "".join(difflib.unified_diff(
            original.splitlines(keepends=True),
            patched.splitlines(keepends=True),
            fromfile="a/sandbox/dashboard.py", tofile="b/sandbox/dashboard.py"))
        return self._record("propose_patch", {"strategy": strategy},
                            {"strategy": strategy, "diff": diff,
                             "patched_source": patched})

    def run_tests(self, patched_source=None):
        """Run sandbox tests against a throwaway working copy.

        The real sandbox/ tree is never modified.
        """
        workdir = tempfile.mkdtemp(prefix="resolveai-fix-")
        try:
            shutil.copytree(SANDBOX_DIR, os.path.join(workdir, "sandbox"))
            shutil.copytree(os.path.join(ROOT, "tests"),
                            os.path.join(workdir, "tests"))
            if patched_source is not None:
                with open(os.path.join(workdir, "sandbox", "dashboard.py"), "w") as fh:
                    fh.write(patched_source)
            proc = subprocess.run(
                [sys.executable, "-m", "unittest", "tests.test_sandbox", "-v"],
                cwd=workdir, capture_output=True, text=True, timeout=60)
            output = (proc.stderr or "") + (proc.stdout or "")
            passed = proc.returncode == 0
            summary = {"passed": passed, "returncode": proc.returncode,
                       "output_tail": "\n".join(output.strip().splitlines()[-12:])}
            return self._record("run_tests",
                                {"patched": patched_source is not None}, summary)
        except subprocess.TimeoutExpired:
            raise ToolError("run_tests: timed out after 60s")
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
