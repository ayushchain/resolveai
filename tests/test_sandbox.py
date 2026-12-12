"""Sandbox tests. test_dashboard_uses_ist_day_boundary FAILS on the seeded
UTC-boundary bug and PASSES once the correct IST patch is applied — that is
exactly what the agent's fix-validation step runs against a working copy.
"""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sandbox import dashboard, db, dialer, reports, whatsapp

IST = timezone(timedelta(hours=5, minutes=30))


class SandboxTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        now = datetime(2026, 12, 12, 20, 30, tzinfo=IST)
        self.conn = db.seed(os.path.join(self.tmp, "sandbox.db"), now=now)
        self.now = db.simulated_now(self.conn)

    def tearDown(self):
        self.conn.close()

    def test_dashboard_uses_ist_day_boundary(self):
        # Successful payments today (IST): 12500+8200+21000+4750+19999 = 66449.
        # The 00:15 IST payment (12500) must be included.
        result = dashboard.today_collections(self.conn, self.now)
        self.assertEqual(result["total"], 66449.0)
        self.assertEqual(result["count"], 5)

    def test_refunded_payment_excluded(self):
        result = dashboard.today_collections(self.conn, self.now)
        self.assertNotEqual(result["total"], 66449.0 + 3000.0)

    def test_dialer_blocks_after_7pm_ist(self):
        evening = int(datetime(2026, 12, 12, 19, 5, tzinfo=IST).timestamp())
        allowed, reason = dialer.can_call(self.conn, evening)
        self.assertFalse(allowed)
        self.assertIn("compliance", reason)

    def test_dialer_allows_within_window(self):
        morning = int(datetime(2026, 12, 12, 11, 0, tzinfo=IST).timestamp())
        allowed, _ = dialer.can_call(self.conn, morning)
        self.assertTrue(allowed)

    def test_whatsapp_template_failure(self):
        result = whatsapp.send_reminder(self.conn, 1, self.now)
        self.assertEqual(result["status"], "failed")
        self.assertIn("template_not_approved", result["error"])

    def test_no_report_download_feature(self):
        for report in reports.available_reports():
            self.assertFalse(report["download"])


if __name__ == "__main__":
    unittest.main()
