"""Agent tests: classifier, duplicate detection, RBAC, conflict handling,
patch validation, audit chain, LLM guardrail, feedback learning."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sandbox import db as sandbox_db
from agent import classifier, knowledge, llm, product, rbac
from agent.service import Service
from agent.store import Store
from agent.tools import Tools, ToolError


class AgentTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.sandbox_path = os.path.join(self.tmp, "sandbox.db")
        sandbox_db.seed(self.sandbox_path)
        self.store = Store(os.path.join(self.tmp, "platform.db"))
        self.svc = Service(self.store, sandbox_path=self.sandbox_path)


class ClassifierTest(AgentTestBase):
    def test_dashboard_bug(self):
        result = classifier.classify(
            "The collection dashboard is showing incorrect numbers")
        self.assertEqual(result["class"], "bug")

    def test_feature_request(self):
        result = classifier.classify(
            "We need an option to download collection reports")
        self.assertEqual(result["class"], "feature")

    def test_duplicate_detection(self):
        dups = knowledge.find_duplicates(
            "Customers are not receiving WhatsApp payment reminder messages")
        self.assertTrue(dups)
        self.assertEqual(dups[0]["id"], "ISS-101")

    def test_feedback_learning_changes_classification(self):
        text = "The payout file is not getting generated"
        before = classifier.classify(text, store=self.store)
        issue_id = self.store.create_issue(text, "tester")
        self.store.add_feedback(issue_id, text, before["class"],
                                "config_operational")
        after = classifier.classify(text, store=self.store)
        self.assertEqual(after["class"], "config_operational")


class ToolsTest(AgentTestBase):
    def test_query_db_read_only_guard(self):
        tools = Tools(self.sandbox_path)
        with self.assertRaises(ToolError):
            tools.query_db("DELETE FROM payments")
        with self.assertRaises(ToolError):
            tools.query_db("SELECT 1; DROP TABLE payments")

    def test_patch_makes_tests_pass(self):
        tools = Tools(self.sandbox_path)
        self.assertFalse(tools.run_tests()["passed"])  # seeded bug present
        patch = tools.propose_patch("ist_offset")
        self.assertIn("hours=5, minutes=30", patch["diff"])
        self.assertTrue(tools.run_tests(patch["patched_source"])["passed"])

    def test_wrong_patch_fails_tests(self):
        tools = Tools(self.sandbox_path)
        patch = tools.propose_patch("offset_5h")
        self.assertFalse(tools.run_tests(patch["patched_source"])["passed"])


class RbacTest(AgentTestBase):
    def test_role_permissions(self):
        with self.assertRaises(rbac.PermissionDenied):
            rbac.check("requester", "approve_prd")
        rbac.check("stakeholder", "approve_prd")
        with self.assertRaises(rbac.PermissionDenied):
            rbac.check("engineer", "change_config")

    def test_compliance_config_refused_even_for_admin(self):
        result = self.svc.create_issue(
            "The system is not allowing agents to call customers after 7 PM. "
            "Please fix this.")
        issue_id = result["issue"]["issue"]["id"]
        with self.assertRaises(PermissionError):
            self.svc.action(issue_id, "change_config", "admin", "admin-user",
                            key="calling_window_end", value="21:00")


class ConflictTest(AgentTestBase):
    def test_conflict_blocks_approval_until_resolved(self):
        result = self.svc.create_issue(
            "We need an option to download collection reports for audits. "
            "Ops managers need this; audit prep is wasting 2 days every month.")
        issue_id = result["issue"]["issue"]["id"]
        self.svc.handle_message(
            issue_id, "Reports must download as PDF only, for compliance.",
            user="stakeholder-a", role="stakeholder")
        result = self.svc.handle_message(
            issue_id, "We need Excel/CSV downloads; PDF is useless for analysis.",
            user="stakeholder-b", role="stakeholder")
        self.assertTrue(result["issue"]["conflicts"])
        with self.assertRaises(ValueError):
            self.svc.action(issue_id, "approve_prd", "stakeholder",
                            "stakeholder-a")
        self.svc.action(issue_id, "resolve_conflict", "stakeholder",
                        "stakeholder-a", attribute="report_format",
                        chosen_value="both")
        result = self.svc.action(issue_id, "approve_prd", "stakeholder",
                                 "stakeholder-a")
        self.assertEqual(result["issue"]["issue"]["status"], "in_delivery")
        self.assertGreaterEqual(len(result["issue"]["prds"]), 3)  # versions kept
        self.assertTrue(result["issue"]["tickets"])


class AuditAndLlmTest(AgentTestBase):
    def test_audit_hash_chain(self):
        self.svc.create_issue("The dialer is very slow for all agents")
        self.assertTrue(self.store.verify_audit_chain())

    def test_llm_schema_validation(self):
        good = llm.validate_classification(
            '{"class":"bug","confidence":0.8,"explanation":"broken"}')
        self.assertEqual(good["class"], "bug")
        with self.assertRaises(Exception):
            llm.validate_classification("probably a BUG?? {oops")
        with self.assertRaises(Exception):
            llm.validate_classification(
                '{"class":"banana","confidence":9,"explanation":"x"}')

    def test_broken_llm_falls_back_to_offline(self):
        os.environ["LLM_PROVIDER"] = "mock_broken"
        try:
            result = self.svc.create_issue(
                "The collection dashboard is showing incorrect numbers")
            self.assertEqual(result["issue"]["issue"]["classification"], "bug")
            metrics = self.store.llm_metrics()
            self.assertGreaterEqual(metrics["failures"], 1)
        finally:
            del os.environ["LLM_PROVIDER"]


class NaturalAnswerTest(unittest.TestCase):
    """Free-text answers to the asked question must not be re-asked."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.store = Store(os.path.join(self.tmp, "agent.db"))
        self.svc = Service(self.store,
                           sandbox_path=os.path.join(self.tmp, "sandbox.db"))

    def test_natural_scope_answer_is_accepted(self):
        result = self.svc.create_issue(
            "The collection dashboard is showing incorrect numbers.")
        issue_id = result["issue"]["issue"]["id"]
        reply = self.svc.handle_message(
            issue_id, "Everyone on the collections team is affected")
        self.assertNotIn("Who is affected", reply["reply"])


if __name__ == "__main__":
    unittest.main()
