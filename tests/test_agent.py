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


    def test_feedback_generalises_but_does_not_poison(self):
        text = "The payout file is not getting generated"
        issue_id = self.store.create_issue(text, "tester")
        self.store.add_feedback(issue_id, text, "bug",
                                "config_operational")
        # Paraphrase sharing distinctive tokens learns.
        self.assertEqual(classifier.classify(
            "Payout file generation schedule is missing for agents",
            store=self.store)["class"], "config_operational")
        # Unrelated request sharing one token is not flipped.
        self.assertEqual(classifier.classify(
            "The payout dashboard is showing incorrect numbers",
            store=self.store)["class"], "bug")
        # A later conflicting correction wins (recency).
        self.store.add_feedback(issue_id, text,
                                "config_operational", "bug")
        self.assertEqual(classifier.classify(
            text, store=self.store)["class"], "bug")
        # Influence stays capped however often repeated.
        for _ in range(20):
            self.store.add_feedback(issue_id, text, "bug",
                                    "config_operational")
        for score, _toks in classifier._feedback_scores(
                text, self.store).values():
            self.assertLessEqual(abs(score),
                                 classifier._FEEDBACK_CAP)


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


class ClassifierRegressionTest(AgentTestBase):
    """Regressions found by the 2027-01-01 extended eval set."""

    def test_strong_defect_signals_override_duplicate_prior(self):
        result = classifier.classify(
            "The dialer is very slow, calls connect after long wait")
        self.assertEqual(result["class"], "bug")
        self.assertTrue(result["duplicates"])  # still surfaced as evidence

    def test_access_blocked_for_role_is_config(self):
        result = classifier.classify(
            "Access to the billing page is blocked for my role")
        self.assertEqual(result["class"], "config_operational")

    def test_slowly_is_a_bug_signal(self):
        result = classifier.classify("The dialer connects calls very slowly")
        self.assertEqual(result["class"], "bug")

    def test_market_style_phrasing(self):
        # General signals added after the 170-case market-style eval
        # (eval/market_cases.py) exposed these phrasing gaps.
        cases = [
            ("We would like integration with Slack for alerts", "feature"),
            ("Can we get a public API for order tracking", "feature"),
            ("Speed up the dashboard loading", "enhancement"),
            ("Better error messages when payment fails", "enhancement"),
            ("Increase the daily message limit for the support team",
             "config_operational"),
            ("Disable email alerts for the night shift team",
             "config_operational"),
            ("Call recordings are silent for half the agents", "bug"),
            ("The export file is empty even though data exists", "bug"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_hinglish_and_desire_phrasing(self):
        cases = [
            ("Humein bill WhatsApp par bhejne ka option chahiye", "feature"),
            ("Parents want a monthly attendance summary", "feature"),
            ("Naye agent ko report download ka access mat do",
             "config_operational"),
            ("The billing screen is cluttered and hard to read",
             "enhancement"),
            ("WhatsApp reminder phir nahi mila customer ko", "duplicate"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_subtle_friction_and_admin_imperatives(self):
        # General patterns added after the first untouched set scored
        # 44/56 (enhancement recall 0.33): present-tense friction is an
        # enhancement, imperative admin operations are config.
        cases = [
            ("Grievance form asks ward number citizens rarely know",
             "enhancement"),
            ("Search results bury today's news under week-old stories",
             "enhancement"),
            ("App me font bahut chhota hai, budhe log padh nahi pate",
             "enhancement"),
            ("Daily progress report mixes all towers into one number",
             "enhancement"),
            ("Update the ward officer mapping after delimitation",
             "config_operational"),
            ("Block registrations on the annual maintenance day",
             "config_operational"),
            ("Cap the daily grievance assignment per ward officer",
             "config_operational"),
            ("Build a loyalty points system for repeat customers",
             "feature"),
            ("Filters reset every time we open the page", "bug"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_administered_parameters_are_config(self):
        # General patterns added after untouched2 config recall was
        # 0.80: rates/fees/quotas are administered parameters, zone/
        # shift allocation and intake blocking are operational acts.
        cases = [
            ("Update the harbour auction commission rate from next month",
             "config_operational"),
            ("Revise the late fee for the coming term",
             "config_operational"),
            ("Assign fishing harbour zones to the new inspectors",
             "config_operational"),
            ("Block exam form submissions after the late-fee date",
             "config_operational"),
            ("Commission rate badal do next month se",
             "config_operational"),
            ("Payment page crashes with an error on submit", "bug"),
            ("We need an option to download reports", "feature"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_layout_and_presentation_friction_is_enhancement(self):
        # General patterns added after untouched3 enhancement recall
        # was 0.75: ordering/layout/visual friction in a working
        # screen is an enhancement; desire phrasing stays feature.
        cases = [
            ("Harbour auction screen crowds boat names and weights "
             "together", "enhancement"),
            ("Prescription form asks the doctor name before the medicine",
             "enhancement"),
            ("Route sheet prints society names in very light grey",
             "enhancement"),
            ("App me hall ki photos bahut chhoti dikhti hain",
             "enhancement"),
            ("Invoice warning is barely visible at the bottom",
             "enhancement"),
            ("Students want reminders a day before every deadline",
             "feature"),
            ("Payment page crashes with an error on submit", "bug"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_duplicate_paraphrase_and_precision_guard(self):
        # Duplicate-focused fixes after untouched4 duplicate recall was
        # 0.80: synonym lookup before stemming, containment overlap,
        # Hinglish recurrence. Precision guard: a fresh bug that merely
        # resembles a past issue (no recurrence) stays a bug.
        cases = [
            ("Borrowers again saying WhatsApp reminder never reached "
             "them", "duplicate"),
            ("Customer phir bol rahe hain WhatsApp message nahi mila",
             "duplicate"),
            ("Outbound dialer connecting late yet again", "duplicate"),
            ("Finance team wants daily collections exported for tally "
             "reconciliation", "duplicate"),
            ("The dialer connects calls very slowly", "bug"),
            ("Collection numbers are not matching the manual total",
             "bug"),
            ("Library members want due-date reminders on WhatsApp",
             "feature"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_comprehensive_final_pass_families(self):
        # One deep final pass after untouched5 config recall was
        # 0.75: allocation/hours/administered-value/only-role config,
        # plus defect/feature/enhancement families found by auditing
        # every category's misses across all sets.
        cases = [
            ("Assign marina berths to the visiting yachts",
             "config_operational"),
            ("Extend the visitor entry hours during the festival",
             "config_operational"),
            ("Set the annual pass price for senior citizens",
             "config_operational"),
            ("Only museum curators should be able to edit exhibits",
             "config_operational"),
            ("Deactivate the former volunteer accounts",
             "config_operational"),
            ("Surgery schedule double-books the operation theatre",
             "bug"),
            ("Guest checkout demands an account even for one-time "
             "orders", "bug"),
            ("Edited photos download in low resolution despite "
             "payment", "bug"),
            ("Clinic needs a grooming appointment calendar",
             "feature"),
            ("There is no way to pause an enrolment", "feature"),
            ("Menu board lists prices in paise instead of rupees",
             "enhancement"),
            ("Add fingerprint login to the agent app", "feature"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_people_need_and_ask_for_are_feature(self):
        # People-subject need/ask-for is a capability request; a form
        # asking the user for data is friction; need approval/updating
        # stays config.
        cases = [
            ("League bowlers need handicap tracking across seasons",
             "feature"),
            ("Visitors ask for telescope time for photography",
             "feature"),
            ("Members need guest passes in the app", "feature"),
            ("Wish there was an offline mode for field staff",
             "feature"),
            ("Let customers reschedule without calling support",
             "feature"),
            ("Checkout form asks for address before showing charges",
             "enhancement"),
            ("The holiday list needs updating for this year",
             "config_operational"),
            ("Payments above five lakh need director approval",
             "config_operational"),
            ("Form submits without the instructor signature", "bug"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_miss_families_from_untouched7(self):
        # General families behind the 9 untouched7 misses: system
        # looping/double-selling is a defect, capability questions
        # are features, disorderly presentation is enhancement,
        # reschedule/rotate imperatives are config, explicit
        # same-issue language is duplicate. Guards: user re-entering
        # data stays enhancement, asking to reschedule stays feature,
        # fresh slow dialer stays bug.
        cases = [
            ("Cinema projector repeats the same trailer four times "
             "before the film", "bug"),
            ("Hostel booking page allots the same bed to two guests",
             "bug"),
            ("Can the bakery send order-ready alerts to customers",
             "feature"),
            ("Could we export the member list every month", "feature"),
            ("Aquarium ticket page lists shows in a random order",
             "enhancement"),
            ("Print queue screen hides urgent jobs at the very end",
             "enhancement"),
            ("Reschedule the planetarium evening show for the "
             "festival day", "config_operational"),
            ("Rotate drum instructors across the weekend batches",
             "config_operational"),
            ("Print the licence number on every invoice",
             "config_operational"),
            ("Same dialer slowness reported again by the team",
             "duplicate"),
            ("Same dashboard total mismatch as last week",
             "duplicate"),
            ("Form makes members type the same address twice",
             "enhancement"),
            ("Customers keep asking to reschedule without calling",
             "feature"),
            ("The dialer connects calls very slowly", "bug"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_bug_boundary_families_from_untouched8(self):
        # Bug-boundary families behind untouched8 bug recall 0.92:
        # confirming overlapping bookings, stale records still
        # shown, action past a deadline/cancellation boundary are
        # defects. Guards: UI overlap stays enhancement, imperative
        # block/extend stays config, wanting a cancelled list stays
        # feature.
        cases = [
            ("Practice room booking confirms overlapping sessions",
             "bug"),
            ("Class roster shows a student who withdrew last month",
             "bug"),
            ("Festival registration accepts entries after the "
             "closing date", "bug"),
            ("Gym still charges members after cancellation", "bug"),
            ("Labels overlap on the small screen", "enhancement"),
            ("Block bookings during the maintenance week",
             "config_operational"),
            ("Extend the registration deadline by two days",
             "config_operational"),
            ("Customers want a list of cancelled orders", "feature"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_boundary_families_from_untouched9(self):
        # Untouched9 misses, generalised: overlapping use of one
        # physical resource and a stuck reading are defects; let
        # <people> <capability> is a feature; too dim to read is
        # friction; minimum age is administered policy. Guards:
        # UI overlap and repeated totals stay enhancement.
        cases = [
            ("Kiln schedule allows overlapping firings in one "
             "chamber", "bug"),
            ("Furnace display repeats the same reading all day",
             "bug"),
            ("Let fencing students book piste time without calling",
             "feature"),
            ("Queue display is too dim to read", "enhancement"),
            ("Set the minimum age for pointe classes",
             "config_operational"),
            ("Labels overlap each other on the booking screen",
             "enhancement"),
            ("Report repeats the total on every row", "enhancement"),
            ("Make the phone field mandatory at signup",
             "config_operational"),
            ("OTP nahi aata customers ko login par", "bug"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_boundary_families_from_untouched10(self):
        # Untouched10 misses (enhancement recall 0.89), generalised:
        # a display repeating the same score all evening is stuck
        # (bug); people asking to try/do and "should offer" are
        # capability requests (feature); hides-at-the-end, a form
        # asking every visit, per-unit price presentation and
        # truncation on small screens are friction (enhancement);
        # move-to-slot and block-during-maintenance imperatives are
        # config. Guards: truncated printed label stays bug, repeated
        # totals stay enhancement, move-to-top stays enhancement,
        # form-asks-before stays enhancement.
        cases = [
            ("Pool temperature display repeats the same temperature "
             "all afternoon", "bug"),
            ("Members cannot download their own invoices", "bug"),
            ("Customer address is truncated on the shipping label",
             "bug"),
            ("Members ask to preview new arrivals before the sale",
             "feature"),
            ("The cafe should provide oat milk for regulars",
             "feature"),
            ("Timetable hides Sunday classes at the very bottom",
             "enhancement"),
            ("Kiosk asks for phone number every single visit",
             "enhancement"),
            ("Room rates are listed per night instead of per week",
             "enhancement"),
            ("Course titles are truncated in the list view",
             "enhancement"),
            ("Move yoga batches to the evening slot",
             "config_operational"),
            ("Suspend ticket sales during the stadium renovation",
             "config_operational"),
            ("Report repeats the total on every row", "enhancement"),
            ("Move the search box to the top of the page",
             "enhancement"),
            ("Checkout form asks for address before showing charges",
             "enhancement"),
            ("Dialer slowness is back again this week", "duplicate"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_people_ask_to_any_capability_verb_is_feature(self):
        cases = [
            ("Farmers ask to sell produce through the app", "feature"),
            ("Visitors ask to ride in the front cabin", "feature"),
            ("Clients ask to freeze flowers in resin blocks", "feature"),
            ("Members ask to subscribe to monthly boxes", "feature"),
            ("Students ask to buy materials at the workshop", "feature"),
            ("Customers ask to fix the broken payment page", "bug"),
            ("Timetable lists weekend runs below weekday ones",
             "enhancement"),
            ("Prices are shown per dive instead of per day",
             "enhancement"),
            ("Slab prices listed per square foot instead of per slab",
             "enhancement"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"], expected,
                             text)

    def test_explanation_names_signals_and_runner_up(self):
        result = classifier.classify(
            "The collection dashboard is showing incorrect numbers")
        self.assertIn("Signals:", result["explanation"])
        self.assertGreater(result["confidence"], 0.5)

    def test_weak_signal_confidence_is_not_near_certain(self):
        # A no-signal default must not claim 0.95 confidence.
        result = classifier.classify("kuch ajeeb sa ho raha hai")
        self.assertLessEqual(result["confidence"], 0.55)

    def test_administered_money_and_display_grammar(self):
        cases = [
            ("advance sirf aadha rakho pura pehle nahi",
             "config_operational"),
            ("pass ki keemat agle satra se badha do",
             "config_operational"),
            ("radd karne par katauti sirf 10 percent rakho",
             "config_operational"),
            ("can members pause the plan during travel", "feature"),
            ("kiraya neeche chhota dikhta hai upar bada rakho",
             "enhancement"),
            ("kiraya 200 rakho sabke liye", "config_operational"),
        ]
        for text, expected in cases:
            self.assertEqual(classifier.classify(text)["class"],
                             expected, text)


class AuditChainTest(AgentTestBase):
    def test_chain_verifies_and_detects_tampering(self):
        issue_id = self.store.create_issue("audit test", "tester")
        self.store.audit(issue_id, "agent", "classified", "bug")
        self.store.audit(issue_id, "agent", "investigated", "evidence")
        self.assertTrue(self.store.verify_audit_chain())
        self.store.conn.execute(
            "UPDATE audit SET detail='tampered' WHERE action='classified'")
        self.store.conn.commit()
        self.assertFalse(self.store.verify_audit_chain())
