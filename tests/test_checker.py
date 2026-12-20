import unittest
from pathlib import Path

from policy_checker import check_answer

ROOT = Path(__file__).resolve().parent.parent
RETURNS_POLICY = (ROOT / "examples" / "returns_policy.txt").read_text(encoding="utf-8")


class TestCoreCases(unittest.TestCase):
    def test_core_1_supported_with_conversational_framing(self):
        answer = (
            "Hi there! You can return unopened items within 30 days of delivery "
            "for a full refund to your original payment method. Approved refunds "
            "are processed within 5 to 7 business days after we receive the "
            "returned package. Let me know if you need anything else!"
        )
        result = check_answer(RETURNS_POLICY, answer)

        self.assertEqual(result["overall_verdict"], "SUPPORTED")

        # Per-claim checks: polite framing should be SKIPPED, factual claims SUPPORTED
        verdicts = [c["verdict"] for c in result["claims"]]
        self.assertEqual(verdicts, ["SKIPPED", "SUPPORTED", "SUPPORTED", "SKIPPED"])

        # Evidence span checks: make sure claims matched the RIGHT clause, not just any clause
        factual_claims = [c for c in result["claims"] if c["verdict"] != "SKIPPED"]
        self.assertEqual(factual_claims[0]["evidence"][0]["span_id"], 0)
        self.assertEqual(factual_claims[1]["evidence"][0]["span_id"], 4)
        self.assertEqual(result["summary"]["omitted_required_facts"], 0)

    def test_core_2_unsupported_on_domain_fabrication(self):
        answer = (
            "We offer free lifetime warranties on all hardware and provide instant "
            "store credit through our mobile loyalty app. You can also drop off "
            "returns at any partner grocery kiosk."
        )
        result = check_answer(RETURNS_POLICY, answer)

        self.assertEqual(result["overall_verdict"], "UNSUPPORTED")
        verdicts = [c["verdict"] for c in result["claims"]]
        self.assertEqual(verdicts, ["UNSUPPORTED", "UNSUPPORTED"])

    def test_core_3_partially_supported_mixed_answer(self):
        answer = (
            "You can return unopened items within 30 days of delivery for a full "
            "refund to your original payment method. Plus, we automatically send "
            "a complimentary $25 voucher for any delayed shipment."
        )
        result = check_answer(RETURNS_POLICY, answer)

        self.assertEqual(result["overall_verdict"], "PARTIALLY_SUPPORTED")
        verdicts = [c["verdict"] for c in result["claims"]]
        self.assertEqual(verdicts, ["SUPPORTED", "UNSUPPORTED"])
        self.assertEqual(result["claims"][0]["evidence"][0]["span_id"], 0)
        
    def test_stretch_omission_flags_missing_caveats(self):
        answer = "Opened electronics can be returned for a refund."
        result = check_answer(RETURNS_POLICY, answer)

        self.assertEqual(result["overall_verdict"], "SUPPORTED")
        self.assertEqual(result["summary"]["omitted_required_facts"], 1)

        om = result["omissions"][0]
        self.assertEqual(om["span_id"], 1)
        self.assertIn("15%", om["missing_slots"])


class TestStretchCases(unittest.TestCase):
    def test_stretch_contradiction_multi_claim(self):
        answer = (
            "You can return unopened items within 60 days of delivery, and "
            "standard return shipping is completely free for all customers. "
            "Digital gift cards are fully refundable upon request."
        )
        result = check_answer(RETURNS_POLICY, answer)

        self.assertEqual(result["overall_verdict"], "CONTRADICTED")
        verdicts = [c["verdict"] for c in result["claims"]]
        self.assertEqual(verdicts, ["CONTRADICTED", "CONTRADICTED", "CONTRADICTED"])

        # Verify each claim matched its exact policy clause (spans 0, 3, and 2).
        span_ids = [c["evidence"][0]["span_id"] for c in result["claims"]]
        self.assertEqual(span_ids, [0, 3, 2])

    def test_stretch_off_topic(self):
        answer = (
            "Our flagship retail café serves organic espresso and gluten-free "
            "pastries every weekday morning from 7 AM to noon."
        )
        result = check_answer(RETURNS_POLICY, answer)

        self.assertEqual(result["overall_verdict"], "OFF_TOPIC")
        self.assertEqual(result["claims"][0]["verdict"], "OFF_TOPIC")
        self.assertEqual(result["claims"][0]["evidence"], [])

if __name__ == "__main__":
    unittest.main()
