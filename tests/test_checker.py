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


if __name__ == "__main__":
    unittest.main()
