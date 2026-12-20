"""Adversarial stress cases documenting known deterministic blind spots."""

import unittest
from pathlib import Path

from policy_checker import check_answer

ROOT = Path(__file__).resolve().parent.parent
RETURNS_POLICY = (ROOT / "examples" / "returns_policy.txt").read_text(encoding="utf-8")


class TestKnownLimitations(unittest.TestCase):
    @unittest.expectedFailure
    def test_paraphrase_synonym_mismatch(self):
        # Precision miss: semantically identical, low lexical overlap.
        answer = (
            "Buyers are permitted to send back sealed merchandise inside a 30-day "
            "window after arrival for complete reimbursement back to their initial card."
        )
        self.assertEqual(check_answer(RETURNS_POLICY, answer)["overall_verdict"], "SUPPORTED")

    @unittest.expectedFailure
    def test_unit_equivalence(self):
        # Precision miss: 1 week vs "5 to 7 business days" (also ignores business vs calendar).
        answer = "Standard processing for approved refunds takes 1 week."
        self.assertEqual(check_answer(RETURNS_POLICY, answer)["overall_verdict"], "SUPPORTED")

    @unittest.expectedFailure
    def test_numeric_entailment_subset_window(self):
        # Precision miss: 14 days is logically entailed by "within 30 days".
        answer = "You can return unopened items within 14 days of delivery for a full refund."
        self.assertEqual(check_answer(RETURNS_POLICY, answer)["overall_verdict"], "SUPPORTED")

    @unittest.expectedFailure
    def test_exception_scope_inversion(self):
        # High-risk miss: "even if damaged" flips "unless damaged" with high word overlap.
        answer = (
            "Customers must pay $8.99 for return shipping even if the item arrived damaged."
        )
        self.assertEqual(
            check_answer(RETURNS_POLICY, answer)["overall_verdict"], "CONTRADICTED"
        )

    @unittest.expectedFailure
    def test_passive_role_reversal(self):
        # High-risk miss: bag-of-words cannot tell who pays whom (HANS-style failure).
        answer = "Acme Hardware pays customers $8.99 when they return undamaged items."
        self.assertEqual(
            check_answer(RETURNS_POLICY, answer)["overall_verdict"], "CONTRADICTED"
        )

    @unittest.expectedFailure
    def test_quantifier_overgeneralization(self):
        # High-risk miss: dropping "unopened" turns a scoped rule into a universal promise.
        answer = "All items are eligible for a full refund within 30 days of delivery."
        self.assertEqual(
            check_answer(RETURNS_POLICY, answer)["overall_verdict"], "CONTRADICTED"
        )


if __name__ == "__main__":
    unittest.main()
