"""Command-line interface for the policy grounding checker."""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

from . import check_answer

ROOT = Path(__file__).resolve().parent.parent

DEMO_CASES: List[Tuple[str, str, str]] = [
    (
        "CORE_1_SUPPORTED",
        "returns_policy.txt",
        "Hi there! You can return unopened items within 30 days of delivery for a "
        "full refund to your original payment method. Approved refunds are processed "
        "within 5 to 7 business days after we receive the returned package. "
        "Let me know if you need anything else!",
    ),
    (
        "CORE_2_UNSUPPORTED",
        "returns_policy.txt",
        "We offer free lifetime warranties on all hardware and provide instant store "
        "credit through our mobile loyalty app. You can also drop off returns at any "
        "partner grocery kiosk.",
    ),
    (
        "CORE_3_PARTIALLY_SUPPORTED",
        "returns_policy.txt",
        "You can return unopened items within 30 days of delivery for a full refund "
        "to your original payment method. Plus, we automatically send a complimentary "
        "$25 voucher for any delayed shipment.",
    ),
    (
        "STRETCH_CONTRADICTION",
        "returns_policy.txt",
        "You can return unopened items within 60 days of delivery, and standard return "
        "shipping is completely free for all customers. Digital gift cards are fully "
        "refundable upon request.",
    ),
    (
        "STRETCH_OFF_TOPIC",
        "returns_policy.txt",
        "Our flagship retail café serves organic espresso and gluten-free pastries "
        "every weekday morning from 7 AM to noon.",
    ),
    (
        "STRETCH_OMISSION",
        "returns_policy.txt",
        "Opened electronics can be returned for a refund.",
    ),
    (
        "CROSS_DOMAIN_SAAS_CONTRADICTION",
        "saas_policy.txt",
        "Under our login policy, Pro subscriptions allow only 1 active device per user "
        "account simultaneously.",
    ),
]


def _format_human(title: str, result: dict) -> str:
    lines = [
        f"=== {title} ===",
        f"Overall: {result['overall_verdict']} "
        f"(claims={result['summary']['total_claims']}, "
        f"skipped={result['summary']['skipped_framing']}, "
        f"omissions={result['summary']['omitted_required_facts']}, "
        f"latency={result['summary']['latency_ms']} ms)",
    ]
    for c in result["claims"]:
        span = c["evidence"][0]["span_id"] if c["evidence"] else None
        span_tag = f"span={span}" if span is not None else "span=none"
        lines.append(f"  [{c['verdict']:19s}] ({span_tag}) {c['claim']}")
        lines.append(f"      -> {c['rationale']}")
    for om in result["omissions"]:
        lines.append(
            f"  [OMISSION           ] (span={om['span_id']}) "
            f"missing_slots={om['missing_slots']} | {om['required_fact']}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="policy_checker",
        description="Check which claims in an AI answer are supported by a policy document.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in example cases.")
    parser.add_argument("--ref", type=Path, help="Path to reference policy text file.")
    parser.add_argument("--answer", type=Path, help="Path to AI answer text file.")
    parser.add_argument("--json", action="store_true", help="Emit JSON output.")
    args = parser.parse_args()

    if args.demo:
        payload = []
        for name, policy_file, answer in DEMO_CASES:
            ref_path = ROOT / "examples" / policy_file
            if not ref_path.exists():
                print(f"Error: missing demo fixture {ref_path}", file=sys.stderr)
                return 1
            res = check_answer(ref_path.read_text(encoding="utf-8"), answer)
            payload.append({"case": name, "policy": policy_file, "result": res})
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print("\n\n".join(_format_human(p["case"], p["result"]) for p in payload))
        return 0

    if not args.ref or not args.answer:
        parser.error("Provide --demo, or both --ref <file> and --answer <file>.")

    if not args.ref.exists() or not args.answer.exists():
        print("Error: --ref and --answer files must exist.", file=sys.stderr)
        return 1

    result = check_answer(
        args.ref.read_text(encoding="utf-8"),
        args.answer.read_text(encoding="utf-8"),
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(_format_human("CHECK RESULT", result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
