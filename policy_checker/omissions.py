"""Topic-scoped reverse tracing for omitted required policy constraints."""

import re
from typing import Dict, List, Set

from .splitter import content_tokens
from .verifier import extract_slots

# Deontic obligation, prohibition, and exception cues marking mandatory caveats.
REQUIRED_CONSTRAINT_PATTERN = re.compile(
    r"\b(must|required|require|only\s+if|only\s+for|except|excluding|excluded|"
    r"unless|non-refundable|nonrefundable|subject\s+to|cannot|prohibited|"
    r"original\s+packaging|proof\s+of\s+purchase|receipt|restocking\s+fee|"
    r"within\s+\d+|at\s+least\s+\d+|permanently\s+deleted)\b",
    re.I,
)


def detect_omissions(
    ref_sents: List[str],
    answer_text: str,
    matched_span_ids: Set[int],
) -> List[Dict]:
    """Flag mandatory policy constraints omitted from the answer on touched clauses."""
    ans_tokens = content_tokens(answer_text)
    ans_slots = extract_slots(answer_text)
    omissions: List[Dict] = []

    for idx, rs in enumerate(ref_sents):
        # Only trace caveats on clauses the answer actually addressed.
        if idx not in matched_span_ids:
            continue

        triggers = REQUIRED_CONSTRAINT_PATTERN.findall(rs)
        if not triggers:
            continue

        r_tokens = content_tokens(rs)
        if not r_tokens:
            continue

        cov = len(r_tokens & ans_tokens) / len(r_tokens)
        r_slots = extract_slots(rs)

        missing_nums = [
            c for c in r_slots["currencies"] if c not in ans_slots["currencies"]
        ]
        missing_pcts = [
            p for p in r_slots["percentages"] if p not in ans_slots["percentages"]
        ]
        missing_durs = [
            d["raw"]
            for d in r_slots["durations"]
            if not any(
                ad["lo"] == d["lo"] and ad["unit"] == d["unit"]
                for ad in ans_slots["durations"]
            )
        ]

        if cov < 0.55 or missing_nums or missing_pcts or missing_durs:
            omissions.append({
                "span_id": idx,
                "required_fact": rs,
                "triggers": sorted(set(t.lower() for t in triggers)),
                "answer_coverage": round(cov, 3),
                "missing_slots": (
                    [f"${x:g}" for x in missing_nums]
                    + [f"{x:g}%" for x in missing_pcts]
                    + missing_durs
                ),
                "missing_terms": sorted(r_tokens - ans_tokens)[:6],
            })

    return omissions
