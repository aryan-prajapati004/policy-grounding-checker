"""BM25 evidence alignment, typed slot/polarity checks, and claim verification."""

import math
import re
from typing import Dict, List, Set, Tuple

from .splitter import content_tokens, normalize_token, tokenize

# Distinguishes on-domain policy fabrications (UNSUPPORTED) from irrelevant chatter (OFF_TOPIC).
POLICY_DOMAIN_RE = re.compile(
    r"\b(policy|policies|refund|return|warranty|warranties|voucher|store credit|credit|"
    r"shipping|shipment|delivery|fee|charge|discount|eligible|eligibility|cancel|"
    r"cancellation|subscription|account|order|receipt|exchange|replace|replacement|"
    r"guarantee|guaranteed|kiosk|support|billing|plan|device|login|session|seat|"
    r"export|data|prorate|prorated)\b",
    re.I,
)

# Domain antonym pairs common across customer-support and SaaS policies.
POLICY_ANTONYMS = [
    ({"refund", "refundable"}, {"nonrefundable", "non-refundable"}),
    ({"eligible"}, {"ineligible"}),
    ({"free", "waive", "complimentary"}, {"fee", "charge", "restocking"}),
    ({"before", "prior"}, {"after", "retroactive"}),
    ({"unuse", "unopen"}, {"used", "open"}),
    ({"full"}, {"partial"}),
    ({"optional"}, {"require", "mandatory"}),
    ({"allow", "permit"}, {"prohibit", "forbid", "cannot", "disallow"}),
]

COUNT_WORDS: Dict[str, int] = {
    "one": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "unlimited": -1,
    "multiple": -2,
}


def extract_slots(text: str) -> Dict:
    """Extract typed numeric, fee, temporal, and negation signals from a clause."""
    t = text.lower()
    currencies = [float(x) for x in re.findall(r"\$(\d+(?:\.\d+)?)", t)]
    percentages = [float(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", t)]

    durations = []
    for m in re.finditer(
        r"(\d+(?:\.\d+)?)(?:\s*(?:-|–|to)\s*(\d+(?:\.\d+)?))?\s*"
        r"(?:business\s+|calendar\s+|working\s+)?(days?|weeks?|months?|years?|hours?)\b",
        t,
    ):
        lo = float(m.group(1))
        hi = float(m.group(2)) if m.group(2) else lo
        unit = m.group(3).rstrip("s")
        raw = m.group(0)
        durations.append({
            "raw": raw,
            "lo": lo,
            "hi": hi,
            "unit": unit,
            "business": ("business" in raw or "working" in raw),
            "calendar": ("calendar" in raw),
        })

    counts = []
    for m in re.finditer(
        r"\b(\d+|one|single|two|three|four|five|unlimited|multiple)\s+"
        r"(?:active\s+)?(devices?|machines?|seats?|users?|accounts?)\b",
        t,
    ):
        raw_val = m.group(1)
        val = COUNT_WORDS[raw_val] if raw_val in COUNT_WORDS else int(raw_val)
        counts.append({
            "raw": m.group(0),
            "val": val,
            "noun": normalize_token(m.group(2)),
        })

    free_cues = bool(
        re.search(
            r"\b(free|no fee|no charge|no cost|no extra cost|at no cost|"
            r"waived|complimentary|zero fee|\$0)\b",
            t,
        )
    )
    fee_cues = (
        bool(re.search(r"\b(fee|charge|cost|costs|deducted|deduct|restocking|\$\d+)\b", t))
        and not free_cues
    )

    # NegEx-style pseudo-negation cleanup so "no fee" doesn't trigger a negation flip.
    t_cleaned = re.sub(r"\b(no fee|no charge|no cost|no extra cost)\b", "free", t)
    neg_cues = re.findall(
        r"\b(not|no|never|cannot|can't|won't|don't|doesn't|isn't|aren't|"
        r"non-refundable|nonrefundable|ineligible|prohibited|forbidden|"
        r"excluded|without|neither|nor|unable|decline|refuse|disallowed)\b",
        t_cleaned,
    )

    temporal_dir: Set[str] = set()
    if re.search(r"\b(before|prior to|in advance|ahead of)\b", t):
        temporal_dir.add("before")
    if re.search(r"\b(after|retroactive|retroactively|post-purchase|following)\b", t):
        temporal_dir.add("after")

    return {
        "currencies": currencies,
        "percentages": percentages,
        "durations": durations,
        "counts": counts,
        "neg_cues": neg_cues,
        "free_cues": free_cues,
        "fee_cues": fee_cues,
        "temporal_dir": temporal_dir,
        "policy_commitment_cues": bool(POLICY_DOMAIN_RE.search(t)),
    }


def build_bm25_index(
    ref_sents: List[str],
) -> Tuple[List[List[str]], Dict[str, float], float]:
    """Tokenize reference clauses and compute IDF weights and average clause length."""
    tokenized_docs = [list(content_tokens(s)) for s in ref_sents]
    n_docs = max(len(tokenized_docs), 1)
    avgdl = sum(len(d) for d in tokenized_docs) / n_docs if n_docs else 1.0

    df: Dict[str, int] = {}
    for doc in tokenized_docs:
        for tok in set(doc):
            df[tok] = df.get(tok, 0) + 1

    idf = {
        tok: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
        for tok, freq in df.items()
    }
    return tokenized_docs, idf, avgdl


def bm25_score(
    query_tokens: Set[str],
    doc_tokens: List[str],
    idf: Dict[str, float],
    avgdl: float,
    k1: float = 1.2,
    b: float = 0.75,
) -> float:
    """Compute Okapi BM25 score between a claim's tokens and one reference clause."""
    if not doc_tokens or not query_tokens:
        return 0.0

    tf_map: Dict[str, int] = {}
    for tok in doc_tokens:
        tf_map[tok] = tf_map.get(tok, 0) + 1

    score = 0.0
    dl = len(doc_tokens)
    denom_norm = k1 * (1.0 - b + b * dl / max(avgdl, 1.0))
    for qt in query_tokens:
        if qt in tf_map:
            f = tf_map[qt]
            w = idf.get(qt, 0.5)
            score += w * (f * (k1 + 1.0)) / (f + denom_norm)
    return score


def check_claim(
    claim_text: str,
    ref_sents: List[str],
    ref_tokenized: List[List[str]],
    idf: Dict[str, float],
    avgdl: float,
    full_ref_tokens: Set[str],
) -> Dict:
    """Align a single verifiable claim against reference clauses and assign a verdict."""
    c_tokens = content_tokens(claim_text)
    if not c_tokens:
        return {
            "claim": claim_text,
            "verdict": "SKIPPED",
            "score": 0.0,
            "evidence": [],
            "rationale": "No verifiable content tokens.",
        }

    # Rank every policy clause using BM25 (tie-break by overlap ratio).
    scored = []
    for idx, (rs, r_toks) in enumerate(zip(ref_sents, ref_tokenized)):
        overlap = c_tokens & set(r_toks)
        cov = len(overlap) / len(c_tokens)
        bm = bm25_score(c_tokens, r_toks, idf, avgdl)
        scored.append((idx, rs, bm, cov, overlap))

    scored.sort(key=lambda x: (x[2], x[3]), reverse=True)
    best_idx, best_sent, _, best_cov, best_overlap = scored[0]

    doc_overlap = c_tokens & full_ref_tokens
    doc_cov = len(doc_overlap) / len(c_tokens)

    evidence = [
        {
            "span_id": idx,
            "text": rs,
            "overlap_ratio": round(cov, 3),
            "bm25": round(bm, 3),
        }
        for idx, rs, bm, cov, ov in scored[:2]
        if len(ov) >= 1
    ]

    c_slots = extract_slots(claim_text)

    # 1. Zero lexical overlap AND no policy-domain cues -> OFF_TOPIC.
    if len(doc_overlap) == 0 and not c_slots["policy_commitment_cues"]:
        return {
            "claim": claim_text,
            "verdict": "OFF_TOPIC",
            "score": 0.0,
            "evidence": [],
            "rationale": (
                "Zero overlap with reference policy and no policy/support domain cues "
                f"(0/{len(c_tokens)} tokens)."
            ),
        }

    # 2. Low overall grounding on a policy-domain assertion -> UNSUPPORTED.
    unmatched = sorted(c_tokens - full_ref_tokens)
    if doc_cov < 0.25 and best_cov < 0.30:
        return {
            "claim": claim_text,
            "verdict": "UNSUPPORTED",
            "score": round(doc_cov, 3),
            "evidence": evidence[:1],
            "rationale": (
                f"On-domain policy assertion not grounded in reference "
                f"({len(doc_overlap)}/{len(c_tokens)} tokens matched); "
                f"unverified terms: {unmatched[:6]}."
            ),
        }

    # 3. High-precision slot, polarity, temporal, and antonym checks vs. top clause.
    e_slots = extract_slots(best_sent)
    contradictions: List[str] = []
    unsupported_reasons: List[str] = []

    for val in c_slots["currencies"]:
        if val not in e_slots["currencies"]:
            if e_slots["currencies"]:
                expected = [f"${x:g}" for x in e_slots["currencies"]]
                contradictions.append(
                    f"Currency conflict: claim states ${val:g}, matched clause states {expected}."
                )
            else:
                unsupported_reasons.append(
                    f"Invented monetary amount ${val:g} absent from matched clause."
                )

    for val in c_slots["percentages"]:
        if val not in e_slots["percentages"]:
            if e_slots["percentages"]:
                expected = [f"{x:g}%" for x in e_slots["percentages"]]
                contradictions.append(
                    f"Percentage conflict: claim states {val:g}%, matched clause states {expected}."
                )
            else:
                unsupported_reasons.append(
                    f"Invented percentage {val:g}% absent from matched clause."
                )

    for cd in c_slots["durations"]:
        same_unit = [ed for ed in e_slots["durations"] if ed["unit"] == cd["unit"]]
        if same_unit:
            if not any(ed["lo"] == cd["lo"] and ed["hi"] == cd["hi"] for ed in same_unit):
                contradictions.append(
                    f"Timeframe conflict: claim states '{cd['raw']}', "
                    f"matched clause states {[ed['raw'] for ed in same_unit]}."
                )
            elif cd["calendar"] and any(
                ed["business"] for ed in same_unit if ed["lo"] == cd["lo"]
            ):
                contradictions.append(
                    "Day-type conflict: claim states calendar days, matched clause specifies business days."
                )
        elif e_slots["durations"]:
            contradictions.append(
                f"Timeframe/unit mismatch: claim states '{cd['raw']}', "
                f"matched clause states {[ed['raw'] for ed in e_slots['durations']]}."
            )
        else:
            unsupported_reasons.append(
                f"Unsupported timeframe '{cd['raw']}' absent from matched clause."
            )

    for cc in c_slots["counts"]:
        same_noun = [ec for ec in e_slots["counts"] if ec["noun"] == cc["noun"]]
        if same_noun and not any(ec["val"] == cc["val"] for ec in same_noun):
            contradictions.append(
                f"Quantity/limit conflict: claim states '{cc['raw']}', "
                f"matched clause states {[ec['raw'] for ec in same_noun]}."
            )

    if c_slots["free_cues"] and e_slots["fee_cues"] and not e_slots["free_cues"]:
        contradictions.append(
            "Fee contradiction: claim asserts free/no fee, matched clause specifies a fee/charge."
        )
    elif c_slots["fee_cues"] and e_slots["free_cues"] and not e_slots["fee_cues"]:
        contradictions.append(
            "Fee contradiction: claim asserts a fee/charge, matched clause specifies free/waived."
        )

    if (
        c_slots["temporal_dir"]
        and e_slots["temporal_dir"]
        and c_slots["temporal_dir"] != e_slots["temporal_dir"]
        and len(c_slots["temporal_dir"]) == 1
        and len(e_slots["temporal_dir"]) == 1
    ):
        contradictions.append(
            f"Temporal contradiction: claim says {c_slots['temporal_dir']} "
            f"vs matched clause {e_slots['temporal_dir']}."
        )

    if best_cov >= 0.35:
        if (len(c_slots["neg_cues"]) % 2) != (len(e_slots["neg_cues"]) % 2):
            contradictions.append(
                f"Negation polarity flip: claim cues={c_slots['neg_cues']}, "
                f"matched clause cues={e_slots['neg_cues']}."
            )
        c_raw_set, e_raw_set = set(tokenize(claim_text)), set(tokenize(best_sent))
        for pos_set, neg_set in POLICY_ANTONYMS:
            if (c_raw_set & pos_set) and (e_raw_set & neg_set) and not (e_raw_set & pos_set):
                contradictions.append(
                    f"Antonym conflict: claim {c_raw_set & pos_set} "
                    f"vs matched clause {e_raw_set & neg_set}."
                )
            elif (c_raw_set & neg_set) and (e_raw_set & pos_set) and not (e_raw_set & neg_set):
                contradictions.append(
                    f"Antonym conflict: claim {c_raw_set & neg_set} "
                    f"vs matched clause {e_raw_set & pos_set}."
                )

    if contradictions:
        return {
            "claim": claim_text,
            "verdict": "CONTRADICTED",
            "score": round(best_cov, 3),
            "evidence": evidence[:1],
            "rationale": " ".join(contradictions),
        }

    if unsupported_reasons:
        verdict = "PARTIALLY_SUPPORTED" if best_cov >= 0.45 else "UNSUPPORTED"
        return {
            "claim": claim_text,
            "verdict": verdict,
            "score": round(best_cov, 3),
            "evidence": evidence[:1],
            "rationale": " ".join(unsupported_reasons),
        }

    # 4. Lexical coverage thresholds when no slot/polarity conflicts exist.
    novel_ratio = len(unmatched) / len(c_tokens)
    if best_cov >= 0.60 and novel_ratio <= 0.35:
        return {
            "claim": claim_text,
            "verdict": "SUPPORTED",
            "score": round(best_cov, 3),
            "evidence": evidence[:1],
            "rationale": (
                f"Supported by span {best_idx} "
                f"({len(best_overlap)}/{len(c_tokens)} content tokens) with no conflicts."
            ),
        }

    if doc_cov >= 0.65 and len(evidence) == 2 and novel_ratio <= 0.35:
        return {
            "claim": claim_text,
            "verdict": "SUPPORTED",
            "score": round(doc_cov, 3),
            "evidence": evidence[:2],
            "rationale": (
                f"Supported across 2 clauses "
                f"({len(doc_overlap)}/{len(c_tokens)} tokens) with no conflicts."
            ),
        }

    if best_cov >= 0.40 or doc_cov >= 0.45:
        return {
            "claim": claim_text,
            "verdict": "PARTIALLY_SUPPORTED",
            "score": round(max(best_cov, doc_cov), 3),
            "evidence": evidence[:2],
            "rationale": (
                f"Partially grounded ({len(doc_overlap)}/{len(c_tokens)} tokens); "
                f"unverified additions: {unmatched}."
            ),
        }

    return {
        "claim": claim_text,
        "verdict": "UNSUPPORTED",
        "score": round(max(best_cov, doc_cov), 3),
        "evidence": evidence[:1],
        "rationale": (
            f"Insufficient support ({len(doc_overlap)}/{len(c_tokens)} tokens); "
            f"unverified terms: {unmatched}."
        ),
    }
