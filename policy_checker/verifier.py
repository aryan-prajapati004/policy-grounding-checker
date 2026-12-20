"""BM25 evidence alignment and claim-level verification."""

import math
import re
from typing import Dict, List, Set, Tuple

from .splitter import content_tokens

# Distinguishes on-domain policy fabrications (UNSUPPORTED) from irrelevant chatter (OFF_TOPIC).
POLICY_DOMAIN_RE = re.compile(
    r"\b(policy|policies|refund|return|warranty|warranties|voucher|store credit|credit|"
    r"shipping|shipment|delivery|fee|charge|discount|eligible|eligibility|cancel|"
    r"cancellation|subscription|account|order|receipt|exchange|replace|replacement|"
    r"guarantee|guaranteed|kiosk|support|billing|plan|device|login|session|seat|"
    r"export|data|prorate|prorated)\b",
    re.I,
)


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

    has_domain_cue = bool(POLICY_DOMAIN_RE.search(claim_text))

    # 1. Zero lexical overlap AND no policy-domain cues -> OFF_TOPIC.
    if len(doc_overlap) == 0 and not has_domain_cue:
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

    # 3. Coverage-based support verdicts (slot/polarity checks are added in Step 5).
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
