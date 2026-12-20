"""Public API for the zero-dependency policy grounding checker."""

import time
from typing import Dict, List, Set

from .omissions import detect_omissions
from .splitter import split_claims, split_sentences
from .verifier import build_bm25_index, check_claim

__all__ = ["check_answer"]


def check_answer(reference: str, answer: str) -> Dict:
    """Verify every claim in `answer` against `reference` and flag omitted caveats."""
    t0 = time.perf_counter()

    ref_sents = split_sentences(reference)
    ref_tokenized, idf, avgdl = build_bm25_index(ref_sents)
    full_ref_tokens = (
        set().union(*(set(r) for r in ref_tokenized)) if ref_tokenized else set()
    )

    raw_claims = split_claims(answer)
    results: List[Dict] = []
    matched_span_ids: Set[int] = set()

    for rc in raw_claims:
        if not rc["verifiable"]:
            results.append({
                "claim": rc["text"],
                "verdict": "SKIPPED",
                "score": None,
                "evidence": [],
                "rationale": f"Non-factual framing ({rc['skip_reason']}).",
            })
        else:
            res = check_claim(
                rc["text"],
                ref_sents,
                ref_tokenized,
                idf,
                avgdl,
                full_ref_tokens,
            )
            results.append(res)
            # Track touched policy clauses for topic-scoped omission tracing.
            if res["evidence"] and res["verdict"] in {
                "SUPPORTED",
                "PARTIALLY_SUPPORTED",
                "CONTRADICTED",
            }:
                matched_span_ids.add(res["evidence"][0]["span_id"])

    verifiable = [r for r in results if r["verdict"] != "SKIPPED"]
    counts: Dict[str, int] = {}
    for r in verifiable:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1

    # Priority order: any CONTRADICTED dominates; all OFF_TOPIC; all SUPPORTED; mixed; else UNSUPPORTED.
    if not verifiable:
        overall = "NO_CLAIMS"
    elif counts.get("CONTRADICTED", 0) > 0:
        overall = "CONTRADICTED"
    elif counts.get("OFF_TOPIC", 0) == len(verifiable):
        overall = "OFF_TOPIC"
    elif counts.get("SUPPORTED", 0) == len(verifiable):
        overall = "SUPPORTED"
    elif counts.get("SUPPORTED", 0) > 0 or counts.get("PARTIALLY_SUPPORTED", 0) > 0:
        overall = "PARTIALLY_SUPPORTED"
    else:
        overall = "UNSUPPORTED"

    omissions = detect_omissions(ref_sents, answer, matched_span_ids)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "overall_verdict": overall,
        "summary": {
            "total_claims": len(verifiable),
            "skipped_framing": len(results) - len(verifiable),
            "verdict_counts": counts,
            "omitted_required_facts": len(omissions),
            "latency_ms": round(elapsed_ms, 3),
        },
        "claims": results,
        "omissions": omissions,
    }
