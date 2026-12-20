import re
from typing import Dict, List, Set

STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "on", "at", "by", "for", "with", "about", "as",
    "into", "from", "that", "this", "these", "those", "it", "its",
    "they", "them", "their", "you", "your", "we", "our", "us", "i", "my",
    "me", "and", "or", "but", "so", "if", "then", "than", "when", "where",
    "which", "who", "whom", "whose", "what", "how", "there", "here",
    "has", "have", "had", "do", "does", "did", "will", "would", "shall",
    "should", "can", "could", "may", "might", "also", "just", "very",
    "such", "per", "via", "upon", "up", "out", "over", "under", "between",
    "through", "during", "while", "please", "thank", "thanks", "hello", "hi",
    "plus", "completely", "fully", "really", "actually", "simply", "any",
}

# Polite greetings, apologies, sign-offs, and meta-politeness
CONVERSATIONAL_PATTERNS = [
    r"^(hi|hello|hey|dear\s+\w+|good\s+(morning|afternoon|evening))\b[!.,\s]*$",
    r"^(hi|hello|hey)\s+there\b[!.,\s]*$",
    r"^(thanks|thank you|many thanks)\b.*$",
    r"^(hope\s+this\s+helps|i\s+hope\s+that\s+helps|happy\s+to\s+help|i'?d\s+be\s+happy\s+to\s+help|glad\s+to\s+help)\b.*$",
    r"^(let\s+me\s+know|please\s+let\s+(me|us)\s+know|feel\s+free\s+to\s+(ask|reach\s+out)|don'?t\s+hesitate\s+to)\b.*$",
    r"^(sure|certainly|of\s+course|absolutely|great\s+question|good\s+question)[!.,\s]*$",
    r"^(i'?m\s+)?(sorry|apologize)\s+(for|to\s+hear)\b.*$",
]

# Common policy inflections normalized cleanly without aggressive over-stemming
IRREGULAR_LEMMAS: Dict[str, str] = {
    "fees": "fee", "days": "day", "weeks": "week", "months": "month",
    "years": "year", "hours": "hour", "paid": "pay", "sent": "send",
    "issued": "issue", "issuing": "issue", "applies": "apply", "applied": "apply",
    "policies": "policy", "items": "item", "purchases": "purchase", "purchased": "purchase",
    "returns": "return", "returned": "return", "returning": "return",
    "refunds": "refund", "refunded": "refund", "refunding": "refund", "refundable": "refund",
    "non-refundable": "nonrefundable", "nonrefundable": "nonrefundable",
    "unused": "unuse", "unopened": "unopen", "opened": "open",
    "shipping": "ship", "shipped": "ship", "shipment": "ship", "shipments": "ship",
    "cancellations": "cancel", "cancelled": "cancel", "canceled": "cancel",
    "charges": "charge", "charged": "charge", "eligible": "eligible", "ineligible": "ineligible",
    "excluded": "exclude", "excluding": "exclude", "excludes": "exclude",
    "required": "require", "requires": "require", "requiring": "require", "mandatory": "require",
    "waived": "waive", "waives": "waive", "deducted": "deduct", "deducts": "deduct",
    "covered": "cover", "covers": "cover", "customers": "customer",
    "orders": "order", "receipts": "receipt", "devices": "device",
    "accounts": "account", "subscriptions": "subscription", "users": "user", "seats": "seat",
    "plans": "plan", "billed": "bill", "billing": "bill", "prorated": "prorate", "prorates": "prorate",
    "retroactively": "retroactive", "automatically": "automatic",
    "warranties": "warranty", "vouchers": "voucher", "packages": "package",
    "processed": "process", "processing": "process", "received": "receive",
    "damaged": "damage", "defective": "defect", "delivered": "delivery", "deliver": "delivery",
    "machines": "machine", "computers": "computer", "logins": "login", "sessions": "session",
    "simultaneously": "simultaneous", "active": "active", "exported": "export", "deleted": "delete",
}

FINITE_VERB_RE = re.compile(
    r"\b(is|are|was|were|be|can|cannot|can't|must|may|will|won't|should|do|does|don't|doesn't|"
    r"has|have|had|costs?|takes?|requires?|applies|apply|includes?|offers?|provides?|sends?|"
    r"gives?|allows?|covers?|deducts?|waives?|charges?|gets?|receives?|remains?|deletes?|exports?)\b",
    re.I,
)
CONDITIONAL_START_RE = re.compile(
    r"^(if|unless|except|provided|when|whenever|assuming|as long as)\b",
    re.I,
)
NUMERIC_FACT_RE = re.compile(
    r"\$\d+|\d+%|\b\d+\s*(days?|weeks?|months?|years?|hours?|devices?|seats?)\b",
    re.I,
)


def normalize_token(tok: str) -> str:
    t = tok.lower().strip(".,;:!?\"'()[]{}")
    if not t:
        return ""
    if t in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[t]
    if len(t) > 4:
        if t.endswith("ies"):
            t = t[:-3] + "y"
        elif t.endswith("ing") and len(t) > 5:
            t = t[:-3]
        elif t.endswith("ed") and len(t) > 4:
            t = t[:-2]
        elif t.endswith("es") and len(t) > 4 and not t.endswith("ees"):
            t = t[:-2]
        elif t.endswith("s") and not t.endswith("ss"):
            t = t[:-1]
    return IRREGULAR_LEMMAS.get(t, t)


def tokenize(text: str) -> List[str]:
    """Preserve currency ($8.99), percentages (15%), and hyphenated policy terms (non-refundable)."""
    raw = re.findall(r"\$?\d+(?:\.\d+)?%?|[a-zA-Z]+(?:-[a-zA-Z]+)*", text)
    return [normalize_token(r) for r in raw if normalize_token(r)]


def content_tokens(text: str) -> Set[str]:
    """Drop stopwords and 1-char noise to focus alignment on meaningful policy terms."""
    return {t for t in tokenize(text) if t not in STOPWORDS and len(t) > 1}


def split_sentences(text: str) -> List[str]:
    """Line-first sentence splitter that strips bullet/number prefixes and protects decimals/abbreviations."""
    sents: List[str] = []
    for line in text.strip().splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line.strip())
        if not line or line.endswith(":"):
            continue
        protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", line)
        protected = re.sub(
            r"\b(e\.g|i\.e|U\.S|U\.K|Mr|Mrs|Ms|Dr|Inc|Ltd|No|Sec)\.",
            lambda m: m.group(1) + "<DOT>",
            protected,
        )
        for chunk in re.split(r"(?<=[.!?])\s+", protected):
            s = chunk.replace("<DOT>", ".").strip()
            if s:
                sents.append(s)
    return sents


def is_conversational_framing(sentence: str) -> bool:
    """Detect polite framing, but NEVER skip sentences containing concrete numeric facts."""
    s = sentence.strip()
    s_low = s.lower()
    if NUMERIC_FACT_RE.search(s_low):
        return False
    if any(re.match(pat, s_low) for pat in CONVERSATIONAL_PATTERNS):
        return True
    if s.endswith("?") and len(content_tokens(s)) <= 8:
        return True
    return False


def split_claims(answer: str) -> List[Dict]:
    """Decompose an AI answer into atomic claims while keeping conditional exceptions intact."""
    claims: List[Dict] = []
    for sent in split_sentences(answer):
        if is_conversational_framing(sent):
            claims.append({"text": sent, "verifiable": False, "skip_reason": "conversational_framing"})
            continue

        # Always split on semicolons
        for sp in (p.strip() for p in re.split(r";\s+", sent) if p.strip()):
            # Split on ", and " / ", but " / ", however " only when BOTH sides are independent clauses
            # AND the right side doesn't start with a conditional modifier (if, unless, except, ...)
            coord_matches = list(re.finditer(r",\s+(and|but|however|additionally|furthermore)\s+", sp, flags=re.I))
            split_indices = []
            for m in coord_matches:
                lhs = sp[:m.start()].strip()
                rhs = sp[m.end():].strip()
                if FINITE_VERB_RE.search(lhs) and FINITE_VERB_RE.search(rhs) and not CONDITIONAL_START_RE.match(rhs):
                    split_indices.append((m.start(), m.end()))

            if not split_indices:
                subparts = [sp]
            else:
                subparts, prev = [], 0
                for start, end in split_indices:
                    subparts.append(sp[prev:start].strip(" ,"))
                    prev = end
                subparts.append(sp[prev:].strip(" ,"))

            for p in subparts:
                if not p:
                    continue
                if is_conversational_framing(p):
                    claims.append({"text": p, "verifiable": False, "skip_reason": "conversational_framing"})
                else:
                    claims.append({"text": p, "verifiable": True, "skip_reason": None})
    return claims
