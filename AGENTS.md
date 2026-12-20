# AGENTS.md

## Goal & Scope
Build a transparent, deterministic policy-grounded claim checker CLI & Python library
for a 1-hour evaluation assessment. Read @BRIEF.md first.

## Hard Constraints
- Python 3.10+ standard library ONLY (zero pip installs, zero API keys, zero model downloads).
- Deterministic output: identical inputs must always yield identical JSON outputs.
- Generalize across domains: never hardcode example policy sentences or test keywords;
  the same engine must pass both retail-returns and SaaS-subscription policies.
- Never include secrets, API tokens, or employer code.

## Commands (Definition of Done)
- Run all tests: `python3 -m unittest discover -s tests -v`
- Run built-in demo: `python3 -m policy_checker --demo`
- Check custom files: `python3 -m policy_checker --ref <file> --answer <file> --json`

## Review Standards
- Every claim verdict must cite matched reference span IDs, verbatim text, and rationale.
- Tests must assert per-claim verdicts and matched spans, not only document-level labels.
- Keep implementation clean and reviewable (~250–350 LOC across focused modules).