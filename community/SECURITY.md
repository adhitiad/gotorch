# Security Policy

## Reporting a vulnerability
Do not disclose exploitable vulnerabilities in public issues or discussions. Use GitHub's private vulnerability reporting / Security Advisories feature for this repository. If that channel is unavailable, contact the repository owner privately through a verified GitHub contact route.

## Include
- Affected commit, tag, or version.
- Impact and attack preconditions.
- Minimal reproduction or proof of concept.
- Suggested mitigation, if known.

Do not include real credentials, private user data, or destructive payloads.

## Response
The project lead will acknowledge reports as soon as reasonably possible, validate impact, coordinate a fix, and agree on disclosure timing with the reporter. No fixed SLA is promised while the project is volunteer-maintained.

## Severity triage
After validation the project lead assigns one severity; severity sets patch priority and disclosure handling, not certainty about impact.

| Severity | Meaning for GoTorch |
|---|---|
| Critical | Unauthenticated code execution, arbitrary file/data access, or takeover through a supported boundary (for example a model/checkpoint parser or a remote worker endpoint) |
| High | An explicit security control is fully defeated with real consequences: authentication bypass, cross-boundary read/write, or unsafe deserialization reachable from untrusted input |
| Medium | A real boundary violation with limited blast radius or uncommon preconditions |
| Low | Disclosure of non-secret internals or minimal-impact weakness |
| Informational | Hardening observation without a demonstrated boundary violation |

Reports that cannot be validated against a concrete trust boundary are tracked as hardening notes, not vulnerabilities.

## Handling process
1. **Intake.** Private report only (above). The project lead acknowledges receipt and opens a private tracking item; targets below are goals, not guarantees, while the project is volunteer-maintained: acknowledge within 5 business days, complete initial validation within 15 business days.
2. **Validation.** Reproduce locally with dummy data and the smallest test case. Fixes land with regression tests that contain no live exploit payloads or secrets.
3. **Fix and release.** Patch the root cause at the enforcing boundary, classify the compatibility impact, and publish with the smallest safe version bump, a changelog entry, and migration notes when a contract changes (security exception rules in `docs/public/guides/API_STABILITY.md`).
4. **Advisory and disclosure.** Publish a GitHub Security Advisory (GHSA) with the fixed version and upgrade guidance at the time coordinated with the reporter; credit the reporter unless they prefer anonymity. Do not disclose details before the fix is available.
5. **Dependency vulnerabilities** follow the same intake for reachable impact, and the cadence in `docs/public/guides/SUPPLY_CHAIN.md` (per-change gates, the weekly scheduled supply-chain review workflow, and the release gate).

## Scope
Security reports should focus on vulnerabilities in this repository and its supported build, runtime, and release processes. Third-party dependency vulnerabilities should include the affected dependency and reachable impact.
