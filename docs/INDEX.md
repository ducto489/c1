# D1 Documentation Index

Updated: 2026-05-23

Use this file as the public documentation map.

## Read First

1. `README.md` - project framing, headline result, and current claims.
2. `docs/RUNBOOK.md` - commands for tests, artifact refreshes, GPU runs, and smoke checks.
3. `docs/offload_runtime_findings.md` - latest measured comparison of hook offload, stream offload, and selective recompute.

## Reference Docs

- `docs/decision.md` - claim boundary and evidence behind the current project decision.
- `docs/lit_positioning.md` - short positioning table against related work.

## Maintenance Rule

Keep public docs few and role-specific:

- `README.md` answers "what is this?"
- `docs/RUNBOOK.md` answers "how do I run it?"
- `docs/offload_runtime_findings.md` answers "what did the latest offload/recompute measurements show?"
- `docs/decision.md` answers "what claims are currently defensible?"

Prefer deleting or archiving snapshot-style handoff files once their current facts are covered by the README, runbook, and focused measurement memos.
