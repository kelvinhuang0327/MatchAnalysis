# VOID activation decision record (template — not approved)

- Status: TEMPLATE_NOT_APPROVED
- Decision ID: TBD
- Date: TBD
- Owner: TBD
- Approver: TBD
- Effective scope: TBD
- `void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT`
- `void_grading_enabled: false`

This is a pre-activation template only. It does not approve, enable, or
implement VOID settlement grading, and it changes no settlement semantics.
Steps 1–5 in `docs/void-settlement-design.md` exist as contracts only; no
settlement path consumes them, cancelled games remain pending, and
non-FINAL results still fail closed. Activation requires a completed copy
of this record, explicit owner approval below, and a separate implementation
change that wires the contracts into settlement.

## Context

- Paper positions only; nothing here submits or supports real bets.
- Current behavior is authoritative in `docs/settlement-contract.md` until
  an approved decision record supersedes it.
- `SETTLEMENT_VOID` is a reserved status constant with no producer today.

## Activation preconditions

Every item must be checked with evidence linked in the completed record
before activation; an unchecked or `TBD` item blocks activation.

- [ ] Step 1 — Authority: VOID is graded only from explicit terminal
  evidence (`p44a.normalized_void_authority_input.v1`,
  `TERMINAL_NON_PLAYED`, `CANCELLED_NO_RESCHEDULE`,
  `will_not_be_played_or_completed: true`, score/winner fields rejected).
  Postponed/Suspended stay pending; absence of a FINAL result is never
  sufficient evidence. Trusted authority source(s): TBD.
- [ ] Step 2 — Contract extension: the terminal non-played status enters
  settlement through its explicit contract, never by overloading scores;
  tied/0-0 payloads are not reinterpreted as VOID.
- [ ] Step 3 — Economics: `p44a.void_grading_economics_contract.v1` is
  consumed as pinned — stake returned in full, net paper units `0`, paper
  cost `0`, counted in the `void` metric, excluded from the settled
  non-void and ROI denominators.
- [ ] Step 4 — Identity/idempotency:
  `p44a.void_identity_idempotency_contract.v1` is consumed as pinned —
  deterministic `void_identity_id`, idempotent replay of the same terminal
  fact, and conflicting FINAL/VOID records rejected fail-closed instead of
  overwriting the frozen record.
- [ ] Step 5 — Disclosure: `p44a.void_disclosure_contract.v1` and the
  `void_support` marker change only in the same change that ships VOID
  grading, with characterization tests updated deliberately — never
  silently and never ahead of the grading described.
- [ ] Prospective evidence: shadow evaluations
  (`p44a.void_prospective_evaluation_contract.v1`,
  `PROSPECTIVE_SHADOW_ONLY_NOT_SETTLED`) over an enumerated scope,
  summarized as `p44a.void_prospective_evaluation_summary_contract.v1`
  (exact replays counted once, conflicts rejected fail-closed), with
  exact declared-scope coverage proven as
  `p44a.void_prospective_scope_coverage_contract.v1` (no missing or
  unexpected positions), bound as
  `p44a.void_prospective_evidence_manifest_contract.v1` (summary and
  coverage pinned under one evidence digest), re-validated on
  re-read by its strict payload parser, and classified on
  re-submission (identical evidence replays idempotently, disjoint
  scopes are distinct, overlapping different evidence is rejected
  fail-closed rather than replacing reviewed evidence), accumulated
  as `p44a.void_prospective_evidence_manifest_registry_contract.v1`
  (pairwise-disjoint manifests pinned under one registry digest,
  exact re-submissions counted once), re-validated on re-read by
  its strict registry payload parser, are attached
  for owner review; they applied
  no settlement and left positions pending: TBD.
- [ ] Wiring: the settlement path that will consume the contracts, its
  producer of VOID records, and its persistence/replay behavior are named
  here with test evidence: TBD.
- [ ] Characterization tests in
  `tests/unit/test_void_settlement_contract.py` and the settlement tests
  are updated deliberately in the activation change, not weakened to pass.
- [ ] Historical/pending cancelled positions: backfill or leave pending
  is decided below, with the affected scope enumerated: TBD.
- [ ] Audit/observability: how a produced VOID record traces back to its
  authority evidence is demonstrated: TBD.

## Risks

| Risk | Mitigation required before activation |
| --- | --- |
| Postponed/Suspended or missing FINAL misgraded as VOID | Authority contract only; non-terminal statuses fail closed (step 1). |
| Wrong or premature authority evidence | Named trusted source(s), explicit attestation, audit trail to the evidence. |
| Stake/cost or denominator error distorting ROI | Economics contract pinned at net `0`/cost `0`, excluded denominators (step 3); metrics tests updated in the same change. |
| Duplicate settlement on replay | Deterministic identity and idempotent replay (step 4). |
| Later FINAL (or VOID after FINAL) overwriting a frozen record | Conflict rejection fail-closed, both directions (step 4). |
| Disclosure claiming support before grading exists | Marker changes only with the grading change (step 5). |
| Historical restatement from backfilling pending games | Explicit owner decision and enumerated scope before any backfill. |

## Rollback

- Trigger and who may invoke rollback: TBD.
- Revert the activation change so VOID grading is disabled again,
  `void_grading_enabled` returns to `false`, and the `void_support`
  marker returns to
  `NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT` in the same revert.
- After rollback, cancelled games remain pending and non-FINAL results
  fail closed, as today.
- Already-produced VOID records are never silently deleted or rewritten;
  whether they are frozen as-is, quarantined, or superseded is an owner
  decision recorded here before activation: TBD.
- Re-run the VOID contract and settlement characterization tests after
  rollback and attach the results: TBD.

## Owner decisions required

Activation is blocked until each item is decided and recorded here.

- [ ] Approve VOID activation at all: TBD (yes/no).
- [ ] Effective date and scope (provider namespaces, game types): TBD.
- [ ] Trusted authority source(s) and any terminal reasons beyond
  `CANCELLED_NO_RESCHEDULE`: TBD.
- [ ] Economics confirmation (full stake return, cost `0`, denominator
  exclusions): TBD.
- [ ] Conflict policy confirmation (reject, never overwrite): TBD.
- [ ] Historical/pending cancelled positions (backfill vs leave pending): TBD.
- [ ] Disclosure wording for the activation change: TBD.
- [ ] Rollback trigger, authority, and treatment of produced VOID records: TBD.

## Sign-off

- Owner signature/name: TBD
- Approver signature/name: TBD
- Date: TBD

Until sign-off is complete, this record remains `TEMPLATE_NOT_APPROVED`,
`void_grading_enabled: false`, and VOID settlement remains not supported.
