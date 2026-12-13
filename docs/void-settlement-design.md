# VOID settlement support — design (grading not yet implemented)

Decision 2026-12-13 (`docs/void-activation-decision-record.md`): refund
rule confirmed, activation deferred until the first cancelled game, and no
further contract phases.

Status: Phase 6 implemented steps 1–2 below as a contract only
(`NormalizedVoidAuthorityRecord` / `parse_normalized_void_authority_payload`
in `p44a_normalized_workflow_input.py`); Phase 7 adds step 3 as a
contract only (`VoidGradingEconomicsContract` /
`build_void_grading_economics_contract`, schema
`p44a.void_grading_economics_contract.v1`); Phase 8 adds step 4 as a
contract only (`VoidIdentityIdempotencyContract` /
`build_void_identity_idempotency_contract` /
`classify_void_identity_replay`, schema
`p44a.void_identity_idempotency_contract.v1`); Phase 9 adds step 5 as
a contract only (`VoidDisclosureContract` /
`build_void_disclosure_contract`, schema
`p44a.void_disclosure_contract.v1`). No contract is consumed by any
settlement path. This changes no settlement semantics; the current
behavior in `docs/settlement-contract.md` remains authoritative until
a decision record supersedes it. Phase 10 adds
`docs/void-activation-decision-record.md`, a `TEMPLATE_NOT_APPROVED`
pre-activation template listing preconditions, risks, rollback, and
owner decisions; it approves and enables nothing. Phase 11 adds a
prospective (shadow) evaluation contract
(`VoidProspectiveEvaluationContract` /
`build_void_prospective_evaluation_contract`, schema
`p44a.void_prospective_evaluation_contract.v1`) binding steps 1-5
into pre-activation evidence; it settles nothing. Phase 12 adds a
prospective evaluation summary contract
(`VoidProspectiveEvaluationSummaryContract` /
`build_void_prospective_evaluation_summary_contract`, schema
`p44a.void_prospective_evaluation_summary_contract.v1`) aggregating
shadow evaluations over an enumerated scope for owner review; it
settles nothing. Phase 13 adds a prospective scope-coverage contract
(`VoidProspectiveScopeCoverageContract` /
`build_void_prospective_scope_coverage_contract`, schema
`p44a.void_prospective_scope_coverage_contract.v1`) proving a summary
covers exactly its declared scope; it settles nothing. Phase 14 adds a
prospective evidence-manifest contract
(`VoidProspectiveEvidenceManifestContract` /
`build_void_prospective_evidence_manifest_contract`, schema
`p44a.void_prospective_evidence_manifest_contract.v1`) binding a summary
to its exact coverage proof under one canonical evidence digest; it
settles nothing. Phase 15 adds a strict manifest payload parser
(`parse_void_prospective_evidence_manifest_payload`) so stored
owner-review evidence is re-validated on re-read — exact keys,
JSON-native types, canonical decimal text, and the constructor's
scope/economics/disclosure/not-settled/digest checks — instead of
being trusted; it settles nothing. Phase 16 adds manifest
replay/conflict classification
(`classify_void_prospective_evidence_manifest_replay`): identical
re-submitted evidence is an idempotent replay, a disjoint scope is
distinct evidence, and different evidence overlapping a frozen
scope is rejected fail-closed instead of replacing what an owner
reviewed; it settles nothing. Phase 17 adds a prospective evidence
manifest registry contract
(`VoidProspectiveEvidenceManifestRegistryContract` /
`build_void_prospective_evidence_manifest_registry_contract`, schema
`p44a.void_prospective_evidence_manifest_registry_contract.v1`)
pinning a set of frozen manifests as one tamper-evident record:
distinct manifests must be pairwise scope-disjoint, exact
re-submissions count once as `replayed_manifest_count`, and one
`registry_digest` binds the sorted manifest evidence digests to the
union scope and totals; it settles nothing. Phase 18 adds a strict
registry payload parser
(`parse_void_prospective_evidence_manifest_registry_payload`) so a
stored registry is re-validated on re-read — exact keys,
JSON-native types, canonical decimal text, and the constructor's
scope/count/economics/disclosure/not-settled/digest checks —
instead of being trusted; it settles nothing.

## Current state

- Cancelled games remain pending. The official result contract accepts
  only `FINAL` results (`parse_normalized_result_payload` fails closed
  with `P43A_NON_FINAL_RESULT_FAIL_CLOSED` for `VOID`, `Cancelled`, or
  any other non-FINAL status), so no VOID settlement can be produced.
- Metrics already reserve a `void` count and disclose
  `void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT`;
  `SETTLEMENT_VOID` exists as a status constant with no producer.
- The authority contract now parses explicit terminal evidence only:
  schema `p44a.normalized_void_authority_input.v1`, status
  `TERMINAL_NON_PLAYED`, terminal reason `CANCELLED_NO_RESCHEDULE`, and
  `will_not_be_played_or_completed: true`, with score/winner fields
  rejected. No settlement path consumes this record yet, and it cannot
  enter the FINAL result contract, so such games still remain pending.
- The grading/economics contract now pins step 3 against authority
  evidence only (re-validated at build time): stake returned in full,
  net paper units `0`, paper cost `0`, counted in the `void` metric,
  excluded from the settled non-void and ROI denominators. Inconsistent
  economics fail closed at construction. No settlement path consumes
  this contract yet, so it grades and settles nothing.
- The identity/idempotency contract now pins step 4 against authority
  evidence plus the economics contract (both re-validated/bound at
  build time): `void_identity_id` deterministically binds position
  (`prediction_row_id`) + provider game identity + terminal/VOID
  statuses, excluding observation time/source so re-observing the same
  terminal fact replays idempotently; a different identity for the
  same position/game, a later FINAL after VOID, or a VOID after FINAL
  is rejected fail-closed rather than overwriting the frozen record.
  No settlement path consumes this contract yet, so it grades and
  settles nothing.
- The disclosure contract now pins step 5: `void_support` is exactly
  `NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT` (the single
  `VOID_SUPPORT_NOT_SUPPORTED` constant metrics disclose),
  `void_grading_enabled` is `false`, and the marker may only change
  in the same change that ships VOID grading, with a decision record
  and deliberate characterization-test updates — never silently and
  never ahead of the grading it describes. Claiming support or
  enabled grading fails closed at construction. No settlement path
  consumes this contract yet, so it grades and settles nothing.
- The prospective evaluation contract now reports, from authority +
  economics + identity + disclosure bound to the same position/game,
  the outcome VOID grading would produce if activated
  (`WOULD_BE_VOID_IF_ACTIVATED`, stake returned, net/cost `0`), in
  `PROSPECTIVE_SHADOW_ONLY_NOT_SETTLED` mode: `settlement_applied`
  is false, the position remains pending, grading stays disabled,
  and owner approval is still required. Claiming a settlement was
  applied or approval is unnecessary fails closed. No settlement
  path consumes it, so it grades and settles nothing.
- The prospective summary contract now aggregates shadow evaluations
  over an explicitly enumerated scope (empty scope rejected): exact
  replays of the same `void_identity_id` count once and are reported
  as `replayed_duplicate_count`, the same identity with different
  evidence or a second identity for the same position is rejected
  fail-closed, and totals report the stake VOID grading would return
  if activated at net/cost `0`. `settlement_applied` is false, every
  position remains pending, grading stays disabled, and owner
  approval is still required. No settlement path consumes it, so it
  grades and settles nothing.
- The prospective scope-coverage contract now binds a summary to the
  explicitly enumerated positions an owner review claims to cover:
  a missing pending position, an unexpected position outside the
  declared scope, an empty scope, or a duplicated scope entry is
  rejected fail-closed, so partial shadow evidence cannot pass as
  complete coverage. `settlement_applied` is false, every position
  remains pending, grading stays disabled, and owner approval is
  still required. No settlement path consumes it, so it grades and
  settles nothing.
- The prospective evidence-manifest contract now binds a summary's
  totals/replay count to its exact scope-coverage proof (same
  positions, identities, and count; a mismatched pairing is rejected
  fail-closed) and pins both payloads under one canonical
  `evidence_digest`, so owner-review evidence cannot swap totals or
  coverage after the fact without the digest mismatching.
  `settlement_applied` is false, every position remains pending,
  grading stays disabled, and owner approval is still required. No
  settlement path consumes it, so it grades and settles nothing.
- Re-submitted manifest evidence is now classified against the
  frozen manifest (both re-validated first): identical payload and
  digest replay idempotently, disjoint scopes are distinct, and any
  overlapping scope carrying different totals, identities, or replay
  count -- including partial overlap -- is rejected fail-closed.
  `settlement_applied` is false, every position remains pending,
  grading stays disabled, and owner approval is still required. No
  settlement path consumes it, so it grades and settles nothing.
- A registry of frozen manifests now pins accumulated owner-review
  evidence as one record (empty registry rejected, every manifest
  re-validated): identical manifests count once with the replay
  reported, distinct manifests must cover pairwise disjoint scopes
  so overlapping different evidence is rejected fail-closed instead
  of double-counting a position, input order does not matter, and
  the `registry_digest` binds the manifest digests to the union
  scope and totals. `settlement_applied` is false, every position
  remains pending, grading stays disabled, and owner approval is
  still required. No settlement path consumes it, so it grades and
  settles nothing.
- A stored registry is now re-validated on re-read by its strict
  payload parser: exact keys (no settled outcome smuggled
  alongside), JSON-native types, canonical decimal text, and the
  constructor's scope/count/economics/disclosure/not-settled/
  registry-digest checks, so swapped totals, a dropped replay
  count, or a settled claim in the file is rejected fail-closed
  instead of trusted. `settlement_applied` is false, every
  position remains pending, grading stays disabled, and owner
  approval is still required. No settlement path consumes it, so
  it grades and settles nothing.
- Paper positions only; nothing here submits or supports real bets.

## Design for future VOID support

1. **Authority first**: VOID may only be graded from an authoritative
   official result record that explicitly states the game will not be
   played/completed (e.g. cancelled with no reschedule). Postponed and
   Suspended must stay pending; absence of a FINAL result is never
   sufficient evidence for VOID.
2. **Contract extension**: extend the normalized result contract with an
   explicit terminal non-played status instead of overloading scores;
   tied/0-0 payloads must not be reinterpreted as VOID.
3. **Economics**: a VOID settlement returns the paper stake: net paper
   units `0`, no paper cost charged, excluded from the settled
   non-void denominator and from ROI; counted in the `void` metric.
4. **Identity/idempotency**: VOID settlements use the same identity
   discipline as WIN/LOSS (position + provider game identity + status),
   replay is idempotent, and a later conflicting FINAL (or VOID after
   FINAL) is rejected rather than overwriting the frozen record.
5. **Disclosure**: when VOID grading ships, `void_support` changes in
   the same change, with characterization tests updated deliberately —
   never silently. Until then the disclosure contract (Phase 9) pins
   the not-supported marker and disabled grading, and tests keep the
   marker in sync across metrics and disclosure text.

## Preconditions locked by tests

`tests/unit/test_void_settlement_contract.py` pins the preconditions
above against current behavior: non-FINAL statuses fail closed, only
explicit terminal authority evidence parses (provider statuses, missing
attestation, unsupported reasons, and score fields are rejected), the
economics contract pins stake-return/net-zero/cost-zero/denominator
rules and rejects invalid stakes, tampered authority records, and
inconsistent economics, the identity contract pins deterministic
identity/idempotent replay/conflict rejection and rejects tampered
identities, mismatched economics, and overwrite policies, the
prospective evaluation contract pins shadow-only/not-settled/
pending/owner-approval-required and rejects mixed-position evidence
and settled claims, the prospective summary contract pins
enumerated-scope aggregation/idempotent-replay counting/conflict
rejection and rejects empty scope and settled claims, the
prospective scope-coverage contract pins exact declared-scope
coverage and rejects missing/unexpected/empty/duplicated scope and
settled claims, the prospective evidence-manifest contract pins the
summary/coverage binding and evidence digest and rejects mismatched
pairings, tampered totals/digests, and settled claims, the manifest
payload parser pins round-trip re-validation and rejects bad shape,
non-canonical decimals, and tampered or settled payloads, the manifest
replay classifier pins idempotent identical replay, distinct disjoint
evidence, and overlapping-scope conflict rejection, the manifest
registry contract pins pairwise-disjoint accumulation, replay
counting, order-independent registry digest, and rejects empty,
invalid, conflicting, tampered, and settled registries, the registry
payload parser pins round-trip re-validation and rejects bad shape,
non-canonical decimals, and tampered or settled payloads, the
disclosure contract pins the not-supported `void_support` marker,
disabled grading, and the change-only-with-grading policy, rejects
claiming support or enabled grading, and keeps the marker in sync
across metrics, this document, the settlement contract, and the
disclosure template, and no code path produces a VOID settlement
today. Implementing VOID grading (wiring the contracts into
settlement) must update those tests and this document together with
a decision record, changing `void_support` in that same change.
