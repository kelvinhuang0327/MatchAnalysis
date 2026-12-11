# VOID settlement support — design (grading not yet implemented)

Status: Phase 6 implemented steps 1–2 below as a contract only
(`NormalizedVoidAuthorityRecord` / `parse_normalized_void_authority_payload`
in `p44a_normalized_workflow_input.py`); Phase 7 adds step 3 as a
contract only (`VoidGradingEconomicsContract` /
`build_void_grading_economics_contract`, schema
`p44a.void_grading_economics_contract.v1`); Phase 8 adds step 4 as a
contract only (`VoidIdentityIdempotencyContract` /
`build_void_identity_idempotency_contract` /
`classify_void_identity_replay`, schema
`p44a.void_identity_idempotency_contract.v1`). No contract is consumed
by any settlement path. This changes no settlement semantics; the
current behavior in `docs/settlement-contract.md` remains authoritative
until a decision record supersedes it.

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
   never silently.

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
`void_support` disclosure marker is present, and no code path produces
a VOID settlement today. Implementing VOID grading (step 5, wiring the
contracts into settlement) must update those tests and this document
together with a decision record.
