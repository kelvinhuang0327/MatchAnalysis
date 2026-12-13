# VOID activation decision record

- Status: DECIDED_DEFERRED
- Decision ID: VOID-2026-12-13
- Date: 2026-12-13
- Owner: Kelvin (accepted the recommendation below)
- `void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT`
- `void_grading_enabled: false`

## Decision

1. **Rule when VOID is graded:** stake returned in full, net paper units
   `0`, paper cost `0`, counted in the `void` metric, excluded from the
   settled non-void and ROI denominators. This is the rule already pinned
   by `p44a.void_grading_economics_contract.v1`; no "count as a loss" rule.
2. **Activation is deferred.** No settlement path grades VOID yet, so
   cancelled games stay pending exactly as `docs/settlement-contract.md`
   says. Reason: every settlement and admission file in this repository
   contains 0 cancelled games (20 postponed, which correctly stay
   pending), and positions are paper only. Wiring VOID now would change
   the disclosure marker and several pinned contracts to settle nothing.
3. **No more VOID contract phases.** The contracts from steps 1–5 and the
   prospective-evidence contracts in `docs/void-settlement-design.md`
   (`p44a.normalized_void_authority_input.v1`,
   `p44a.void_identity_idempotency_contract.v1`,
   `p44a.void_disclosure_contract.v1`, the
   `p44a.void_prospective_*` contracts) stay as they are and are not
   extended.
4. **Trigger to activate:** the first daily settlement whose
   `finality_status_counts` shows a `Cancelled` target game. Then one
   change wires the economics above into that settlement path, changes
   the `void_support` marker in the same change, and updates the
   characterization tests deliberately.
5. **Conflicts:** a later FINAL after VOID, or VOID after FINAL, is
   rejected; the frozen record is never overwritten.
6. **History:** cancelled positions from before activation are not
   backfilled.

Paper positions only; nothing here submits or supports real bets.
