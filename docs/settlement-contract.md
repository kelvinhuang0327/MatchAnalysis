# Settlement contract (current behavior)

This document locks in the current settlement behavior. It describes what
the code does today; changing any row is a contract change that needs its
own decision record. Every row names the characterization test that pins
it; `tests/unit/test_contract_and_report_index.py` fails if a row loses
its test reference or the referenced test disappears.

| Game state | Settlement behavior | Characterization test |
| --- | --- | --- |
| FINAL, non-tied integer scores | Settles WIN/LOSS using the odds frozen with the decision; paper cost is charged. | `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_all_final_settlement`; `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_partial_final_settlement`; `tests/unit/test_moneyline_paper_decision.py::MoneylinePaperDecisionTests::test_fixture_cli_end_to_end_bet_no_bet_settlement_metrics_and_isolation`; `tests/unit/test_moneyline_paper_decision.py::MoneylinePaperDecisionTests::test_loss_cost_and_zero_sample_metrics` |
| Scheduled / In Progress | Remains pending; no result is fabricated. | `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_all_pending_when_games_are_scheduled_or_in_progress` |
| Postponed | Remains pending until an authoritative FINAL result exists. | `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_postponed_suspended_cancelled_games_remain_pending` |
| Suspended | Remains pending until an authoritative FINAL result exists. | `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_postponed_suspended_cancelled_games_remain_pending` |
| Cancelled | Remains pending. The current official result contract does not support VOID grading (`void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT`), so cancelled games are **not** settled as VOID. | `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_postponed_suspended_cancelled_games_remain_pending`; `tests/unit/test_moneyline_paper_decision.py::MoneylinePaperDecisionTests::test_invalid_probability_is_excluded_and_current_contract_does_not_infer_void` |
| Tied FINAL | Rejected by the final-result authority (HOME/AWAY-only); does not settle. | `tests/unit/test_final_result_observation_contracts.py::FinalResultObservationContractTests::test_tied_final_score_fails_closed` |
| Conflicting FINAL result for an already settled game | Rejected; the frozen record is not overwritten. | `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_conflicting_final_result_rejected`; `tests/unit/test_p53a_daily_final_settlement.py::TestP53ADailyFinalSettlement::test_duplicate_replay_is_idempotent` |

## VOID: contract tests only, grading not enabled

VOID is **not** an active settlement behavior. Per
`docs/void-activation-decision-record.md` (DECIDED_DEFERRED,
`void_grading_enabled: false`), the rows below pin contract shapes only;
no settlement path grades VOID, and cancelled games stay pending as the
table above says. Activating VOID requires the trigger and single-change
procedure in that decision record, not an edit to this table alone.

| VOID contract clause | Pinned behavior | Contract test |
| --- | --- | --- |
| Non-final statuses fail closed; `VOID` constant reserved but unproduced | No producer emits a VOID settlement status today. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_non_final_statuses_fail_closed`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_status_constant_reserved_but_unproduced` |
| Authority input requires explicit terminal evidence, attestation, and reason; scores rejected | Only an explicit terminal non-played attestation parses. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_authority_contract_parses_explicit_terminal_evidence`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_authority_rejects_non_terminal_statuses`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_authority_requires_explicit_attestation_and_reason`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_authority_rejects_scores_and_wrong_schema` |
| Authority does not enable any result or settlement path | Parsing the contract cannot settle a position. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_authority_does_not_enable_result_or_settlement_path` |
| Refund economics when VOID is eventually graded | Stake returned in full, net paper units `0`, paper cost `0`, counted in the `void` metric, excluded from settled non-void and ROI denominators. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_grading_economics_contract_pins_step3_economics` |
| Identity/idempotency and FINAL conflicts | Replay is idempotent; FINAL-after-VOID and VOID-after-FINAL are rejected both ways. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_identity_replay_is_idempotent`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_identity_conflicting_final_rejected_both_ways` |
| Disclosure marker stays not-supported everywhere | `void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT` in sync across disclosure surfaces until activation. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_disclosure_contract_pins_step5_disclosure`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_support_disclosure_text_in_sync_everywhere` |
| Activation deferred (decision record) | Record must not claim approval or enabled grading. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_activation_decision_record_deferred` |
| Prospective evaluation is shadow-only | Prospective VOID evidence never claims a settled position. | `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_prospective_evaluation_is_shadow_only`; `tests/unit/test_void_settlement_contract.py::VoidSettlementContractTests::test_void_prospective_evaluation_rejects_settled_claims` |

Paper positions only; nothing here submits or supports real bets.
