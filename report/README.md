# Report index

One row per top-level directory under `report/`.
`tests/unit/test_contract_and_report_index.py` fails if a directory is
added or removed without updating this index, or if a row's status is
not `current`/`superseded`.

Status definitions:

- `current` — the latest committed artifact for its stage; no later
  report recomputes the same stage/cohort to replace it. Pipeline
  successors (a later stage consuming this report) do not supersede it.
- `superseded` — replaced by a named successor that recomputes the same
  stage/cohort; kept for provenance only, do not cite its numbers.

Rebaseline note: PR #33 regenerated `p20a_p13_walk_forward_reconstruction`,
`p20b_first_non_synthetic_historical_feedback`, and
`p21a_non_synthetic_learning_candidates` on the new baseline `8413fba1`
(the original legacy coefficients `5a0e7a0a…` are not bit-reproducible;
coefficient/intercept delta ≤7.12e-5, parity tolerance `1e-4`). The
pre-#33 contents at those same paths are superseded; the current
contents are the `8413fba1` regeneration.

| Report | Status | Basis |
| --- | --- | --- |
| `moneyline_paper_decision_v1` | current | Live paper-decision state container; nested `p52a_f_identity_fix_v1/` is the current identity-fixed run, the top-level `paper_state.json`/`acquisition/` from before that fix are superseded by it (kept for provenance). |
| `p15b_real_schedule_admission` | current | P15B admission stage artifact; consumed by P15C, not recomputed since. |
| `p15c_admitted_prediction_observation_snapshot` | current | P15C snapshot stage artifact; pinned by characterization tests. |
| `p16a_final_result_attachment` | current | P16A attachment stage artifact; pinned by characterization tests. |
| `p16b_prediction_evaluation_scorecard` | current | P16B scorecard stage artifact; pinned by characterization tests. |
| `p17a_prediction_feedback_ledger` | current | P17A feedback ledger stage artifact; pinned by characterization tests. |
| `p18a_result_only_paper_decision_replay` | current | P18A replay stage artifact; pinned by characterization tests. Later paper workflows are separate stages, not a recomputation of this replay. |
| `p19a_moneyline_inference_vertical_slice` | current | P19A inference slice artifact; legacy-parity characterization reference. |
| `p20a_p13_walk_forward_reconstruction` | current | Regenerated on baseline `8413fba1` by PR #33; pre-#33 contents superseded. |
| `p20b_first_non_synthetic_historical_feedback` | current | Regenerated on baseline `8413fba1` by PR #33 (chain from P20A); pre-#33 contents superseded. |
| `p21a_non_synthetic_learning_candidates` | current | Regenerated on baseline `8413fba1` by PR #33 (chain from P20B); pre-#33 contents superseded. P21B is a multifold extension, not a replacement. |
| `p21b_contiguous_multifold_historical_candidates` | current | P21B multifold candidate artifact; pinned by characterization tests. |
| `p22a_game_level_training_dataset` | current | P22A training dataset artifact; fingerprint referenced by P22B/P23A/P23B summaries. |
| `p22b_moneyline_challenger` | current | P22B challenger artifact (macOS legacy-fit runtime); fingerprint referenced by P23A/P23B summaries. |
| `p23a_strictly_future_oos` | current | P23A single-fold OOS artifact; P23B is the multifold extension, not a replacement. |
| `p23b_contiguous_multifold_oos` | current | P23B multifold OOS artifact. |
| `p23f2_official_future_fold` | current | P23F2 official future-fold artifact; pinned by characterization tests. |
| `p24c_promoted_moneyline_shadow_batch` | current | P24C promoted shadow batch artifact; pinned by characterization tests. |
| `p25a_promoted_moneyline_feedback` | current | P25A promoted feedback artifact; pinned by characterization tests. |
| `p28ab_tsl_aligned_moneyline_edge` | current | P28AB TSL-aligned edge batch; source cohort for P29A/P30A, not recomputed since. |
| `p29a_moneyline_market_movement` | current | P29A market-movement artifact derived from P28AB. |
| `p30a_moneyline_paper_analysis` | current | P30A paper analysis artifact; pinned by characterization tests. |
| `p32a_tsl_acquisition` | current | P32A TSL acquisition artifact with source payload hashes. |
| `p34a_daily_moneyline_settlement_feedback` | current | P34A daily settlement/feedback snapshot; synthetic identity snapshot (live-smoke rows skipped), not live evidence. |
| `p36a_offline_moneyline_retraining_baseline` | current | P36A retraining baseline; preserved as the baseline inside P37A summary. |
| `p37a_rolling_walk_forward_oos` | current | P37A rolling OOS artifact; source for P39A market join. |
| `p38a_rolling_probability_calibration` | current | P38A calibration artifact derived from P37A windows. |
| `p39a_tsl_moneyline_market_join` | current | P39A market-join artifact over P37A OOS rows. |
| `p40a_moneyline_paper_bet_pass` | current | P40A BET/PASS baseline artifact. |
| `p41a_walk_forward_ev_margin_policy` | current | P41A EV-margin policy artifact. |
| `p42a_offline_end_to_end_paper_workflow` | current | P42A offline workflow rehearsal artifact; P43A is the two-phase successor stage, not a recomputation of this rehearsal. |
| `p43a_two_phase_paper_workflow` | current | P43A two-phase workflow artifact. |
| `p44a_source_agnostic_prospective_input` | current | P44A prospective input boundary artifact. |
| `p45a_prospective_paper_run_ledger` | current | P45A prospective paper run ledger artifact. |
| `p50c_prospective_prediction_shadow_ledger` | current | P50C prospective shadow ledger (intake/ledger/runs/corrections); the live prospective record, corrections applied via `corrections/` receipts rather than rewriting runs. |

No top-level report directory is wholly `superseded` today: the only
superseded contents are the pre-#33 versions of P20A/P20B/P21A and the
pre-identity-fix top-level state inside `moneyline_paper_decision_v1`,
both noted in their rows above. When a future report recomputes an
existing stage/cohort, flip that row to `superseded` and name the
successor in its Basis in the same change.

Paper positions only; nothing here submits or supports real bets.
