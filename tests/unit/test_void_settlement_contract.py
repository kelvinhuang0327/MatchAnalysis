"""Contract tests pinning VOID preconditions (design: docs/void-settlement-design.md).

VOID settlement grading is not implemented. Phase 6 added the authority
contract (explicit terminal non-played evidence), Phase 7 the
grading/economics contract, Phase 8 the identity/idempotency
contract, Phase 9 the disclosure contract, Phase 10 the
not-approved activation decision-record template, and Phase 11 the
prospective (shadow) evaluation contract, and Phase 12 the
prospective evaluation summary contract, and Phase 13 the
prospective scope-coverage contract, and Phase 14 the
prospective evidence-manifest contract, Phase 15 its strict
payload re-validation parser, Phase 16 manifest replay/conflict
classification, Phase 17 manifest registry, Phase 18 its strict
payload re-validation parser, Phase 19 registry replay/conflict
classification, and Phase 20 registry merge; none is consumed by
any settlement path. These tests lock the fail-closed behavior so
enabling VOID grading must change them deliberately, together with a
decision record.
"""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import unittest

from match_analysis.application.use_cases.moneyline_paper_decision import (
    SETTLEMENT_VOID,
)
from match_analysis.application.use_cases.p44a_normalized_workflow_input import (
    P44A_VOID_AUTHORITY_INPUT_SCHEMA,
    P44A_VOID_DISCLOSURE_SCHEMA,
    P44A_VOID_GRADING_ECONOMICS_SCHEMA,
    P44A_VOID_IDENTITY_IDEMPOTENCY_SCHEMA,
    P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_REGISTRY_SCHEMA,
    P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA,
    P44A_VOID_PROSPECTIVE_EVALUATION_SCHEMA,
    P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA,
    P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA,
    TERMINAL_NON_PLAYED_STATUS,
    VOID_CONFLICT_POLICY,
    VOID_DISCLOSURE_CHANGE_POLICY,
    VOID_PROSPECTIVE_EVALUATION_MODE,
    VOID_PROSPECTIVE_OUTCOME,
    VOID_REPLAY_POLICY,
    VOID_SUPPORT_NOT_SUPPORTED,
    NormalizedResultRecord,
    VoidDisclosureContract,
    VoidGradingEconomicsContract,
    VoidIdentityIdempotencyContract,
    VoidProspectiveEvaluationContract,
    VoidProspectiveEvidenceManifestContract,
    VoidProspectiveEvidenceManifestRegistryContract,
    VoidProspectiveEvaluationSummaryContract,
    VoidProspectiveScopeCoverageContract,
    build_void_disclosure_contract,
    build_void_grading_economics_contract,
    build_void_identity_idempotency_contract,
    build_void_prospective_evaluation_contract,
    build_void_prospective_evidence_manifest_contract,
    build_void_prospective_evidence_manifest_registry_contract,
    build_void_prospective_evaluation_summary_contract,
    build_void_prospective_scope_coverage_contract,
    classify_void_identity_replay,
    classify_void_prospective_evidence_manifest_registry_replay,
    classify_void_prospective_evidence_manifest_replay,
    merge_void_prospective_evidence_manifest_registry_contracts,
    parse_normalized_result_payload,
    parse_normalized_void_authority_payload,
    parse_void_prospective_evidence_manifest_payload,
    parse_void_prospective_evidence_manifest_registry_payload,
)


def _payload(status: str) -> dict[str, object]:
    payload = NormalizedResultRecord(
        prediction_row_id="fixture-row-1",
        provider_namespace="MLB_STATS_API",
        provider_game_id="fixture-game-1",
        game_number=1,
        status="FINAL",
        home_score=3,
        away_score=2,
        result_observed_at_utc="2026-08-02T00:30:00Z",
        source_identity="FIXTURE_OFFICIAL_RESULT",
        game_type="R",
    ).to_payload()
    payload["status"] = status
    return payload


def _void_authority_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": P44A_VOID_AUTHORITY_INPUT_SCHEMA,
        "prediction_row_id": "a" * 64,
        "provider_namespace": "MLB_STATS_API",
        "provider_game_id": "fixture-game-1",
        "game_number": 1,
        "status": TERMINAL_NON_PLAYED_STATUS,
        "terminal_reason": "CANCELLED_NO_RESCHEDULE",
        "will_not_be_played_or_completed": True,
        "authority_observed_at_utc": "2026-08-02T00:30:00Z",
        "source_identity": "FIXTURE_OFFICIAL_RESULT",
        "game_type": "R",
    }
    payload.update(overrides)
    return payload


class VoidSettlementContractTests(unittest.TestCase):
    def test_non_final_statuses_fail_closed(self) -> None:
        for status in ("VOID", "Cancelled", "Postponed", "Suspended"):
            with self.subTest(status=status):
                with self.assertRaisesRegex(
                    RuntimeError, "P43A_NON_FINAL_RESULT_FAIL_CLOSED"
                ):
                    parse_normalized_result_payload(_payload(status))

    def test_void_status_constant_reserved_but_unproduced(self) -> None:
        self.assertEqual(SETTLEMENT_VOID, "VOID")
        source_root = Path(__file__).resolve().parents[2] / "src"
        producers = [
            path
            for path in source_root.rglob("*.py")
            if '"status": SETTLEMENT_VOID' in path.read_text(encoding="utf-8")
            or "'status': SETTLEMENT_VOID" in path.read_text(encoding="utf-8")
        ]
        self.assertEqual(producers, [])

    def test_void_authority_contract_parses_explicit_terminal_evidence(self) -> None:
        record = parse_normalized_void_authority_payload(_void_authority_payload())
        self.assertEqual(record.status, TERMINAL_NON_PLAYED_STATUS)
        self.assertEqual(record.to_payload(), _void_authority_payload())
        # Contract only: no outcome projection for settlement to consume.
        self.assertFalse(hasattr(record, "to_p40_outcome"))

    def test_void_authority_rejects_non_terminal_statuses(self) -> None:
        for status in ("VOID", "Cancelled", "Postponed", "Suspended", "FINAL"):
            with self.subTest(status=status):
                with self.assertRaisesRegex(
                    RuntimeError, "VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED"
                ):
                    parse_normalized_void_authority_payload(
                        _void_authority_payload(status=status)
                    )

    def test_void_authority_requires_explicit_attestation_and_reason(self) -> None:
        for overrides, code in (
            (
                {"will_not_be_played_or_completed": False},
                "VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED",
            ),
            (
                {"will_not_be_played_or_completed": "true"},
                "VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED",
            ),
            (
                {"terminal_reason": "POSTPONED"},
                "VOID_AUTHORITY_REASON_NOT_SUPPORTED_FAIL_CLOSED",
            ),
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(RuntimeError, code):
                    parse_normalized_void_authority_payload(
                        _void_authority_payload(**overrides)
                    )
        payload = _void_authority_payload()
        del payload["will_not_be_played_or_completed"]
        with self.assertRaisesRegex(ValueError, "missing keys"):
            parse_normalized_void_authority_payload(payload)

    def test_void_authority_rejects_scores_and_wrong_schema(self) -> None:
        with self.assertRaisesRegex(ValueError, "VOID_AUTHORITY_SCORE_FIELDS_REJECTED"):
            parse_normalized_void_authority_payload(
                _void_authority_payload(home_score=0, away_score=0)
            )
        with self.assertRaisesRegex(ValueError, "void authority schema"):
            parse_normalized_void_authority_payload(
                _void_authority_payload(schema_version=None)
            )

    def test_void_authority_does_not_enable_result_or_settlement_path(self) -> None:
        # Even valid authority evidence cannot enter the FINAL result
        # contract, so no VOID settlement can be produced from it yet.
        with self.assertRaises((RuntimeError, ValueError)):
            parse_normalized_result_payload(_void_authority_payload())

    def test_void_grading_economics_contract_pins_step3_economics(self) -> None:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload()
        )
        contract = build_void_grading_economics_contract(
            authority, stake_units="1"
        )
        self.assertEqual(contract.stake_units, Decimal("1"))
        self.assertEqual(contract.returned_stake_units, Decimal("1"))
        self.assertEqual(contract.net_paper_units, Decimal("0"))
        self.assertEqual(contract.paper_cost_units, Decimal("0"))
        self.assertTrue(contract.counts_toward_void_metric)
        self.assertFalse(contract.included_in_settled_non_void_denominator)
        self.assertFalse(contract.included_in_roi_denominator)
        # Bound to the authority identity; no settlement projection.
        self.assertEqual(contract.prediction_row_id, "a" * 64)
        self.assertEqual(contract.provider_game_id, "fixture-game-1")
        self.assertFalse(hasattr(contract, "to_p40_outcome"))
        self.assertEqual(
            contract.to_payload(),
            {
                "schema_version": P44A_VOID_GRADING_ECONOMICS_SCHEMA,
                "prediction_row_id": "a" * 64,
                "provider_namespace": "MLB_STATS_API",
                "provider_game_id": "fixture-game-1",
                "game_number": 1,
                "stake_units": "1",
                "returned_stake_units": "1",
                "net_paper_units": "0",
                "paper_cost_units": "0",
                "counts_toward_void_metric": True,
                "included_in_settled_non_void_denominator": False,
                "included_in_roi_denominator": False,
            },
        )

    def test_void_grading_economics_rejects_invalid_stake(self) -> None:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload()
        )
        for stake in ("0", "-1", "NaN", "Infinity", "not-a-decimal", True):
            with self.subTest(stake=stake):
                with self.assertRaises(ValueError):
                    build_void_grading_economics_contract(
                        authority, stake_units=stake  # type: ignore[arg-type]
                    )

    def test_void_grading_economics_revalidates_authority(self) -> None:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload()
        )
        # Directly constructed/tampered records cannot bypass parsing.
        for tampered, code in (
            (
                replace(authority, status="Cancelled"),
                "VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED",
            ),
            (
                replace(authority, will_not_be_played_or_completed=False),
                "VOID_AUTHORITY_ATTESTATION_REQUIRED_FAIL_CLOSED",
            ),
            (
                replace(authority, terminal_reason="POSTPONED"),
                "VOID_AUTHORITY_REASON_NOT_SUPPORTED_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code):
                with self.assertRaisesRegex(RuntimeError, code):
                    build_void_grading_economics_contract(
                        tampered, stake_units="1"
                    )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED"
        ):
            build_void_grading_economics_contract(
                _void_authority_payload(),  # type: ignore[arg-type]
                stake_units="1",
            )

    def test_void_grading_economics_rejects_inconsistent_contract(self) -> None:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload()
        )
        contract = build_void_grading_economics_contract(
            authority, stake_units="1"
        )
        for overrides, code in (
            (
                {"returned_stake_units": Decimal("0")},
                "VOID_ECONOMICS_STAKE_NOT_RETURNED_FAIL_CLOSED",
            ),
            (
                {"net_paper_units": Decimal("-1")},
                "VOID_ECONOMICS_NONZERO_NET_OR_COST_FAIL_CLOSED",
            ),
            (
                {"paper_cost_units": Decimal("0.01")},
                "VOID_ECONOMICS_NONZERO_NET_OR_COST_FAIL_CLOSED",
            ),
            (
                {"included_in_roi_denominator": True},
                "VOID_ECONOMICS_DENOMINATOR_FAIL_CLOSED",
            ),
            (
                {"included_in_settled_non_void_denominator": True},
                "VOID_ECONOMICS_DENOMINATOR_FAIL_CLOSED",
            ),
            (
                {"counts_toward_void_metric": False},
                "VOID_ECONOMICS_DENOMINATOR_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code):
                with self.assertRaisesRegex(ValueError, code):
                    replace(contract, **overrides)
        self.assertIsInstance(contract, VoidGradingEconomicsContract)

    def _identity_contract(
        self, **overrides: object
    ) -> VoidIdentityIdempotencyContract:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload(**overrides)
        )
        economics = build_void_grading_economics_contract(
            authority, stake_units="1"
        )
        return build_void_identity_idempotency_contract(authority, economics)

    def test_void_identity_contract_pins_step4_identity(self) -> None:
        contract = self._identity_contract()
        self.assertEqual(contract.settlement_status, "VOID")
        self.assertEqual(contract.authority_status, TERMINAL_NON_PLAYED_STATUS)
        self.assertEqual(contract.replay_policy, VOID_REPLAY_POLICY)
        self.assertEqual(contract.conflict_policy, VOID_CONFLICT_POLICY)
        self.assertFalse(contract.overwrites_frozen_record)
        self.assertEqual(len(contract.void_identity_id), 64)
        # No settlement projection; building identity settles nothing.
        self.assertFalse(hasattr(contract, "to_p40_outcome"))
        payload = contract.to_payload()
        self.assertEqual(
            payload["schema_version"], P44A_VOID_IDENTITY_IDEMPOTENCY_SCHEMA
        )
        self.assertEqual(payload["prediction_row_id"], "a" * 64)
        self.assertEqual(payload["provider_game_id"], "fixture-game-1")

    def test_void_identity_replay_is_idempotent(self) -> None:
        first = self._identity_contract()
        # Same terminal fact re-observed later/from another source is
        # the same identity, not a new one.
        replay = self._identity_contract(
            authority_observed_at_utc="2026-08-03T00:30:00Z",
            source_identity="FIXTURE_OFFICIAL_RESULT_REPLAY",
        )
        self.assertEqual(first.void_identity_id, replay.void_identity_id)
        self.assertEqual(
            classify_void_identity_replay(first, replay), "IDEMPOTENT_REPLAY"
        )
        distinct = self._identity_contract(
            prediction_row_id="b" * 64, provider_game_id="fixture-game-2"
        )
        self.assertNotEqual(first.void_identity_id, distinct.void_identity_id)
        self.assertEqual(
            classify_void_identity_replay(first, distinct), "DISTINCT_IDENTITY"
        )

    def test_void_identity_conflicting_final_rejected_both_ways(self) -> None:
        contract = self._identity_contract()
        final = NormalizedResultRecord(
            prediction_row_id="a" * 64,
            provider_namespace="MLB_STATS_API",
            provider_game_id="fixture-game-1",
            game_number=1,
            status="FINAL",
            home_score=3,
            away_score=2,
            result_observed_at_utc="2026-08-02T00:30:00Z",
            source_identity="FIXTURE_OFFICIAL_RESULT",
            game_type="R",
        )
        # Later FINAL after VOID, and VOID after FINAL, both fail closed
        # instead of overwriting the frozen record.
        for existing, incoming in ((contract, final), (final, contract)):
            with self.assertRaisesRegex(
                RuntimeError, "VOID_IDENTITY_CONFLICTING_FINAL_FAIL_CLOSED"
            ):
                classify_void_identity_replay(existing, incoming)
        unrelated_final = replace(
            final, prediction_row_id="c" * 64, provider_game_id="other-game"
        )
        self.assertEqual(
            classify_void_identity_replay(contract, unrelated_final),
            "DISTINCT_IDENTITY",
        )

    def test_void_identity_different_identity_same_position_rejected(
        self,
    ) -> None:
        first = self._identity_contract()
        # Same position but a different provider game is a conflict,
        # not a replay and not a silent overwrite.
        conflicting = self._identity_contract(provider_game_id="fixture-game-9")
        with self.assertRaisesRegex(
            RuntimeError, "VOID_IDENTITY_CONFLICT_FAIL_CLOSED"
        ):
            classify_void_identity_replay(first, conflicting)
        with self.assertRaisesRegex(
            RuntimeError, "VOID_IDENTITY_RECORD_TYPE_FAIL_CLOSED"
        ):
            classify_void_identity_replay(first, _void_authority_payload())  # type: ignore[arg-type]

    def test_void_identity_revalidates_authority_and_economics(self) -> None:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload()
        )
        economics = build_void_grading_economics_contract(
            authority, stake_units="1"
        )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED"
        ):
            build_void_identity_idempotency_contract(
                replace(authority, status="Cancelled"), economics
            )
        # Economics pinned for another position cannot mint this identity.
        other_authority = parse_normalized_void_authority_payload(
            _void_authority_payload(prediction_row_id="b" * 64)
        )
        other_economics = build_void_grading_economics_contract(
            other_authority, stake_units="1"
        )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_IDENTITY_ECONOMICS_MISMATCH_FAIL_CLOSED"
        ):
            build_void_identity_idempotency_contract(authority, other_economics)

    def test_void_identity_rejects_tampered_contract(self) -> None:
        contract = self._identity_contract()
        for overrides, code in (
            (
                {"void_identity_id": "0" * 64},
                "VOID_IDENTITY_MISMATCH_FAIL_CLOSED",
            ),
            (
                {"provider_game_id": "fixture-game-9"},
                "VOID_IDENTITY_MISMATCH_FAIL_CLOSED",
            ),
            ({"settlement_status": "WIN"}, "VOID_IDENTITY_STATUS_FAIL_CLOSED"),
            (
                {"authority_status": "FINAL"},
                "VOID_IDENTITY_NOT_TERMINAL_FAIL_CLOSED",
            ),
            (
                {"replay_policy": "RESETTLE"},
                "VOID_IDENTITY_POLICY_FAIL_CLOSED",
            ),
            (
                {"overwrites_frozen_record": True},
                "VOID_IDENTITY_POLICY_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code):
                with self.assertRaisesRegex(ValueError, code):
                    replace(contract, **overrides)

    def test_void_disclosure_contract_pins_step5_disclosure(self) -> None:
        contract = build_void_disclosure_contract()
        self.assertIsInstance(contract, VoidDisclosureContract)
        self.assertEqual(contract.void_support, VOID_SUPPORT_NOT_SUPPORTED)
        self.assertEqual(
            contract.void_support,
            "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT",
        )
        self.assertFalse(contract.void_grading_enabled)
        self.assertEqual(
            contract.disclosure_change_policy, VOID_DISCLOSURE_CHANGE_POLICY
        )
        self.assertTrue(
            contract.characterization_tests_must_change_with_disclosure
        )
        # No settlement projection; disclosing settles nothing.
        self.assertFalse(hasattr(contract, "to_p40_outcome"))
        self.assertEqual(
            contract.to_payload(),
            {
                "schema_version": P44A_VOID_DISCLOSURE_SCHEMA,
                "void_support": "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT",
                "void_grading_enabled": False,
                "disclosure_change_policy": VOID_DISCLOSURE_CHANGE_POLICY,
                "characterization_tests_must_change_with_disclosure": True,
            },
        )

    def test_void_disclosure_rejects_silent_or_premature_change(self) -> None:
        contract = build_void_disclosure_contract()
        for overrides, code in (
            (
                {"void_support": "SUPPORTED"},
                "VOID_DISCLOSURE_SUPPORT_FAIL_CLOSED",
            ),
            (
                {"void_support": ""},
                "VOID_DISCLOSURE_SUPPORT_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_DISCLOSURE_GRADING_ENABLED_FAIL_CLOSED",
            ),
            (
                {"disclosure_change_policy": "CHANGE_SILENTLY"},
                "VOID_DISCLOSURE_POLICY_FAIL_CLOSED",
            ),
            (
                {"characterization_tests_must_change_with_disclosure": False},
                "VOID_DISCLOSURE_POLICY_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    replace(contract, **overrides)

    def test_void_support_disclosure_text_in_sync_everywhere(self) -> None:
        # Design step 5: every disclosure surface states the same
        # not-supported marker as the contract; changing one without
        # the others (or ahead of VOID grading) fails here.
        root = Path(__file__).resolve().parents[2]
        marker = build_void_disclosure_contract().void_support
        for relative in (
            "docs/void-settlement-design.md",
            "docs/settlement-contract.md",
            "docs/settlement-evaluation-disclosure-template.md",
        ):
            with self.subTest(relative=relative):
                text = (root / relative).read_text(encoding="utf-8")
                self.assertIn(f"void_support: {marker}", text)
        # Metrics disclose the contract constant itself, not a copy
        # that could drift from the disclosure contract.
        metrics_source = (
            root
            / "src/match_analysis/application/use_cases"
            / "moneyline_paper_decision.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"void_support": VOID_SUPPORT_NOT_SUPPORTED', metrics_source)
        # Prose surfaces without the marker still say not supported.
        for relative in ("docs/README.md", "README.md"):
            with self.subTest(relative=relative):
                text = (root / relative).read_text(encoding="utf-8")
                self.assertIn("not support VOID grading", text)

    def test_void_activation_decision_record_deferred(
        self,
    ) -> None:
        # The owner decided the refund rule and deferred activation; the
        # record must not claim approval or enabled grading.
        root = Path(__file__).resolve().parents[2]
        text = (root / "docs/void-activation-decision-record.md").read_text(
            encoding="utf-8"
        )
        for required in (
            "Status: DECIDED_DEFERRED",
            "void_support: "
            "NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT",
            "void_grading_enabled: false",
            "p44a.void_grading_economics_contract.v1",
        ):
            with self.subTest(required=required):
                self.assertIn(required, text)
        self.assertNotIn("Status: Approved", text)
        self.assertNotIn("void_grading_enabled: true", text)
        self.assertFalse(build_void_disclosure_contract().void_grading_enabled)

    def _prospective_contract(
        self,
        *,
        prediction_row_id: str = "a" * 64,
        provider_game_id: str = "fixture-game-1",
        stake_units: str = "1",
    ) -> VoidProspectiveEvaluationContract:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload(
                prediction_row_id=prediction_row_id,
                provider_game_id=provider_game_id,
            )
        )
        economics = build_void_grading_economics_contract(
            authority, stake_units=stake_units
        )
        identity = build_void_identity_idempotency_contract(
            authority, economics
        )
        return build_void_prospective_evaluation_contract(
            authority, economics, identity
        )

    def test_void_prospective_evaluation_is_shadow_only(self) -> None:
        contract = self._prospective_contract()
        self.assertIsInstance(contract, VoidProspectiveEvaluationContract)
        self.assertEqual(
            contract.evaluation_mode, VOID_PROSPECTIVE_EVALUATION_MODE
        )
        self.assertEqual(
            contract.prospective_outcome, VOID_PROSPECTIVE_OUTCOME
        )
        # Shadow evidence only: nothing settled, position pending,
        # grading disabled, owner approval still required.
        self.assertFalse(contract.settlement_applied)
        self.assertTrue(contract.position_remains_pending)
        self.assertTrue(contract.requires_owner_approval)
        self.assertFalse(contract.void_grading_enabled)
        self.assertEqual(contract.void_support, VOID_SUPPORT_NOT_SUPPORTED)
        self.assertEqual(contract.returned_stake_units, Decimal("1"))
        self.assertEqual(contract.net_paper_units, Decimal("0"))
        self.assertEqual(contract.paper_cost_units, Decimal("0"))
        self.assertFalse(hasattr(contract, "to_p40_outcome"))
        payload = contract.to_payload()
        self.assertEqual(
            payload["schema_version"],
            P44A_VOID_PROSPECTIVE_EVALUATION_SCHEMA,
        )
        self.assertEqual(payload["settlement_applied"], False)
        self.assertEqual(payload["position_remains_pending"], True)
        self.assertEqual(len(str(payload["void_identity_id"])), 64)

    def test_void_prospective_evaluation_rejects_settled_claims(
        self,
    ) -> None:
        contract = self._prospective_contract()
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"position_remains_pending": False},
                "VOID_PROSPECTIVE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"requires_owner_approval": False},
                "VOID_PROSPECTIVE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"prospective_outcome": "VOID"},
                "VOID_PROSPECTIVE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"void_support": "SUPPORTED"},
                "VOID_PROSPECTIVE_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"net_paper_units": Decimal("-1")},
                "VOID_PROSPECTIVE_ECONOMICS_FAIL_CLOSED",
            ),
            (
                {"included_in_roi_denominator": True},
                "VOID_PROSPECTIVE_DENOMINATOR_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    replace(contract, **overrides)

    def test_void_prospective_evaluation_binds_all_contracts(self) -> None:
        authority = parse_normalized_void_authority_payload(
            _void_authority_payload()
        )
        economics = build_void_grading_economics_contract(
            authority, stake_units="1"
        )
        identity = build_void_identity_idempotency_contract(
            authority, economics
        )
        other_authority = parse_normalized_void_authority_payload(
            _void_authority_payload(
                prediction_row_id="b" * 64, provider_game_id="fixture-game-2"
            )
        )
        other_economics = build_void_grading_economics_contract(
            other_authority, stake_units="1"
        )
        other_identity = build_void_identity_idempotency_contract(
            other_authority, other_economics
        )
        # Evidence from another position/game cannot be mixed in.
        with self.assertRaisesRegex(
            RuntimeError, "VOID_PROSPECTIVE_ECONOMICS_MISMATCH_FAIL_CLOSED"
        ):
            build_void_prospective_evaluation_contract(
                authority, other_economics, identity
            )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_PROSPECTIVE_IDENTITY_MISMATCH_FAIL_CLOSED"
        ):
            build_void_prospective_evaluation_contract(
                authority, economics, other_identity
            )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_AUTHORITY_NOT_TERMINAL_FAIL_CLOSED"
        ):
            build_void_prospective_evaluation_contract(
                replace(authority, status="Cancelled"), economics, identity
            )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_PROSPECTIVE_DISCLOSURE_FAIL_CLOSED"
        ):
            build_void_prospective_evaluation_contract(
                authority,
                economics,
                identity,
                disclosure=_void_authority_payload(),  # type: ignore[arg-type]
            )


    def test_void_prospective_summary_aggregates_shadow_scope(
        self,
    ) -> None:
        first = self._prospective_contract()
        second = self._prospective_contract(
            prediction_row_id="b" * 64,
            provider_game_id="fixture-game-2",
            stake_units="2.5",
        )
        # Exact replay of the first identity counts once (step 4).
        summary = build_void_prospective_evaluation_summary_contract(
            [second, first, first]
        )
        self.assertIsInstance(
            summary, VoidProspectiveEvaluationSummaryContract
        )
        self.assertEqual(summary.would_be_void_count, 2)
        self.assertEqual(summary.replayed_duplicate_count, 1)
        self.assertEqual(
            summary.prediction_row_ids, ("a" * 64, "b" * 64)
        )
        self.assertEqual(
            summary.void_identity_ids,
            tuple(
                sorted(
                    (first.void_identity_id, second.void_identity_id)
                )
            ),
        )
        self.assertEqual(summary.total_stake_units, Decimal("3.5"))
        self.assertEqual(
            summary.total_returned_stake_units, Decimal("3.5")
        )
        self.assertEqual(summary.total_net_paper_units, Decimal("0"))
        self.assertEqual(summary.total_paper_cost_units, Decimal("0"))
        # Shadow evidence only: nothing settled, positions pending,
        # grading disabled, owner approval still required.
        self.assertFalse(summary.settlement_applied)
        self.assertTrue(summary.positions_remain_pending)
        self.assertTrue(summary.requires_owner_approval)
        self.assertFalse(summary.void_grading_enabled)
        self.assertEqual(
            summary.void_support, VOID_SUPPORT_NOT_SUPPORTED
        )
        self.assertFalse(hasattr(summary, "to_p40_outcome"))
        payload = summary.to_payload()
        self.assertEqual(
            payload["schema_version"],
            P44A_VOID_PROSPECTIVE_EVALUATION_SUMMARY_SCHEMA,
        )
        self.assertEqual(payload["settlement_applied"], False)
        self.assertEqual(payload["positions_remain_pending"], True)
        self.assertEqual(payload["total_stake_units"], "3.5")

    def test_void_prospective_summary_rejects_bad_scope(self) -> None:
        first = self._prospective_contract()
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_SUMMARY_EMPTY_SCOPE_FAIL_CLOSED",
        ):
            build_void_prospective_evaluation_summary_contract([])
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_SUMMARY_INVALID_EVALUATION_FAIL_CLOSED",
        ):
            build_void_prospective_evaluation_summary_contract(
                [_void_authority_payload()]  # type: ignore[list-item]
            )
        # Same position under a second identity is a conflict, not
        # a second void.
        conflicting = self._prospective_contract(
            provider_game_id="fixture-game-2"
        )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_PROSPECTIVE_SUMMARY_CONFLICT_FAIL_CLOSED"
        ):
            build_void_prospective_evaluation_summary_contract(
                [first, conflicting]
            )
        # Same identity carrying different economics is a conflict,
        # not an idempotent replay.
        tampered = replace(
            first,
            stake_units=Decimal("2"),
            returned_stake_units=Decimal("2"),
        )
        with self.assertRaisesRegex(
            RuntimeError, "VOID_PROSPECTIVE_SUMMARY_CONFLICT_FAIL_CLOSED"
        ):
            build_void_prospective_evaluation_summary_contract(
                [first, tampered]
            )

    def test_void_prospective_summary_rejects_settled_claims(
        self,
    ) -> None:
        summary = build_void_prospective_evaluation_summary_contract(
            [self._prospective_contract()]
        )
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_SUMMARY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"positions_remain_pending": False},
                "VOID_PROSPECTIVE_SUMMARY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"requires_owner_approval": False},
                "VOID_PROSPECTIVE_SUMMARY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_SUMMARY_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"void_support": "SUPPORTED"},
                "VOID_PROSPECTIVE_SUMMARY_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"total_net_paper_units": Decimal("-1")},
                "VOID_PROSPECTIVE_SUMMARY_ECONOMICS_FAIL_CLOSED",
            ),
            (
                {"would_be_void_count": 2},
                "VOID_PROSPECTIVE_SUMMARY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"void_identity_ids": ()},
                "VOID_PROSPECTIVE_SUMMARY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"replayed_duplicate_count": -1},
                "VOID_PROSPECTIVE_SUMMARY_SCOPE_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    replace(summary, **overrides)

    def _summary_contract(
        self,
    ) -> VoidProspectiveEvaluationSummaryContract:
        return build_void_prospective_evaluation_summary_contract(
            [
                self._prospective_contract(),
                self._prospective_contract(
                    prediction_row_id="b" * 64,
                    provider_game_id="fixture-game-2",
                    stake_units="2.5",
                ),
            ]
        )

    def test_void_prospective_coverage_proves_exact_scope(self) -> None:
        summary = self._summary_contract()
        # Declared scope order does not matter; coverage is exact.
        coverage = build_void_prospective_scope_coverage_contract(
            summary, ["b" * 64, "a" * 64]
        )
        self.assertIsInstance(
            coverage, VoidProspectiveScopeCoverageContract
        )
        self.assertTrue(coverage.scope_complete)
        self.assertEqual(coverage.missing_prediction_row_ids, ())
        self.assertEqual(coverage.unexpected_prediction_row_ids, ())
        self.assertEqual(
            coverage.prediction_row_ids, summary.prediction_row_ids
        )
        self.assertEqual(
            coverage.void_identity_ids, summary.void_identity_ids
        )
        self.assertEqual(coverage.would_be_void_count, 2)
        # Shadow evidence only: nothing settled, positions pending,
        # grading disabled, owner approval still required.
        self.assertFalse(coverage.settlement_applied)
        self.assertTrue(coverage.positions_remain_pending)
        self.assertTrue(coverage.requires_owner_approval)
        self.assertFalse(coverage.void_grading_enabled)
        self.assertEqual(
            coverage.void_support, VOID_SUPPORT_NOT_SUPPORTED
        )
        self.assertFalse(hasattr(coverage, "to_p40_outcome"))
        payload = coverage.to_payload()
        self.assertEqual(
            payload["schema_version"],
            P44A_VOID_PROSPECTIVE_SCOPE_COVERAGE_SCHEMA,
        )
        self.assertEqual(payload["scope_complete"], True)
        self.assertEqual(payload["settlement_applied"], False)

    def test_void_prospective_coverage_rejects_inexact_scope(self) -> None:
        summary = self._summary_contract()
        # A pending position omitted from shadow evidence, or one
        # included outside the declared scope, fails closed instead
        # of passing as partial coverage.
        for expected in (
            ["a" * 64],
            ["a" * 64, "b" * 64, "c" * 64],
            ["c" * 64, "d" * 64],
        ):
            with self.subTest(expected=expected):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_COVERAGE_INCOMPLETE_FAIL_CLOSED",
                ):
                    build_void_prospective_scope_coverage_contract(
                        summary, expected
                    )
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_COVERAGE_EMPTY_SCOPE_FAIL_CLOSED",
        ):
            build_void_prospective_scope_coverage_contract(summary, [])
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_COVERAGE_DUPLICATE_SCOPE_FAIL_CLOSED",
        ):
            build_void_prospective_scope_coverage_contract(
                summary, ["a" * 64, "a" * 64, "b" * 64]
            )
        with self.assertRaises(ValueError):
            build_void_prospective_scope_coverage_contract(
                summary, ["not-a-sha", "b" * 64]
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_COVERAGE_INVALID_SUMMARY_FAIL_CLOSED",
        ):
            build_void_prospective_scope_coverage_contract(
                _void_authority_payload(),  # type: ignore[arg-type]
                ["a" * 64, "b" * 64],
            )

    def test_void_prospective_coverage_rejects_settled_claims(
        self,
    ) -> None:
        coverage = build_void_prospective_scope_coverage_contract(
            self._summary_contract(), ["a" * 64, "b" * 64]
        )
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_COVERAGE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"positions_remain_pending": False},
                "VOID_PROSPECTIVE_COVERAGE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"requires_owner_approval": False},
                "VOID_PROSPECTIVE_COVERAGE_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_COVERAGE_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"void_support": "SUPPORTED"},
                "VOID_PROSPECTIVE_COVERAGE_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"scope_complete": False},
                "VOID_PROSPECTIVE_COVERAGE_INCOMPLETE_FAIL_CLOSED",
            ),
            (
                {"missing_prediction_row_ids": ("c" * 64,)},
                "VOID_PROSPECTIVE_COVERAGE_INCOMPLETE_FAIL_CLOSED",
            ),
            (
                {"would_be_void_count": 1},
                "VOID_PROSPECTIVE_COVERAGE_INCOMPLETE_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    replace(coverage, **overrides)

    def _manifest_contract(
        self,
    ) -> VoidProspectiveEvidenceManifestContract:
        summary = self._summary_contract()
        coverage = build_void_prospective_scope_coverage_contract(
            summary, ["a" * 64, "b" * 64]
        )
        return build_void_prospective_evidence_manifest_contract(
            summary, coverage
        )

    def _manifest_for(
        self, evaluations: list[VoidProspectiveEvaluationContract]
    ) -> VoidProspectiveEvidenceManifestContract:
        summary = build_void_prospective_evaluation_summary_contract(
            evaluations
        )
        coverage = build_void_prospective_scope_coverage_contract(
            summary, list(summary.prediction_row_ids)
        )
        return build_void_prospective_evidence_manifest_contract(
            summary, coverage
        )

    def test_void_prospective_manifest_binds_summary_and_coverage(
        self,
    ) -> None:
        summary = self._summary_contract()
        coverage = build_void_prospective_scope_coverage_contract(
            summary, ["b" * 64, "a" * 64]
        )
        manifest = build_void_prospective_evidence_manifest_contract(
            summary, coverage
        )
        self.assertIsInstance(
            manifest, VoidProspectiveEvidenceManifestContract
        )
        self.assertEqual(
            manifest.prediction_row_ids, summary.prediction_row_ids
        )
        self.assertEqual(
            manifest.void_identity_ids, summary.void_identity_ids
        )
        self.assertEqual(manifest.would_be_void_count, 2)
        self.assertEqual(manifest.total_stake_units, Decimal("3.5"))
        self.assertEqual(
            manifest.total_returned_stake_units, Decimal("3.5")
        )
        self.assertTrue(manifest.scope_complete)
        self.assertEqual(len(manifest.evidence_digest), 64)
        # Deterministic: rebuilding from the same evidence pins
        # the same digest for owner review.
        self.assertEqual(
            manifest.evidence_digest,
            self._manifest_contract().evidence_digest,
        )
        # Shadow evidence only: nothing settled, positions pending,
        # grading disabled, owner approval still required.
        self.assertFalse(manifest.settlement_applied)
        self.assertTrue(manifest.positions_remain_pending)
        self.assertTrue(manifest.requires_owner_approval)
        self.assertFalse(manifest.void_grading_enabled)
        self.assertEqual(
            manifest.void_support, VOID_SUPPORT_NOT_SUPPORTED
        )
        self.assertFalse(hasattr(manifest, "to_p40_outcome"))
        payload = manifest.to_payload()
        self.assertEqual(
            payload["schema_version"],
            P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA,
        )
        self.assertEqual(
            payload["evidence_digest"], manifest.evidence_digest
        )
        self.assertEqual(payload["settlement_applied"], False)

    def test_void_prospective_manifest_rejects_mismatched_evidence(
        self,
    ) -> None:
        summary = self._summary_contract()
        # Coverage proven for a different scope cannot be paired
        # with this summary's totals.
        other_summary = build_void_prospective_evaluation_summary_contract(
            [self._prospective_contract()]
        )
        other_coverage = build_void_prospective_scope_coverage_contract(
            other_summary, ["a" * 64]
        )
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_SCOPE_MISMATCH_FAIL_CLOSED",
        ):
            build_void_prospective_evidence_manifest_contract(
                summary, other_coverage
            )
        coverage = build_void_prospective_scope_coverage_contract(
            summary, ["a" * 64, "b" * 64]
        )
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_INVALID_SUMMARY_FAIL_CLOSED",
        ):
            build_void_prospective_evidence_manifest_contract(
                _void_authority_payload(),  # type: ignore[arg-type]
                coverage,
            )
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_INVALID_COVERAGE_FAIL_CLOSED",
        ):
            build_void_prospective_evidence_manifest_contract(
                summary,
                _void_authority_payload(),  # type: ignore[arg-type]
            )

    def test_void_prospective_manifest_rejects_tampered_or_settled(
        self,
    ) -> None:
        manifest = self._manifest_contract()
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"positions_remain_pending": False},
                "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"requires_owner_approval": False},
                "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_MANIFEST_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"void_support": "SUPPORTED"},
                "VOID_PROSPECTIVE_MANIFEST_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"scope_complete": False},
                "VOID_PROSPECTIVE_MANIFEST_SCOPE_FAIL_CLOSED",
            ),
            (
                {"total_net_paper_units": Decimal("-1")},
                "VOID_PROSPECTIVE_MANIFEST_ECONOMICS_FAIL_CLOSED",
            ),
            # Swapping totals or the digest after the fact breaks
            # the pinned evidence digest.
            (
                {
                    "total_stake_units": Decimal("9"),
                    "total_returned_stake_units": Decimal("9"),
                },
                "VOID_PROSPECTIVE_MANIFEST_DIGEST_FAIL_CLOSED",
            ),
            (
                {"evidence_digest": "0" * 64},
                "VOID_PROSPECTIVE_MANIFEST_DIGEST_FAIL_CLOSED",
            ),
            (
                {"summary_schema_version": "p44a.other.v1"},
                "VOID_PROSPECTIVE_MANIFEST_SCHEMA_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    replace(manifest, **overrides)


    def test_void_prospective_manifest_payload_round_trips(self) -> None:
        manifest = self._manifest_contract()
        parsed = parse_void_prospective_evidence_manifest_payload(
            manifest.to_payload()
        )
        self.assertEqual(parsed, manifest)
        self.assertFalse(parsed.settlement_applied)
        self.assertTrue(parsed.positions_remain_pending)
        self.assertTrue(parsed.requires_owner_approval)
        self.assertFalse(parsed.void_grading_enabled)
        self.assertFalse(hasattr(parsed, "to_p40_outcome"))

    def test_void_prospective_manifest_payload_rejects_bad_shape(
        self,
    ) -> None:
        payload = self._manifest_contract().to_payload()
        cases = []
        extra = dict(payload, settlement_status="VOID")
        cases.append(
            (extra, "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_KEYS_FAIL_CLOSED")
        )
        missing = dict(payload)
        del missing["evidence_digest"]
        cases.append(
            (missing, "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_KEYS_FAIL_CLOSED")
        )
        cases.append(
            (
                dict(payload, schema_version="p44a.other.v1"),
                "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_SCHEMA_FAIL_CLOSED",
            )
        )
        # JSON numbers must not coerce into decimal totals, and
        # non-canonical decimal text is not the pinned payload form.
        cases.append(
            (
                dict(payload, total_stake_units=3.5),
                "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_TYPE_FAIL_CLOSED",
            )
        )
        cases.append(
            (
                dict(payload, total_stake_units="3.50"),
                "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_NONCANONICAL_FAIL_CLOSED",
            )
        )
        cases.append(
            (
                dict(
                    payload,
                    prediction_row_ids=tuple(
                        payload["prediction_row_ids"]
                    ),
                ),
                "VOID_PROSPECTIVE_MANIFEST_PAYLOAD_TYPE_FAIL_CLOSED",
            )
        )
        for bad, code in cases:
            with self.subTest(code=code):
                with self.assertRaisesRegex(RuntimeError, code):
                    parse_void_prospective_evidence_manifest_payload(bad)

    def test_void_prospective_manifest_payload_rejects_tampered(
        self,
    ) -> None:
        payload = self._manifest_contract().to_payload()
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_MANIFEST_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {
                    "total_stake_units": "9",
                    "total_returned_stake_units": "9",
                },
                "VOID_PROSPECTIVE_MANIFEST_DIGEST_FAIL_CLOSED",
            ),
            (
                {"evidence_digest": "0" * 64},
                "VOID_PROSPECTIVE_MANIFEST_DIGEST_FAIL_CLOSED",
            ),
            (
                {"scope_complete": False},
                "VOID_PROSPECTIVE_MANIFEST_SCOPE_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code):
                with self.assertRaisesRegex(ValueError, code):
                    parse_void_prospective_evidence_manifest_payload(
                        dict(payload, **overrides)
                    )


    def test_void_prospective_manifest_replay_is_idempotent(self) -> None:
        manifest = self._manifest_contract()
        # Rebuilt or re-read identical evidence replays as a no-op.
        self.assertEqual(
            classify_void_prospective_evidence_manifest_replay(
                manifest, self._manifest_contract()
            ),
            "IDEMPOTENT_REPLAY",
        )
        parsed = parse_void_prospective_evidence_manifest_payload(
            manifest.to_payload()
        )
        self.assertEqual(
            classify_void_prospective_evidence_manifest_replay(
                manifest, parsed
            ),
            "IDEMPOTENT_REPLAY",
        )
        # A disjoint scope is distinct evidence, not a conflict.
        disjoint = self._manifest_for(
            [
                self._prospective_contract(
                    prediction_row_id="c" * 64,
                    provider_game_id="fixture-game-3",
                )
            ]
        )
        self.assertEqual(
            classify_void_prospective_evidence_manifest_replay(
                manifest, disjoint
            ),
            "DISTINCT_EVIDENCE",
        )
        # Classification settles nothing.
        self.assertFalse(manifest.settlement_applied)
        self.assertTrue(manifest.positions_remain_pending)
        self.assertFalse(manifest.void_grading_enabled)

    def test_void_prospective_manifest_conflicting_replay_rejected(
        self,
    ) -> None:
        manifest = self._manifest_contract()
        # Same scope, different stake totals: different evidence for
        # positions an owner already reviewed, never a replacement.
        restated = self._manifest_for(
            [
                self._prospective_contract(stake_units="2"),
                self._prospective_contract(
                    prediction_row_id="b" * 64,
                    provider_game_id="fixture-game-2",
                    stake_units="2.5",
                ),
            ]
        )
        # Partial overlap is also a conflict, in both directions.
        partial = self._manifest_for([self._prospective_contract()])
        for existing, incoming in (
            (manifest, restated),
            (restated, manifest),
            (manifest, partial),
            (partial, manifest),
        ):
            with self.subTest(
                existing=existing.evidence_digest[:8],
                incoming=incoming.evidence_digest[:8],
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_CONFLICT_FAIL_CLOSED",
                ):
                    classify_void_prospective_evidence_manifest_replay(
                        existing, incoming
                    )

    def test_void_prospective_manifest_replay_revalidates(self) -> None:
        manifest = self._manifest_contract()
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_REPLAY_INVALID_FAIL_CLOSED",
        ):
            classify_void_prospective_evidence_manifest_replay(
                manifest, manifest.to_payload()  # type: ignore[arg-type]
            )
        # A tampered settled claim never classifies as a replay,
        # even against itself.
        object.__setattr__(manifest, "settlement_applied", True)
        with self.assertRaisesRegex(
            ValueError,
            "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED",
        ):
            classify_void_prospective_evidence_manifest_replay(
                manifest, manifest
            )

    def _disjoint_manifest(
        self,
    ) -> VoidProspectiveEvidenceManifestContract:
        return self._manifest_for(
            [
                self._prospective_contract(
                    prediction_row_id="c" * 64,
                    provider_game_id="fixture-game-3",
                    stake_units="2",
                )
            ]
        )

    def test_void_manifest_registry_pins_disjoint_manifests(
        self,
    ) -> None:
        manifest = self._manifest_contract()
        disjoint = self._disjoint_manifest()
        registry = (
            build_void_prospective_evidence_manifest_registry_contract(
                [disjoint, manifest, self._manifest_contract()]
            )
        )
        self.assertIsInstance(
            registry, VoidProspectiveEvidenceManifestRegistryContract
        )
        # Exact re-submission counts once, reported as a replay.
        self.assertEqual(registry.manifest_count, 2)
        self.assertEqual(registry.replayed_manifest_count, 1)
        self.assertEqual(
            registry.manifest_evidence_digests,
            tuple(
                sorted(
                    (manifest.evidence_digest, disjoint.evidence_digest)
                )
            ),
        )
        self.assertEqual(
            registry.prediction_row_ids,
            ("a" * 64, "b" * 64, "c" * 64),
        )
        self.assertEqual(registry.would_be_void_count, 3)
        self.assertEqual(registry.total_stake_units, Decimal("5.5"))
        self.assertEqual(
            registry.total_returned_stake_units, Decimal("5.5")
        )
        self.assertEqual(registry.total_net_paper_units, Decimal("0"))
        self.assertEqual(registry.total_paper_cost_units, Decimal("0"))
        self.assertEqual(len(registry.registry_digest), 64)
        # Input order does not matter: same set, same digest.
        reordered = (
            build_void_prospective_evidence_manifest_registry_contract(
                [manifest, disjoint]
            )
        )
        self.assertEqual(
            reordered.manifest_evidence_digests,
            registry.manifest_evidence_digests,
        )
        # Replay count is part of the pinned evidence, so a set
        # recorded without the replay digests differently.
        self.assertNotEqual(
            reordered.registry_digest, registry.registry_digest
        )
        # Shadow evidence only: nothing settled, grading disabled.
        self.assertFalse(registry.settlement_applied)
        self.assertTrue(registry.positions_remain_pending)
        self.assertTrue(registry.requires_owner_approval)
        self.assertFalse(registry.void_grading_enabled)
        self.assertEqual(
            registry.void_support, VOID_SUPPORT_NOT_SUPPORTED
        )
        self.assertFalse(hasattr(registry, "to_p40_outcome"))
        payload = registry.to_payload()
        self.assertEqual(
            payload["schema_version"],
            P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_REGISTRY_SCHEMA,
        )
        self.assertEqual(
            payload["manifest_schema_version"],
            P44A_VOID_PROSPECTIVE_EVIDENCE_MANIFEST_SCHEMA,
        )
        self.assertEqual(payload["registry_digest"], registry.registry_digest)
        self.assertEqual(payload["settlement_applied"], False)

    def test_void_manifest_registry_rejects_conflicting_manifests(
        self,
    ) -> None:
        manifest = self._manifest_contract()
        disjoint = self._disjoint_manifest()
        # Different evidence overlapping a frozen scope cannot join
        # the registry, even alongside a disjoint manifest.
        restated = self._manifest_for(
            [
                self._prospective_contract(stake_units="2"),
                self._prospective_contract(
                    prediction_row_id="b" * 64,
                    provider_game_id="fixture-game-2",
                    stake_units="2.5",
                ),
            ]
        )
        partial = self._manifest_for([self._prospective_contract()])
        for manifests in (
            [manifest, restated],
            [disjoint, manifest, partial],
            [partial, disjoint, manifest],
        ):
            with self.subTest(count=len(manifests)):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_CONFLICT_FAIL_CLOSED",
                ):
                    build_void_prospective_evidence_manifest_registry_contract(
                        manifests
                    )

    def test_void_manifest_registry_rejects_invalid_input(self) -> None:
        manifest = self._manifest_contract()
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_EMPTY_FAIL_CLOSED",
        ):
            build_void_prospective_evidence_manifest_registry_contract([])
        for bad in (
            manifest.to_payload(),
            [manifest.to_payload()],
            "manifest",
            None,
        ):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_REGISTRY_INVALID_FAIL_CLOSED",
                ):
                    build_void_prospective_evidence_manifest_registry_contract(
                        bad  # type: ignore[arg-type]
                    )
        # A tampered settled manifest never enters the registry.
        object.__setattr__(manifest, "settlement_applied", True)
        with self.assertRaisesRegex(
            ValueError,
            "VOID_PROSPECTIVE_MANIFEST_NOT_SETTLED_FAIL_CLOSED",
        ):
            build_void_prospective_evidence_manifest_registry_contract(
                [manifest]
            )

    def test_void_manifest_registry_rejects_tampered_or_settled(
        self,
    ) -> None:
        registry = (
            build_void_prospective_evidence_manifest_registry_contract(
                [self._manifest_contract(), self._disjoint_manifest()]
            )
        )
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"positions_remain_pending": False},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"requires_owner_approval": False},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"void_support": "SUPPORTED"},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"manifest_schema_version": "p44a.other.v1"},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCHEMA_FAIL_CLOSED",
            ),
            (
                {"total_net_paper_units": Decimal("1")},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_ECONOMICS_FAIL_CLOSED",
            ),
            (
                {"manifest_count": 1},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"replayed_manifest_count": -1},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"registry_digest": "0" * 64},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DIGEST_FAIL_CLOSED",
            ),
            # Swapping totals while keeping economics consistent
            # still breaks the registry digest.
            (
                {
                    "total_stake_units": Decimal("9"),
                    "total_returned_stake_units": Decimal("9"),
                },
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DIGEST_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    replace(registry, **overrides)

    def _registry_contract(
        self,
    ) -> VoidProspectiveEvidenceManifestRegistryContract:
        return build_void_prospective_evidence_manifest_registry_contract(
            [
                self._manifest_contract(),
                self._disjoint_manifest(),
                self._manifest_contract(),
            ]
        )

    def test_void_manifest_registry_payload_round_trips(self) -> None:
        registry = self._registry_contract()
        parsed = (
            parse_void_prospective_evidence_manifest_registry_payload(
                registry.to_payload()
            )
        )
        self.assertEqual(parsed, registry)
        self.assertEqual(parsed.replayed_manifest_count, 1)
        self.assertFalse(parsed.settlement_applied)
        self.assertTrue(parsed.positions_remain_pending)
        self.assertTrue(parsed.requires_owner_approval)
        self.assertFalse(parsed.void_grading_enabled)
        self.assertEqual(
            parsed.void_support, VOID_SUPPORT_NOT_SUPPORTED
        )
        self.assertFalse(hasattr(parsed, "to_p40_outcome"))

    def test_void_manifest_registry_payload_rejects_bad_shape(
        self,
    ) -> None:
        payload = self._registry_contract().to_payload()
        missing = dict(payload)
        del missing["registry_digest"]
        cases = [
            (
                dict(payload, settlement_status="VOID"),
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_KEYS_FAIL_CLOSED",
            ),
            (
                missing,
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_KEYS_FAIL_CLOSED",
            ),
            (
                dict(payload, schema_version="p44a.other.v1"),
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_SCHEMA_FAIL_CLOSED",
            ),
            # JSON numbers must not coerce into decimal totals, and
            # non-canonical decimal text is not the pinned form.
            (
                dict(payload, total_stake_units=5.5),
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_TYPE_FAIL_CLOSED",
            ),
            (
                dict(payload, total_stake_units="5.50"),
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_NONCANONICAL_FAIL_CLOSED",
            ),
            (
                dict(
                    payload,
                    manifest_evidence_digests=tuple(
                        payload["manifest_evidence_digests"]
                    ),
                ),
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_TYPE_FAIL_CLOSED",
            ),
            (
                dict(payload, prediction_row_ids=["a" * 64, 1]),
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_TYPE_FAIL_CLOSED",
            ),
        ]
        for bad, code in cases:
            with self.subTest(code=code):
                with self.assertRaisesRegex(RuntimeError, code):
                    parse_void_prospective_evidence_manifest_registry_payload(
                        bad
                    )
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_PAYLOAD_INVALID_FAIL_CLOSED",
        ):
            parse_void_prospective_evidence_manifest_registry_payload(
                "registry"  # type: ignore[arg-type]
            )

    def test_void_manifest_registry_payload_rejects_tampered(
        self,
    ) -> None:
        payload = self._registry_contract().to_payload()
        for overrides, code in (
            (
                {"settlement_applied": True},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"positions_remain_pending": False},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
            ),
            (
                {"void_grading_enabled": True},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"void_support": "SUPPORTED"},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DISCLOSURE_FAIL_CLOSED",
            ),
            (
                {"manifest_schema_version": "p44a.other.v1"},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCHEMA_FAIL_CLOSED",
            ),
            (
                {"manifest_count": 1},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"manifest_count": True},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"replayed_manifest_count": -1},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED",
            ),
            (
                {
                    "prediction_row_ids": list(
                        reversed(payload["prediction_row_ids"])
                    )
                },
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_SCOPE_FAIL_CLOSED",
            ),
            (
                {"total_net_paper_units": "1"},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_ECONOMICS_FAIL_CLOSED",
            ),
            # Swapping totals while keeping economics consistent,
            # or dropping the replay, still breaks the digest.
            (
                {
                    "total_stake_units": "9",
                    "total_returned_stake_units": "9",
                },
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DIGEST_FAIL_CLOSED",
            ),
            (
                {"replayed_manifest_count": 0},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DIGEST_FAIL_CLOSED",
            ),
            (
                {"registry_digest": "0" * 64},
                "VOID_PROSPECTIVE_MANIFEST_REGISTRY_DIGEST_FAIL_CLOSED",
            ),
        ):
            with self.subTest(code=code, overrides=overrides):
                with self.assertRaisesRegex(ValueError, code):
                    parse_void_prospective_evidence_manifest_registry_payload(
                        dict(payload, **overrides)
                    )


    def test_void_manifest_registry_replay_is_idempotent(self) -> None:
        registry = self._registry_contract()
        # Rebuilt or re-read identical registry replays as a no-op.
        self.assertEqual(
            classify_void_prospective_evidence_manifest_registry_replay(
                registry, self._registry_contract()
            ),
            "IDEMPOTENT_REPLAY",
        )
        parsed = (
            parse_void_prospective_evidence_manifest_registry_payload(
                registry.to_payload()
            )
        )
        self.assertEqual(
            classify_void_prospective_evidence_manifest_registry_replay(
                registry, parsed
            ),
            "IDEMPOTENT_REPLAY",
        )
        # A fully disjoint registry is distinct evidence.
        disjoint = (
            build_void_prospective_evidence_manifest_registry_contract(
                [
                    self._manifest_for(
                        [
                            self._prospective_contract(
                                prediction_row_id="d" * 64,
                                provider_game_id="fixture-game-4",
                            )
                        ]
                    )
                ]
            )
        )
        self.assertEqual(
            classify_void_prospective_evidence_manifest_registry_replay(
                registry, disjoint
            ),
            "DISTINCT_EVIDENCE",
        )
        # Classification settles nothing.
        self.assertFalse(registry.settlement_applied)
        self.assertTrue(registry.positions_remain_pending)
        self.assertFalse(registry.void_grading_enabled)

    def test_void_manifest_registry_conflicting_replay_rejected(
        self,
    ) -> None:
        registry = self._registry_contract()
        # Same manifests without the recorded replay: overlapping
        # digests/scope with a different pinned payload, never a
        # silent replacement of reviewed evidence.
        without_replay = (
            build_void_prospective_evidence_manifest_registry_contract(
                [self._manifest_contract(), self._disjoint_manifest()]
            )
        )
        # A subset registry overlaps the frozen one, both ways.
        subset = (
            build_void_prospective_evidence_manifest_registry_contract(
                [self._manifest_contract()]
            )
        )
        # Different evidence over shared positions also conflicts.
        restated = (
            build_void_prospective_evidence_manifest_registry_contract(
                [
                    self._manifest_for(
                        [
                            self._prospective_contract(stake_units="2"),
                            self._prospective_contract(
                                prediction_row_id="b" * 64,
                                provider_game_id="fixture-game-2",
                                stake_units="2.5",
                            ),
                        ]
                    )
                ]
            )
        )
        for existing, incoming in (
            (registry, without_replay),
            (without_replay, registry),
            (registry, subset),
            (subset, registry),
            (registry, restated),
            (restated, registry),
        ):
            with self.subTest(
                existing=existing.registry_digest[:8],
                incoming=incoming.registry_digest[:8],
            ):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_REGISTRY_CONFLICT_FAIL_CLOSED",
                ):
                    classify_void_prospective_evidence_manifest_registry_replay(
                        existing, incoming
                    )

    def test_void_manifest_registry_replay_revalidates(self) -> None:
        registry = self._registry_contract()
        for bad in (registry.to_payload(), self._manifest_contract()):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_REGISTRY_REPLAY_INVALID_FAIL_CLOSED",
                ):
                    classify_void_prospective_evidence_manifest_registry_replay(
                        registry, bad  # type: ignore[arg-type]
                    )
        # A tampered settled claim never classifies as a replay,
        # even against itself.
        object.__setattr__(registry, "settlement_applied", True)
        with self.assertRaisesRegex(
            ValueError,
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
        ):
            classify_void_prospective_evidence_manifest_registry_replay(
                registry, registry
            )

    def _disjoint_registry(
        self,
    ) -> VoidProspectiveEvidenceManifestRegistryContract:
        return build_void_prospective_evidence_manifest_registry_contract(
            [
                self._manifest_for(
                    [
                        self._prospective_contract(
                            prediction_row_id="d" * 64,
                            provider_game_id="fixture-game-4",
                        )
                    ]
                )
            ]
        )

    def test_void_manifest_registry_merge_unions_disjoint(self) -> None:
        registry = self._registry_contract()
        disjoint = self._disjoint_registry()
        # Merging one registry is the identity, digest included.
        self.assertEqual(
            merge_void_prospective_evidence_manifest_registry_contracts(
                [registry]
            ),
            registry,
        )
        merged = (
            merge_void_prospective_evidence_manifest_registry_contracts(
                [disjoint, registry, self._registry_contract()]
            )
        )
        self.assertIsInstance(
            merged, VoidProspectiveEvidenceManifestRegistryContract
        )
        # Exact registry re-submission adds no manifest or scope;
        # its recorded submissions count as replays, preserving
        # manifest + replayed = total submissions (3 + 1 + 3).
        self.assertEqual(merged.manifest_count, 3)
        self.assertEqual(merged.replayed_manifest_count, 4)
        self.assertEqual(
            merged.manifest_evidence_digests,
            tuple(
                sorted(
                    registry.manifest_evidence_digests
                    + disjoint.manifest_evidence_digests
                )
            ),
        )
        self.assertEqual(
            merged.prediction_row_ids,
            ("a" * 64, "b" * 64, "c" * 64, "d" * 64),
        )
        self.assertEqual(merged.would_be_void_count, 4)
        self.assertEqual(merged.total_stake_units, Decimal("6.5"))
        self.assertEqual(
            merged.total_returned_stake_units, Decimal("6.5")
        )
        self.assertEqual(merged.total_net_paper_units, Decimal("0"))
        self.assertEqual(merged.total_paper_cost_units, Decimal("0"))
        # Input order does not matter: same inputs, same digest.
        reordered = (
            merge_void_prospective_evidence_manifest_registry_contracts(
                [registry, self._registry_contract(), disjoint]
            )
        )
        self.assertEqual(reordered, merged)
        # The merged registry round-trips through the strict parser.
        self.assertEqual(
            parse_void_prospective_evidence_manifest_registry_payload(
                merged.to_payload()
            ),
            merged,
        )
        # Shadow evidence only: nothing settled, grading disabled.
        self.assertFalse(merged.settlement_applied)
        self.assertTrue(merged.positions_remain_pending)
        self.assertTrue(merged.requires_owner_approval)
        self.assertFalse(merged.void_grading_enabled)
        self.assertEqual(merged.void_support, VOID_SUPPORT_NOT_SUPPORTED)
        self.assertFalse(hasattr(merged, "to_p40_outcome"))

    def test_void_manifest_registry_merge_rejects_conflicts(
        self,
    ) -> None:
        registry = self._registry_contract()
        disjoint = self._disjoint_registry()
        without_replay = (
            build_void_prospective_evidence_manifest_registry_contract(
                [self._manifest_contract(), self._disjoint_manifest()]
            )
        )
        subset = (
            build_void_prospective_evidence_manifest_registry_contract(
                [self._manifest_contract()]
            )
        )
        for registries in (
            [registry, without_replay],
            [without_replay, registry],
            [disjoint, registry, subset],
            [subset, disjoint, registry],
        ):
            with self.subTest(count=len(registries)):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_REGISTRY_CONFLICT_FAIL_CLOSED",
                ):
                    merge_void_prospective_evidence_manifest_registry_contracts(
                        registries
                    )

    def test_void_manifest_registry_merge_rejects_invalid(
        self,
    ) -> None:
        registry = self._registry_contract()
        with self.assertRaisesRegex(
            RuntimeError,
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_MERGE_EMPTY_FAIL_CLOSED",
        ):
            merge_void_prospective_evidence_manifest_registry_contracts(
                []
            )
        for bad in (
            registry.to_payload(),
            [registry.to_payload()],
            [self._manifest_contract()],
            "registry",
            None,
        ):
            with self.subTest(bad=type(bad).__name__):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "VOID_PROSPECTIVE_MANIFEST_REGISTRY_MERGE_INVALID_FAIL_CLOSED",
                ):
                    merge_void_prospective_evidence_manifest_registry_contracts(
                        bad  # type: ignore[arg-type]
                    )
        # A tampered settled registry never enters the merge.
        object.__setattr__(registry, "settlement_applied", True)
        with self.assertRaisesRegex(
            ValueError,
            "VOID_PROSPECTIVE_MANIFEST_REGISTRY_NOT_SETTLED_FAIL_CLOSED",
        ):
            merge_void_prospective_evidence_manifest_registry_contracts(
                [registry]
            )


if __name__ == "__main__":
    unittest.main()
