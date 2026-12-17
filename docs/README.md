# Documentation

- [ADR-0001: Modular monolith and migration boundary](decisions/ADR-0001-modular-monolith-and-migration-boundary.md)
- [Settlement and evaluation disclosure template](settlement-evaluation-disclosure-template.md)
- [Settlement contract (current behavior)](settlement-contract.md)
- [Reproducibility provenance, pinned fixtures, and runtime pin policy](reproducibility-provenance.md)

## Known limitations

- Paper positions only; this project never submits or supports real bets and
  is not production ready.
- The official result contract does not support VOID grading, so non-final
  games remain pending instead of being settled.
- Requires Python >= 3.14 (verified with 3.14.4).
- No scheduler, database, frontend, model training, automatic promotion,
  Run Line support, or Kelly sizing.
- [VOID settlement design (not yet implemented)](void-settlement-design.md)
- [VOID activation decision record (decided: refund rule, activation deferred)](void-activation-decision-record.md)
