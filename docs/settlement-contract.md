# Settlement contract (current behavior)

This document locks in the current settlement behavior. It describes what
the code does today; changing any row is a contract change that needs its
own decision record.

| Game state | Settlement behavior |
| --- | --- |
| FINAL, non-tied integer scores | Settles WIN/LOSS using the odds frozen with the decision; paper cost is charged. |
| Scheduled / In Progress | Remains pending; no result is fabricated. |
| Postponed | Remains pending until an authoritative FINAL result exists. |
| Suspended | Remains pending until an authoritative FINAL result exists. |
| Cancelled | Remains pending. The current official result contract does not support VOID grading (`void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT`), so cancelled games are **not** settled as VOID. |
| Tied FINAL | Rejected by the final-result authority (HOME/AWAY-only); does not settle. |
| Conflicting FINAL result for an already settled game | Rejected; the frozen record is not overwritten. |

Characterization coverage:

- `tests/unit/test_p53a_daily_final_settlement.py`
  - scheduled/in-progress games stay pending
  - postponed/suspended/cancelled games stay pending
  - partial and full FINAL settlement, idempotent replay, conflicting
    FINAL rejection
- `tests/unit/test_moneyline_paper_decision.py`
  - the current contract does not infer VOID from a `VOID` status row

Paper positions only; nothing here submits or supports real bets.
