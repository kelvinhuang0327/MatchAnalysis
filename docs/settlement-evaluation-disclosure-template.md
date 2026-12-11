# Settlement and evaluation disclosure template

Copy this template when reporting a paper-position settlement or evaluation
run, and fill in every field. State "n/a" with a reason instead of omitting a
field.

## Run identity

- Prediction run ID:
- Data mode (PROSPECTIVE / FIXTURE):
- Game type cohort (R / other, list each cohort separately):
- Quote source and capture timestamp:
- Final results source and normalization version:

## Policy inputs

- min-net-ev:
- max-quote-age-seconds:
- paper-cost-per-unit:
- Stake: 1 paper unit (fixed)

## Outcomes

- Decisions recorded (BET / NO_BET, with NO_BET reasons):
- Settled positions (WIN / LOSS):
- Pending positions and why (including non-final games; VOID grading is not
  supported by the current result contract,
  `void_support: NOT_SUPPORTED_BY_CURRENT_OFFICIAL_RESULT_CONTRACT`):
- Paper cost charged (WIN/LOSS only, not VOID):

## Limitations

- Paper positions only; no real-money execution.
- Identity mismatches, stale/future quotes, and missing configuration produce
  NO_BET records; list how many occurred.
- Non-R predictions are diagnostic only; headline metrics are regular season.
