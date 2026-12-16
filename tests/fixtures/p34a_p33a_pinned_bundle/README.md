# P34A pinned P33A bundle fixture

This directory holds one deterministic, committed P33A bundle snapshot:

`cd7300f5c489977f5021d337f1a6083cb06eae8ce2042fe7116e780485a773bc/`

It replaces the ephemeral `/tmp/matchanalysis-p33a-daily-paper-run/live-smoke-20260812-r3`
bundle that three P34A tests previously required, so those tests were skipped
whenever the live-smoke directory was absent (including CI).

Provenance and limits:

- Constructed deterministically on 2026-12-16; it is **not** captured live
  data and contains synthetic game/team identities.
- It preserves the live-smoke accounting shape the tests assert: 15 official
  games, 0 settleable predictions, 15 structural (`FEATURE_UNAVAILABLE`)
  rows, 14 source rows, 4 qualified observations, 10 rejected rows.
- All internal fingerprints (`run_manifest_fingerprint`,
  `source_manifest_fingerprint`, frozen-input hashes, analysis/summary
  hashes, bundle fingerprint) are self-consistent, so
  `load_p33a_authority` verifies it exactly like a frozen bundle.
- It is a P34A settlement-authority fixture only. It deliberately omits the
  model artifact and capture files, so it is not a P33A replay bundle, and it
  must not be used as evidence about real games or model performance.
- VOID settlement is not enabled by this fixture; all rows are structural
  non-prediction rows.
