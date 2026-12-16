# AGENTS.md

給 Codex／Claude Code 等 coding agent 的規則。提示詞寫「須使用 /fable-method」時，指的就是下面這一節。

## /fable-method

1. 一個 PR 修掉整類問題，不只修單一案例。
2. 用表格驅動測試涵蓋整類案例。
3. CI 綠燈是唯一的驗收標準。
4. 不開只有文件、只有釘選雜湊或只有逐項 verifier 的 PR。

最小文件治理、最大實作，不新增沒有意義的檢核。

## 指令（與 `.github/workflows/ci.yml` 相同；Python 3.14 + uv，只用標準函式庫）

- 環境變數：`PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1`
- 編譯檢查：`uv run --frozen python -m compileall -q src tests`
- 測試（unit／integration／architecture）：`uv run --frozen python -m unittest discover -s tests`
- Legacy fit（CI 的 macOS job）：`/usr/bin/python3` 3.9.6 + `numpy==1.26.2` + `scipy==1.13.1` + `scikit-learn==1.3.2`，設 `MATCHANALYSIS_REQUIRE_FIT_RUNTIME=1` 後跑 `uv run --frozen python -m unittest -v tests.unit.test_reconstruct_moneyline_walk_forward_model tests.unit.test_train_moneyline_challenger tests.unit.test_rolling_moneyline_oos tests.unit.test_offline_moneyline_retraining_baseline tests.characterization.test_p22b_deterministic_challenger_training tests.interfaces.cli.test_offline_moneyline_retraining_baseline_cli tests.interfaces.cli.test_rolling_moneyline_oos_cli tests.interfaces.cli.test_train_moneyline_challenger_cli`；沒有這個 runtime 時這些測試會 skip。
- Pinned legacy fixture（CI 的 Python checks job）：P83E／P84B characterization 測試讀 Betting-pool `03b2fcf4de1a13ee9929afcef803d61955c9f41b` 的 `data/mlb_2026/predictions/mlb_2026_prediction_rows.jsonl` 與 `data/mlb_2026/schedule/mlb_2026_schedule.jsonl`；本機設 `MATCHANALYSIS_P83E_SNAPSHOT`／`MATCHANALYSIS_P84B_SCHEDULE_SNAPSHOT` 指向這兩個檔案才會跑，沒設時 skip。
- 沒有 lint、typecheck、e2e 或測試資料庫。

## 必知事項

- CI 在 Python checks 與 legacy fit 兩個 job 的測試後都檢查 `git status --porcelain` 必須為空：測試不可修改或新增任何追蹤中的檔案。
- `src/match_analysis` 的 runtime import 只能用標準函式庫或本 package；依賴方向由 `tests/architecture/test_dependency_rules.py` 強制（core／domain 不依賴外層，application 不依賴 infrastructure／interfaces）。
- 在 `src/match_analysis` 新增或刪除檔案，要同步更新該測試的 `AUTHORIZED_SOURCE_PATHS`。
- 該測試也用 sha256 釘住部分 source／test 檔，改到這些檔會失敗。
- 已 commit 的 P22B 產物是在 macOS Python 3.9.6 上 fit 的，Linux 的結果在最後一個 float bit 上會不同，所以 legacy fit 測試只在 macOS job 跑。P20A 重建測試的期望值與已 commit 的 P20A／P20B／P21A 報告都在同一個 runtime 上重新產生（原始 legacy 係數 `5a0e7a0a…` 沒有任何 build 能逐位重現，新基準 `8413fba1…` 係數／截距差 ≤7.12e-5，parity tolerance 因此為 `1e-4`）。
