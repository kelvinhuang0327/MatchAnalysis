# MatchAnalysis

MatchAnalysis is a minimal Python modular-monolith foundation for describing
matches and their evidence. Its Moneyline decision path records hypothetical
paper positions and settlements only; it never submits or supports real bets.
It is not production ready.

## Architecture

Dependencies point inward:

```text
interfaces
    ↓
application
    ↓
core and baseball domain

infrastructure
    ↓
application ports and domain

core and domain
    ↓
Python standard library only
```

The `core` and `baseball.domain` packages cannot depend on application,
infrastructure, or interfaces. Application code cannot depend on
infrastructure or interfaces. Infrastructure may implement application ports,
and interfaces may call application use cases.

Betting-pool is a frozen, read-only reference implementation. Future migration
must proceed capability by capability, beginning with characterization and
ending with explicit parity evidence. No legacy capability is migrated by this
bootstrap.

## Run the checks

Python 3.14.4 was used to verify this bootstrap.

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q src tests
```

GitHub Actions runs the same two commands on Python 3.14 for every pull
request (`.github/workflows/ci.yml`). Tests that need the pinned legacy fit
runtime (`/usr/bin/python3` with numpy and scikit-learn) skip with a stated
reason when that interpreter is not present, as on a clean CI runner.

## Moneyline paper decisions

The V1 consumer reads one frozen P50C Moneyline run, then records both BET and
NO_BET decisions in an isolated state file. It never writes the P50C prediction
ledger or the existing paper ledgers. Without quote input it records
`NO_BET / ODDS_SOURCE_NOT_CONFIGURED`. To read the configured public TSL source,
use `--fetch-live-tsl`; its capture and paper state are stored under
`report/moneyline_paper_decision_v1/`.

Provide all three policy inputs. The values below are illustrative assumptions,
not tuned betting parameters:

```bash
PYTHONPATH=src ./.venv/bin/python -m match_analysis.interfaces.cli.moneyline_paper_decision \
  --prediction-run p50c_run_<run-id> \
  --data-mode PROSPECTIVE \
  --fetch-live-tsl \
  --min-net-ev 0.05 \
  --max-quote-age-seconds 900 \
  --paper-cost-per-unit 0.02
```

For offline ingestion, replace `--fetch-live-tsl` with
`--quote-snapshots path/to/normalized_quotes.jsonl`. Each row must include the
full game identity from the frozen prediction, `market: "MONEYLINE"`,
`market_code: "MNL"`, the observation timestamp, source and source identity,
and decimal odds for both HOME and AWAY. Use `--data-mode FIXTURE` only for
clearly marked fixture data. Add `--final-results` with P44A normalized FINAL
result rows to settle eligible paper positions and grade all applicable
predictions.

The stake is fixed at one paper unit. `paper_cost_per_unit` is charged on WIN
and LOSS and is not charged on VOID; the current official result contract does
not support VOID grading, so non-final games remain pending. The state records
quote provenance and uses the odds frozen with each decision for settlement.
Missing configuration, invalid or late data, stale/future quotes, and identity
mismatches produce NO_BET records.

Moneyline game identity preserves MLB's exact `gameType`. P52A and P53A
default to `R`; use P52A's `--game-type` to opt into one exact provider type,
then pass the same `--game-type` to P53A for that frozen run. Non-R predictions
are marked `POSTSEASON_OR_NON_R_DIAGNOSTIC` because the existing champion model
was trained on regular-season data. The paper state also reports separate
cohorts and labels any all-type totals.

P50C's forward summary groups results by market and `gameType`
(`market_cohorts`), and its headline metrics are regular-season Moneyline only.
Rows without `market_id` count as Moneyline only when they carry its home/away win
probabilities; any other missing or unrecognised market is listed under `unknown`.
`all_market_record_count` (所有盤口筆數) is a row count, not
a hit rate. `priced_regular_season_moneyline` counts settled regular-season
Moneyline games with a comparable pregame quote against the 50-game minimum;
below it the summary says 不能下結論. To print it:

```bash
PYTHONPATH=src ./.venv/bin/python -m match_analysis.interfaces.cli.run_p50c_prediction_lifecycle summary
```

### 每日步驟（例行賽獨贏，紙上紀錄）

每天晚上（台北時間約 20:00 到 22:00）在 repo 根目錄依序跑前兩個指令，比賽快開打時再跑第三個：

```bash
# 1. 結算前一天：凍結的預測對上官方賽果，更新 x/50
PYTHONPATH=src ./.venv/bin/python -m match_analysis.interfaces.cli.run_daily_moneyline_settlement

# 2. 處理今天：凍結當天全部例行賽，並配上台彩賽前賠率
PYTHONPATH=src ./.venv/bin/python -m match_analysis.interfaces.cli.run_daily_moneyline_capture

# 3. 開賽前 30 分鐘內：記下收盤賠率（可以重複跑，每一批開賽前跑一次）
PYTHONPATH=src ./.venv/bin/python -m match_analysis.interfaces.cli.run_daily_moneyline_closing
```

- 日期是 MLB 官方日期（美國日期）。`capture` 預設台北的今天，這些比賽多半在台北
  當天深夜到隔天上午開打；`settlement` 預設台北的昨天。要指定日期時加
  `--date YYYY-MM-DD`，要完整報告時加 `--json`。
- 畫面會列出當天場數、凍結場數、有合格賠率的場數、沒凍結和缺賠率的原因，以及目前
  x/50。只有開賽前凍結、報價在決策前 120 秒內、而且已經結算的例行賽才會計入。
- 同一天可以重跑：已凍結和已有賠率的場次不會重做，只補先發剛公布或上次缺賠率的場次。
- 台彩來源失敗時預測照樣凍結，畫面會寫原因；開賽前重跑就能補賠率。憑證驗證失敗時
  不會關閉 HTTPS 驗證。
- 球季初很多場會被排除，這是正常的：兩隊都要有 10 場已完賽，兩位先發各要有 2 次當季先發。
- 請求數上限是 `1 + 2 × 場數 + 4`（賽程、先發紀錄、台彩），15 場是 35 次。
- 新檔案寫在 `report/p50c_prospective_prediction_shadow_ledger/`（`intake/`、`runs/`）和
  `report/moneyline_paper_decision_v1/daily_capture_v1/<日期>/`。原始回應
  （`source_captures/`）只留在本機，不進 git；報告保留每份的 sha256。
- 這三個指令不建立排程、不下注、不改模型。指令以 0 結束代表跑完，1 代表沒有完成。

#### 收盤價值

**收盤價值不等於獲利。** 它只回答「模型選的那一邊，到開賽前機率有沒有往上走」，不含抽水、
輸贏和本金，也不計入 x/50。

- 收盤賠率：開賽前最後一筆合格報價，而且要在開賽前 30 分鐘內（`CLOSING_WINDOW_SECONDS`）、
  比決策當下的報價晚。每場只記一次：窗口內第一次抓到合格報價就定案，之後不再抓也不覆蓋，
  所以越接近開賽跑越好。開賽後抓到的一律不收。
- 計算：收盤價值 = 收盤時的去水機率 − 決策當下的去水機率，都看模型選的那一邊。去水用等比例法，
  兩邊各取 1/賠率再除以總和。例如選主隊，決策當下 1.90／1.90 是 50.0%，收盤 1.80／2.00 是
  2.00 ÷ 3.80 = 52.6%，收盤價值是 +2.6 個百分點。
- 畫面列出場數、平均、中位數、正值比例、95% 區間和缺收盤的原因。同一天的比賽會一起動，所以區間
  用固定種子按日期重抽樣。至少要 50 場而且 10 天，否則顯示「還不能下結論」。
- 日期預設是美國東部的今天，所以台北隔天上午跑也會處理前一晚凍結的那一批。美國夜場多在台北
  上午 7 點到 10 點開打。沒有場次進入窗口時不會連到任何來源；有的話一次最多 5 個請求。
- 只處理已凍結而且決策當下有合格賠率的場次。延賽、官方改了開賽時間或隊伍、來源失敗都不記，畫面會寫原因。
- 新檔案寫在 `report/moneyline_paper_decision_v1/closing_value_v1/<日期>/`，不改任何既有紀錄。
- 只看累計結果用 `--report-only`。`--replay-history` 用 repo 內 2026 年 4 到 5 月的台彩報價存檔
  重跑一次計算；那段時間沒有可配對的模型預測，每場固定看主隊，只用來驗證計算，不是前瞻成績。

## Documentation

See [docs/README.md](docs/README.md) for the documentation index, known
limitations, and the settlement/evaluation disclosure template.

## Explicit exclusions

The paper decision path adds no scheduler, database, frontend, model training,
automatic promotion, Run Line support, Kelly sizing, or real-money execution.
