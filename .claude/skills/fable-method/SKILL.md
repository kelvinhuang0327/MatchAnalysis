---
name: fable-method
description: 當提示詞寫「須使用 /fable-method」或要求用 fable-method 修一類問題時使用：一個 PR 修整類問題、表格驅動測試、CI 綠燈即驗收。
---

# /fable-method

先讀 repo 根目錄的 `AGENTS.md`：規則、這個 repo 的實際指令（install／test／lint／e2e／測試資料庫）與必知事項都在那裡，這裡不重複。

四條規則（完整說明見 `AGENTS.md` 的「/fable-method」一節）：

1. 一個 PR 修掉整類問題，不只修單一案例。
2. 用表格驅動測試涵蓋整類案例。
3. CI 綠燈是唯一的驗收標準。
4. 不開只有文件、只有釘選雜湊或只有逐項 verifier 的 PR。
