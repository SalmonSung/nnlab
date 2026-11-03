# S7：失敗記錄測試

## 做法
寫了一個一定會丟例外的 exploratory 工具 `crash_on_purpose.py`，`run()` 一進去就 `raise RuntimeError(...)`。

## 結果
- athena4 當時被另一個不是我的 job（j20261103-142409-athena4-h0yy）佔滿全部 8 張卡
  （`busy`, retry_after_s=3593，約 1 小時——這個數字看起來一樣來自靜態 est_minutes，不是其他 job 的真實剩餘時間），
  改到空閒的 athena5 跑（此工具不需要真的 GPU 運算）。job j20261103-142432-athena5-1naj：
  `state=failed`，`exit_codes=[1]`，`wall_s=0.0`，`gpu_hours=0.0`。
- `worker_0.log` 完整保留 traceback，結尾正是
  `RuntimeError: harness-test-s7: deliberate failure for testing nnlab's failure recording`。**PASS**
- `nn.cli("athena4","case","autocheck", case)` 寫入 verdict：
  `outcome=failure`, `category="infra"`, `science="na"`，
  problems=["all 1 analysis jobs failed", "results/summary.md (the agent's conclusion) is missing"]。

## 觀察（非 bug，但值得記錄的行為）
autocheck 把這個「工具自己主動丟例外」的失敗歸類成 `category="infra"`，而不是 `tool_bug`。
從 worker log 其實看得出來是工具本身的程式碼丟出例外（而非排程器/硬體層級的問題），
autocheck 目前的分類邏輯似乎只看「有沒有 job 失敗」，沒有進一步讀 traceback 來區分
`tool_bug` 還是 `infra`。建議未來版本讓 autocheck 讀 worker log 的例外型別再分類。

## 已用 GPU 時數
約 0 / 0.2 預算（失敗立即退出，wall_s=0.0）。
