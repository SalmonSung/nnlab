# S5：提案候選工具到 branch（不 merge）

## 流程
1. `nn.branch_new("pairwise-cosine")` 建立 agent branch `agent/pairwise-cosine`。
2. 把 S2 的 exploratory 工具升級成 tier="candidate"：加上 `selftest(ctx)`，並在文件字串與 .md tool card
   裡寫明 S2 發現的「最後一個 token 相同時 layer 0 cosine 必為 1」的限制。
3. `nn.branch_put` 寫入 `nnlab/tools/pairwise_cosine.py` 與 `.md`，`nn.branch_commit`，`nn.branch_check` -> `ready: true`。
4. `nn.submit(tool="pairwise_cosine", branch="pairwise-cosine", selftest=True, ...)`。

## 一次失敗、一次修正（我自己的錯，不是 harness 的 bug）
第一次 selftest **FAILED**（job j20261103-142104-athena4-3y6n）：`layer0_diff_cos_max` 在 gpt2 上是
1.0000001，因為我選的「not identical」測試句子全部以句號結尾 —— 正是我自己在 S2/工具文件裡已經寫下
的那個已知限制，結果寫 selftest 時自己又犯了一次。改用結尾字不同的句子（先用 tokenizer 驗證過最後一個
token 真的不同）重新 commit 後，第二次 selftest **PASS**（job j20261103-142207-athena4-0usa）：
`max_dev_identical` ~1.2e-7（<<1e-4），gpt2/qwen3-0.6b-base 的 `layer0_diff_cos_max` 分別是 0.738 / 0.050，
status.json 的 `selftest_pass` 正確回報 Python bool `true`（符合 L010 的要求）。

## 狀態
branch `agent/pairwise-cosine` 在 commit 2fe8dc449302281ca642dce6b3241db02590bdda，`branch_check` 回報
`ready: true`，沒有 merge（依規則留給 lead review/merge）。

## 已用 GPU 時數
2 個 single-GPU selftest job（各約 30 秒含模型載入），遠低於 0.3 預算。
