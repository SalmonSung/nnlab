# S1：logit_lens + activation_capture 端到端測試

## 問題
Qwen3-0.6B-Base 對「The capital of <country> is」在哪一層第一次把首都詞排到 top-1？（32 個首都，全部確認為帶前導空格的單一 token）

## 結果（僅作測試用途，數字不作為科學結論，0.6B 只是冒煙測試）
- logit_lens job j20261103-140635-athena4-8c0w：8 個 shard（每 GPU 一個），wall 10.5s，GPU-h 0.0234。
- 31/32 個國家在某一層達到 target_rank=0（top-1），中位數第 25 層（模型共 29 個 resid 位置，0=embedding，28=最後一層 block 輸出）。
- 唯一一個始終未到 top-1 的是 Cuba/Havana（並非科學結論，只是確認 logit_lens 工具能回傳逐項逐層 rank）。
- 最後一層 decode 與模型自己 logits 的 maxabs diff = 0.0，驗證 logit_lens 的 final-norm 處理正確（對應 L012）。
- activation_capture job j20261103-140738-athena4-34os：resid, pool=last，8 shard，wall ~同量級，GPU-h 0.0231。metrics.json 的 mean_norm_per_layer 與我手動用 base64 chunk 重組 out/resid.npy 算出的逐層 norm 完全一致。

## 發現的 bug（詳見 harness_test_report.md）
`nn.read(job, "out/resid.npy")` 回傳的字串裡有 22.6% 的位元組被 U+FFFD 取代 —— client.py 的 `read()` 對所有非 JSON 檔案都無條件做 `buf.decode(errors="replace")`，對二進位檔（.npy）會靜默損毀資料。用底層 `nn.cli(node, "cat", ...)` 自己組 base64 chunk 可以正確還原（已驗證與 metrics.json 的 norm 完全吻合）。

## 已用 GPU 時數
0.0465 / 0.3 預算


## S6：replay 測試（附加於本 case）
`nn.cli("athena4","replay","start",case)` -> rid r20261103-142258-athena4-4ost（pinned 到原始 commit 0993c7301042）。
第一次 `replay check` 遇到暫時性的 busy（7/8 free，後來 0/8 free，應該是跟我同時在跑的 S5 selftest job 重疊所致），
`replay` 沒有自動重試機制，需要手動重複呼叫 `replay check` 直到 pending 消失。

| job（原始） | replay job | reproduced | compared_values | max_rel_diff |
|---|---|---|---|---|
| j20261103-140635-athena4-8c0w (logit_lens) | j20261103-142313-athena4-fw8a | True | 88 | 0.0 |
| j20261103-140738-athena4-34os (activation_capture) | j20261103-142330-athena4-ahob | True | 186 | 0.0 |

兩個 job 都在同一台 athena4、同樣 shard=8 的情況下完全 bit-exact 重現（max_rel_diff=0.0），**PASS**。
