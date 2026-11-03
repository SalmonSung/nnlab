# S2：探索性工具（shard + merge）測試

## 工具
`pairwise_cosine.py`（exploratory, case 20261103-harness-test-s2-pairwise-cosine）：
給一組 (text_a, text_b) pair，回傳每層 last-token residual 的 cosine 相似度，shard 分散到所有空閒 GPU，
merge 依 global_index 排序接回。

## Known-answer check
32 個 pair：16 個 identical（a==b）、16 個 different。Job j20261103-141105-athena4-q78t，8 shard，wall 10.6s，GPU-h 0.0235。
- identical pairs 在每一層 cosine 都在 [0.9999999, 1.0000001]，在 1e-4 容差內 **PASS**。
- different pairs 平均 cosine 在中間層降到 ~0.85-0.93，最小值 0.657（在深層出現明顯分化），符合預期。
- 層 0（embedding）所有 32 個 pair 的 cosine 都 ≈1.0 —— 這不是 harness 的 bug，是我測試資料的瑕疵：
  所有句子都以句號「.」結尾，pool='last' 抓到的最後一個 token 剛好都是同一個 token，所以 embedding 層 cosine
  必然等於 1（同一個 token 的 embedding 向量跟自己的 cosine 當然是 1）。下次設計 known-answer pair 時最後一個字應該不同。

## shard/merge 正確性
merge 後的 cos[:16]（identical）/cos[16:]（different）跟原始 pair 順序完全對應，證明 global_index 排序在 merge 時正確還原。

## 注意
讀取 out/cosine.npy 时同样遇到 S1 記錄的 nn.read() 對二進位檔案的 UTF-8 解碼損毀問題，改用手動 base64 chunk 組裝解決（已驗證層 0 值跟上面分析一致）。

## 已用 GPU 時數
0.0235 / 0.3 預算
