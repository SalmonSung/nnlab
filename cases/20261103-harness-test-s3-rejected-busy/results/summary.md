# S3：rejected 與 busy 處理測試

## S3a：rejected -> 換host
對 athena4 送 logit_lens(qwen3-8b-base) -> status=rejected，why="weights 'qwen3-8b-base' not on athena4"，
other_hosts 顯示 athena5 有這個權重且 8 張全空。照 reply 的指示，改到 athena5 跑 4-prompt、single-GPU 的小版本
（job j20261103-141237-athena5-3kbf），順利完成、merge 無錯誤 —— 這也確認了 lead 在 14:13 JST 修的
merge() 在 single/multi/cpu 模式下 FileNotFoundError 的 bug 已修好（我的 job 提交時間晚於修復提交 c7cb46d）。
**PASS**

## S3b：busy -> 等待
先用 2000 筆文字送出 activation_capture（shard, gpus=all, athena4），佔滿 8 張卡。
**此步驟撞到一個 bug**（見下）。用 texts_file 繞過之後成功佔滿 8 張卡（job j20261103-141413-athena4-n5e6）。
立刻對 athena4 送一個 single-GPU 的 logit_lens -> status=busy，retry_after_s=175，
why="0/8 free on athena4, need 1"。沒有做 resubmit loop。
實際佔用 job 在 ~38 秒後結束，但 retry_after_s 給的估計是 175 秒 —— **高估了約 4.6 倍**。
追查後發現 retry_after_s 看起來就是「我在 submit 時給的 est_minutes=3（180秒) 減去已經過的時間」，
是一個靜態上限，不是根據佔用中 job 的實際進度算的動態估計。GPU 空出來後，重送 single-GPU job 完成，merge 正常。

## 發現的問題
1. **BUG（E2BIG）**：`nn.submit(... args={"texts": <2000 項>, ...})` 直接內嵌 2000 筆文字時失敗：
   `ProviderError: host.compute.ssh: ssh exec failed: E2BIG: argument list too long, posix_spawn 'ssh'`。
   根因：client.py 的 `cli()` 把整個 spec（base64 編碼後測得 221348 bytes）當成單一 shell 參數傳給 ssh，
   沒有走檔案或 stdin 的路徑。**workaround**：把文字寫成 NFS 上的 JSON 檔，改用 `texts_file=` 代替
   inline `texts=`（`_hf.read_items` 本來就支援，但 skill 文件沒有提到這是大批資料必須用的路徑，也沒提到
   inline 資料量的上限）。
2. **FRICTION**：`retry_after_s` 的估計來自提交時填的 `est_minutes`，不是佔用中工作的即時進度，
   可能嚴重高估等待時間（這裡高估 4.6 倍）。

## 已用 GPU 時數
約 0.052 / 0.5 預算
