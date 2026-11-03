# S8：vLLM generate_batch 測試

## 設置
`generate_batch(model="qwen3.5-0.8b", backend="vllm", items=<16 題短數學題+答案>, n=2, max_new_tokens=256,
enable_thinking=False, extract="boxed", grade=True, parallel="single")`。

athena4 當時 0/8 free（被另一個非我的 job 佔滿），改在空閒的 athena5 上跑。

## 結果：FAILED
job j20261103-142524-athena5-bhms：`state=failed`, `exit_code=1`, `wall_s=25.0`（vLLM 引擎初始化失敗）。

worker_0.log 顯示模型權重正常載入完成（"Loading weights took 0.22 seconds" / "Model loading took 1.43 GiB
memory"），一路到 "Using LBNHC KV cache layout" 都正常，接著主進程直接送 SIGTERM 給 EngineCore，
**worker log 裡沒有看到 EngineCore 真正死掉的原因**，只看到最終那行：

```
RuntimeError: Engine core initialization failed. See root cause above. Failed core proc(s): {}
```

`Failed core proc(s): {}` 是空字典，代表連 nnlab/vLLM 自己都沒抓到是哪個 core process、用什麼理由死的。
log 裡還有一堆無害的 WARNING（FlashInfer cubin 未安裝、`layers.N.linear_attn.norm.weight` dtype
float32->bfloat16 的警告），這些看起來都不是致命原因，真正的崩潰原因沒有被記錄下來。

依任務指示沒有嘗試修環境；這確認了案頭給的提示——「vLLM venv 今天修過很多次，可能還是會失敗」——
在這次測試中成立，是一個有效的發現。

## 已用 GPU 時數
約 0.007 / 0.3 預算（失敗於初始化階段，未進入真正生成）。
