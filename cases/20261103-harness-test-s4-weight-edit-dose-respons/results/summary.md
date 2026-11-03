# S4：因果編輯 dose-response 測試（GPT-2, head 5.5）

## 設置
- 基準（未編輯）induction_heads：head(5,5) 分數 0.9382（全模型最高），控制組頭選 head(5,4)，基準分數僅 3.5e-7（幾乎不具 induction 功能）。
- weight_edit：對 `transformer.h.5.attn.c_proj.weight` 的 64 個輸入欄（head 5.5 對應欄 320:384）分別乘上
  factor = 1.0 / 0.5 / 0.0；控制組對 head 5.4 對應欄（256:320）乘 0.0。
- manifest.json 確認編輯確實發生：factor=1.0 時 sha256 不變（no-op）；factor=0.5/0.0 與控制組 sha256 改變，
  changed_entries=49152（=768×64，整欄 zero-out 時）、rel_delta=0.268，符合預期。
- 每個編輯模型都用 induction_heads（single GPU, 64 seq, seed 固定）重新量測。

## 關鍵發現：量測工具本身造成「無 dose-response」的假象
head(5,5) 自己的 induction 分數在 f=1.0 / 0.5 / 0.0 和控制組底下**完全相同到小數點後15位**
（0.9392746090888977）—— 不是因為編輯沒生效，而是因為 induction_heads 量的是 attention pattern
（softmax(QK^T) 的 o.attentions），跟我們編輯的 c_proj（OV 輸出投影）在架構上完全獨立：
c_proj 決定這個 head「寫」什麼進殘差流，不影響這個 head 自己「看」哪裡。
所以在同一層同一個 head 上，用這個讀出工具量不到任何劑量反應，這跟 bug 無關，是量測工具跟因果
操作不匹配造成的限制——任務腳本沒有提醒這一點，值得記錄成方法論/文件缺口。

把每個編輯模型跟同樣用 bfloat16 存檔的 f=1.0（no-op）版本比較後，downstream（第 6-11 層）確實看得到
乾淨的 dose-response：
| 比較 | 第0-5層 max|diff| | 第6-11層 max|diff| |
|---|---|---|
| f=0.5 vs f=1.0 | 0.0000 | 0.0388 |
| f=0.0 vs f=1.0 | 0.0000 | 0.0695 |
| 控制(h5.4, f=0.0) vs f=1.0 | 0.0000 | 0.0098 |

- 第0-5層完全不變（0.0000），正確反映 QK pattern 在編輯點之前/當層不受 OV 編輯影響。
- 第6-11層隨編輯強度單調變大（0.5x消融 < 完全消融），是真正的因果 dose-response，但位置在下游層，不在 head 5.5 自己身上。
- 控制組（消融一個本來就幾乎沒有 induction 功能的頭）對下游的擾動明顯小於消融真正的 induction head 5.5，
  顯示效果大小跟被消融的頭有多重要有關，是合理的特異性控制。

## PASS/FAIL
harness 工具鏈（weight_edit + induction_heads + edit_dir 串接）本身運作正確（**PASS**）；
但本測試案例選的讀出指標（同層 QK 分數）無法偵測同層的 OV 編輯，這是測試設計上的限制，不是 harness 的 bug。

## 已用 GPU 時數
約 4 個 weight_edit（各 1 GPU, 數秒）+ 4 個 induction_heads（各 1 GPU, ~30秒含模型載入），總計遠低於 0.5 預算。
