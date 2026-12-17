# IR hotspot：面板內局部對比與鄰板特徵

本輪以改善 `TIoU_hotspot` 為目標，參考[文獻整理](ir_hotspot_literature.md)，
保留相同五折、固定 confidence=0.25 的面板定位結果及完整 EO 分支。
模型與兩種決策政策在讀取本輪外層結果前固定。

## 五折合併結果

| 方法 | TIoU_hotspot | F1_TIoU |
|---|---:|---:|
| 固定原偵測器 | 0.244652 | 0.614232 |
| 前輪 ImageNet 特徵＋官方／外部聯合分類頭 | 0.084610 | 0.553184 |
| 本輪主方案：保留原 hotspot，保守補檢 | **0.294939** | **0.631041** |
| 本輪次要診斷：全面重新分類 | 0.397061 | 0.664210 |

主方案 hotspot TIoU 增加 0.050287，約相對增加 20.6%；總共新增 60 個 hotspot 判定，
沒有降級原有 hotspot。這不是 60 個全部正確：無 hotspot GT 的 fold4 新增了 7 個誤報。
主方案的 TIoU 加權 recall 從 0.282799 到 0.359530，precision 從 0.215573 到 0.250021。
正常板 TIoU 為 0.851894，EO crack 為 0.746290。

獨立配對診斷顯示，60 個新增判定中，42 個與 hotspot GT 的 IoU≥0.5、18 個與正常板配對；
其中 37 個 hotspot 原先未被 baseline 涵蓋。這不是 42 個新增獨立 TP，也不能直接替代官方 TIoU。
更大的瓶頸是 fold4：原偵測器已有 451 個 hotspot 誤報，主方案刻意保留它們後再新增 7 個，
該折共 458 個誤報。後續應驗證如何安全移除既有誤報，而不只繼續增加候選。

全面重判是預先列出的次要實驗，不因其外層分數較高就自動切換主要政策或提交。
它提供下一輪獨立驗證的候選方向；本輪沒有替換隊友提交，也沒有重訓 final 全資料模型。

完整逐折門檻、補檢數與保留檢查見
[結果報告](../outputs/ir_hotspot/thermal_v3/results.md)及
[機器可讀結果](../outputs/ir_hotspot/thermal_v3/comparison.json)。

## 實際改動

1. **一致裁圖與有效區域。** 從原 JPEG 取樣，GT 和多點預測輪廓一律使用最小外接矩形變換至
   64×128，再套用實際 polygon mask；內縮一個標準化像素。不是原圖解析度的逐像素處理，
   也不宣稱放大能恢復小面板細節。板外像素不進入統計或加權局部背景估計。
2. **局部與鄰板訊號並用。** 124 維特徵包括 P99−median、MAD/IQR、亮區比例與連通形狀、
   多尺度 Gaussian residual／white top-hat、條帶變化，以及同圖／四個鄰板的相對差值。
   保留原亮度資訊，避免獨立正規化把整片偏熱訊號消除。影像強度不是校準溫度。
3. **淺層分類模型。** HistGradientBoosting，150 輪、最多 7 葉、最少葉樣本 40、L2=10，
   class_weight=balanced；本輪只用官方訓練資料。沒有用新外部資料混合效果解釋這次提升。
4. **決策政策。** 主方案原 hotspot 全保留。原 normal 只有在內層 GT 校準達到
   FPR≤0.001、至少一個 TP 的門檻下才升級；否則停用補檢。此限制只在校準資料上成立，
   不是外層誤報保證。次要方案使用精確內層 GT F1 門檻全面重判。

這同時改變裁圖、特徵、分類器與決策政策，是完整流程實驗，不能把改善單獨歸因於某一篇論文。
局部亮區只提供分類證據；輸出的 polygon 始終是原本整片面板。

## 驗證與重現

新增 7 個特徵測試、8 個比較流程測試、4 個整合介面測試，均已通過。
實際 fold0 模型亦在 held-out `train_0001` 的完整 IR 圖與 EO 配對圖重跑：10 個 IR、4 個 EO，
包含一次真實升級，輸出與快取特徵推論逐項一致，未用 test_set。
證據：[整合檢查](../outputs/ir_hotspot/thermal_v3/adapter_smoke/comparison_check.json)。

五個已存模型的校準／候選分數、獨立門檻重播、主方案逐物件輸出與主／次方案的官方 TIoU
也均經獨立重算通過；次要預測另存 `fold*/predictions_secondary_diagnostic.json`，沒有改寫主方案。
見[主方案獨立驗證](../outputs/ir_hotspot/thermal_v3_data_audit/comparison_independent_verification.json)、
[次要方案獨立驗證](../outputs/ir_hotspot/thermal_v3_data_audit/secondary_independent_verification.json)。

```powershell
.venv/Scripts/python.exe scripts/ir_hotspot/extract_thermal.py --workers 4
.venv/Scripts/python.exe scripts/ir_hotspot/compare_thermal.py
.venv/Scripts/python.exe scripts/ir_hotspot/summarize_thermal.py
```

- `aicup/ir_thermal_features.py`：共用特徵函式。
- `datasets/ir_hotspot_thermal/v1/`：26,692 個 GT、28,886 個 confidence≥0.25 候選的有效特徵，
  保留舊 NPZ 的 row ID 與排除 mask，並附來源／程式雜湊。
- `outputs/ir_hotspot/thermal_v3/fold*/`：模型、校準分數、候選分數及主方案輸出。
- `scripts/ir_hotspot/apply_thermal_classifier.py`：主方案整合介面，僅寫入新的輸出資料夾。
  `--model-dir` 指定 fold 目錄，`--base` 為既有預測 JSON，`--image-root` 指向包含 `IR/image` 的目錄。
  fold 模型用於重現與驗證，不等於 final 全資料模型。

## 解讀範圍

這是已反覆使用的開發五折，固定 detector 的 best.pt 也曾用 validation 選權重；
不能當作全新獨立測試或排行榜分數提升。
其他 fold 的 OOF detector 可能用過目前 outer 資料，因此分類頭和門檻都只用互斥的
GT 訓練／校準群組，沒有拿其他 fold 的 OOF 候選來擬合。尚缺 outer-safe inner detector
預測，門檻不是直接以 candidate TIoU 校準。

官方訓練 IR 全為灰階；本輪尚未驗證真實橘紅色 IR 的泛化。
同一影像的 GT 與候選面板集合、輪廓品質仍可能不同；一致的特徵函式無法消除所有落差。
沒有計算 F1_TEXT 或總競賽分數，也沒有改動 EO 分支、面板定位權重或隊友提交。
