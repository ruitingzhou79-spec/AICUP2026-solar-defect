# IR 全面重分類、誤報診斷與 few-shot 比較

本輪承接 v3 全面重分類 `TIoU_hotspot=0.397061`，固定面板物件、座標、順序與全部 EO 輸出，
沿用相同五個外層 folds、每折相同三個訓練 folds 與一個 inner calibration fold。
下列方案在任何 v4 外層結果產生前固定。新產物使用 `outputs/ir_hotspot/reclassification_v4/`。

## 451 個誤報的診斷

這 451 個是原偵測器在 fold4 的 hotspot 預測；該折沒有 hotspot GT。
441/451 的 IoU≥0.5 對應到標註為正常的面板，沒有任何一個超過半數面積落在全部 GT 面板之外。
G09、G12 合計 340/451。274 個與另一個保留候選 IoU≥0.5，其中 253 個的重疊對象標為 normal。
這反映正常板分類及跨類候選重疊問題，不能概括為背景定位失敗。

v3 全面重分類已降級其中 410 個，保留 41 個，但另新增 172 個誤報，總共仍有 213 個。
同一個 v3 模型／門檻直接用 GT 正常板裁圖也有 213/4921 誤報；202 個可配對的候選誤報中，
170 個對應 GT crop 亦超過門檻。候選裁圖落差確實存在，但不是這批誤報的唯一或主要解釋。

其 inner calibration 使用 G04：hotspot 比例 8.38%，門檻為 0.023804，已容許 93/2362=3.94%
正常板誤報；fold4 的 GT-normal 誤報率 4.33% 與此工作點接近。真正部署來源的瑕疵比例未知，
不能把校準集 F1 最大值當作跨來源的穩定門檻。

原圖可見平滑亮度梯度、邊緣亮帶、板內小亮點、大面積亮區及部分跨兩板輪廓。
這些是影像外觀描述，不能由 JPEG 斷定反光、電性故障或標註遺漏。
完整逐候選數據與圖例見[451 個誤報稽核](../outputs/ir_hotspot/reclassification_v4_audit/README.md)。

## 固定比較方案

1. **主方案 `v3_prior_dedup`**：保留 v3 模型，門檻改以原始訓練 GT 比例設定 F1 代價，
   再將重複的 hotspot 決策降回正常。只改類別；不刪物件、不移動輪廓。
2. **校準消融 `v3_prior_only`**：同一模型、相同分數與新門檻，不抑制重複 hotspot，
   用於分離門檻與標籤後處理的效果。
3. **來源平衡 `tempered_prior_dedup`**：相同 HGB 與 124 維特徵，改用平方根 group/class 權重，
   配合相同新校準與標籤抑制。
4. **少樣本 `simpleshot_prior_dedup`**：Frozen MobileNet 與 thermal 特徵融合，建立兩類原型；
   配合相同 inner calibration 和標籤抑制。
5. **少樣本 `episodic_proto_prior_dedup`**：在訓練群組內做跨群組 episodic prototype 訓練，
   配合相同 inner calibration 和標籤抑制。

不依外層結果改動這份候選清單、模型參數或門檻選擇方式，也不自動替換提交。

## 訓練比例與重複標籤處理

`pi=(訓練正例數+1)/(訓練總數+2)` 只使用三個 training folds 的原始唯一 GT 計數，
不使用加權或擴增後的比例，也不使用 calibration／outer 的瑕疵比例。
Inner calibration 提供每個候選門檻的 TPR、FPR；用 pi 推算加權 precision／F1 並取最大值，
平手依序取較高 precision、較高門檻。這是成本敏感的門檻規則，不是機率校準，
也不能假定訓練比例等於未知測試比例；來源與瑕疵型態差異仍可能破壞 TPR/FPR 的可移植性。

標籤抑制只比較已判為 hotspot 的 IR 候選；按分類概率、原偵測分數、原索引排序，
IoU 嚴格大於 0.5 才將較弱判定降回 normal。Protected／無效物件保持原判斷。
輸出仍保留所有原物件，因此沒有把定位刪除或幾何修正的效果混入比較。

平方根 group/class 權重令每類總權重為 N/2，類別內每個已觀察群組的總權重正比於樣本數平方根。
它減輕 G02 大量重複來源的支配，又避免嚴格群組等權使僅七個 G01 正例占一半正例權重。
這是資料不平衡處理，不是 few-shot 演算法。

## Few-shot 方法如何使用

[SimpleShot](https://arxiv.org/html/1911.04623v1) 使用中心化與 L2-normalized features 進行近鄰／原型分類。
本輪 MobileNet 的中心只由 training 計算；thermal 的均值／標準差同樣只在 training 擬合，
裁切標準化值至 ±10 後各 block 做 L2，兩個 block 固定等權融合為 700 維。
各類原型為所有合法 training supports 的均值；依平方歐氏距離及固定 temperature=0.1 輸出分數。
Thermal block 的融合是本專案延伸，不能聲稱完全重現論文。

[Prototypical Networks](https://papers.nips.cc/paper/6996-prototypical-networks-for-few-shot-learning.pdf)
用 support 建原型、query 損失學習 embedding。本輪在 frozen 特徵上訓練無 bias 的 700→64 linear
projection，輸出 L2 normalization；固定 AdamW lr=0.001、weight_decay=0.01、400 steps。
每個 episode 為兩類、每類五個 support；hotspot query 取不同 training group，
query normal 同時涵蓋對應來源與其他正常群組。Support/query 不共享 ID 或原始影像，
query loss 的兩類總權重相同。Cal／outer 不參與 episodes、normalization、原型或早停。

特徵從原圖重新以 v3 共用的 64×128 minAreaRect／polygon mask 抽取，板外 RGB 用面板內中位數填入，
再經本地 ImageNet MobileNetV3-small 取 576 維。沒有重用舊的 GT／候選裁法不一致的 32×64 cache。
外部資料沒有混入本輪，避免缺少可對應鄰板 context 與異常語義差異。

這是把 few-shot 方法移植到少量正例的跨群組二分類。外層評估仍是全部既有競賽五折，
不是標準固定 5-way 5-shot benchmark；最終原型使用全部合法訓練樣本，不刻意丟掉現有標註。
Few-shot 能改善有限標註的利用方式，不能創造從未觀察過的瑕疵型態資訊。

## 執行與結果

```powershell
.venv/Scripts/python.exe scripts/ir_hotspot/extract_fewshot_embeddings.py
.venv/Scripts/python.exe scripts/ir_hotspot/compare_reclassification.py
.venv/Scripts/python.exe scripts/ir_hotspot/summarize_reclassification.py
```

完整五折已完成，以下由各折充分統計量合併計算，並非平均五個 F1。

| 方案 | TIoU_hotspot | F1_TIoU | 全正常 fold4 誤報 |
|---|---:|---:|---:|
| 固定原偵測器 | 0.244652 | 0.614232 | 451 |
| v3 全面重新分類 | 0.397061 | 0.664210 | 213 |
| v4 預定主方案：訓練比例校準＋重複標籤抑制 | 0.418256 | 0.671323 | 171 |
| 校準消融：不抑制重複標籤 | 0.408529 | 0.668089 | 182 |
| 平方根來源／類別權重＋校準／標籤抑制 | **0.456081** | **0.684160** | **75** |
| SimpleShot 原型＋校準／標籤抑制 | 0.023095 | 0.532748 | 417 |
| Episodic ProtoNet＋校準／標籤抑制 | 0.070806 | 0.549158 | 1,558 |

預定主方案相對 v3 提升 0.021195，預設改善條件通過。次要的來源權重方案在本輪開發結果最高，
相對 v3 提升 0.059020（14.9%）；fold4 誤報減少 64.8%，75 個中只有 13 個保留自原始 451 個，
另有 62 個由正常候選新增。改善主要是 precision 從 0.338868 升至 0.450458，
但 recall 從 0.479385 降至 0.461846，而且不是每一折都提升。可將它作為後續開發候選，
不能把「比較多種方案後的最佳結果」當成獨立、全新驗證；沒有依外層結果改寫預定主方案。

### Few-shot 未改善的原因與界線

這兩種具體設定沒有解決目前的跨來源問題。訓練 GT 的 AP 約為 0.92–0.99994，
但 calibration／outer 的分數分布與排序常明顯惡化。例如 fold0 的 episodic 模型，
calibration hotspot 分數中位數約 0.99734，outer 則為 0.00487；門檻為 0.88035，
因此 outer 的 216 個 GT hotspot 全部未通過。Fold1 的 SimpleShot 正常板誤報率
從 calibration 的 8.71% 升至 outer 的 83.81%，造成大量誤報。

因此不能只把原因歸於「正例數不夠」或只調低門檻；特徵跨來源的可辨識性及門檻可移植性都要改善。
單一原型對多種瑕疵外觀的表達能力、通用預訓練特徵與 IR 的差異，是合理的後續假設，
但本次沒有單獨證明哪個因素占主因。這些負面結果只適用於本輪兩個設定，不代表所有 few-shot 方法無效。
來源權重方案的改善屬於不平衡處理，不能算作 few-shot 演算法的成功。

十個 few-shot 模型的 training-only 正規化、最終原型均獨立重算一致，
2,000 個 episodes 的 support／query ID、原圖與正例來源邊界均重播通過；
沒有發現由 calibration／outer 洩漏到這些訓練步驟的問題。
具體分數與逐折診斷見 [few-shot 診斷](../outputs/ir_hotspot/reclassification_v4/fewshot_fixed_diagnosis.json)，
資料使用檢查見 [訓練來源稽核](../outputs/ir_hotspot/reclassification_v4/fewshot_training_provenance_audit.json)。

### 驗證與產物

全部 25 組方法／fold 的模型分數、門檻、標籤抑制、保存預測與 TIoU 已獨立重算通過。
面板物件數量、順序、輪廓及全部 EO 輸出完全一致；crack TIoU 保持 0.746290。
主方案、來源權重及 episodic 方案的實際原圖推論，也與保存的候選分數推論完全一致。
上述比較階段未改動隊友的定位／EO 模型，也未使用 test_set 評分。

結果與逐折表見 [完整比較](../outputs/ir_hotspot/reclassification_v4/results.md)，
獨立驗證見 [驗證紀錄](../outputs/ir_hotspot/reclassification_v4_audit/v4_independent_verification.json)。

這仍是已反覆分析的開發五折，原定位器曾使用 validation 選 best.pt；
GT-side 校準沒有 outer-safe inner detector 候選，不能稱直接對候選 TIoU 最佳化。
不得以此宣稱排行榜或真實偽彩色 IR 必然提升。

## test_set 提交（2026-11-11）

依使用者選定的來源權重方案，已產生
[submission_ir_hotspot_tempered_5fold.json](../outputs/ir_hotspot/test_tempered_v4_20261111/submission_ir_hotspot_tempered_5fold.json)。
由使用者自行上傳，本機程式不連線提交。

基底直接取自 `others/AI_CUP_best_submission_0.6324079.zip` 內
`core/submission/submission_hotspot_union_conf_0.020.json`，SHA256 為
`5979e524836398b7775edfd6431d551227ef6c2d7eb3d3f9347235ee00b44ee1`。
它是原排行榜 0.6324079／TIoU_hotspot 0.20699 的確切提交；不是早期 41 個 crack 的 hybrid 版本。

五個已保存的 `tempered_prior_dedup` 模型各用自己的 inner calibration 門檻
（約 0.0352245、0.0206249、0.102984、0.00297161、0.220529），各自完成原 label-only NMS，
再讓每個原面板至少取得 3/5 票才判定 hotspot。沒有平均不同尺度的原始機率、重新訓練、
選擇單折勝者，或根據測試集的預測數量調門檻。五折模型多數決是本次部署規則；
0.456081 是前述逐折來源方法的開發分數，不能宣稱這個新集成也已取得同樣驗證分數。

| 檢查項目 | 結果 |
|---|---:|
| 影像 | 1,392／1,392 |
| 原物件與輪廓 | 全部 63,417 個保留 |
| EO crack | 39 個，全部 EO 欄位原樣保留 |
| IR hotspot | 402 → 711 |
| IR 改標 | 541 個 normal→hotspot；232 個 hotspot→normal |
| 灰階 IR hotspot | 148 → 124（496 張） |
| 偽彩色 IR hotspot | 254 → 587（200 張） |
| 官方 author-kit_1012 格式檢查 | 通過，6.14 MB |

全部 27,150 個 IR 面板都成功抽取特徵。保留 hotspot 的原 reason 不變，
新 hotspot 使用既有固定說明模板，降為正常者 reason 設為 null。
偽彩色仍使用原 thermal recipe 的 RGB→灰階強度特徵，沒有新增逆色盤或專屬門檻；
上述數量是推論統計，不是正確率或實際排行榜改善的證據。

重現命令（輸出目錄必須不存在）：

```powershell
.venv/Scripts/python.exe -X utf8 scripts/ir_hotspot/make_test_submission.py --out outputs/ir_hotspot/test_tempered_v4_reproduction
```

產物目錄另存模型與原圖 hash、原始基底快照、124 維特徵、逐折分數、NMS 決策、票數、改標清單及官方格式檢查紀錄。

## 使用者回報的實際提交結果

使用者提供 2026-11-11 19:21:25 的評分截圖，回報上述提交得到：

| 指標 | 隊友原提交 | 來源權重五模型提交 |
|---|---:|---:|
| 總分 | 0.6324079 | 0.6791148 |
| F1_TEXT | 0.61288 | 0.66167 |
| F1_TIoU | 0.64077 | 0.68658 |
| TIoU_hotspot | 0.20699 | 0.34473 |
| TIoU_crack | 0.79542 | 0.79542 |
| TIoU_solar_panel | 0.91990 | 0.91959 |

截圖顯示排名 105/214。hotspot 提升 0.13774，約相對提升 66.5%；crack 保持不變。
這支持繼續研究此方向，但一次 public leaderboard 改善不能證明每項組件皆有幫助。
截圖檔名被截短，與本地 JSON 的關聯依使用者在此對話的回報，並非由平台讀回完整檔案驗證。
[評分紀錄與原圖](../outputs/ir_hotspot/test_tempered_v4_20261111/leaderboard_result_20261111.json)。

## v5：來源差異與校準穩定性

以下三個候選在本輪任何外層結果產生前固定。參考分數為 v4 tempered 的
TIoU_hotspot=0.456081、F1_TIoU=0.684160，仍使用相同五個 outer folds、候選定位與 EO。

1. **主方案：內層來源校準投票 `nested_source_vote`。** 對 outer k，逐一用其他含兩類的 fold c
   校準，只用非 k／c 的三折訓練同一 HGB。每頭各自使用原訓練比例門檻與標籤 NMS，再嚴格多數決。
   outer0–3 各三頭需兩票，outer4 四頭需三票；2:2 為正常。無正例 fold4 只不作校準集，
   仍在合法 training pool 及完整 outer 評估。不能把目前五個既有 outer 模型直接混合評估，
   因為其中模型訓練時看過被評估的 fold；本方案每頭都重新依 outer 邊界訓練。
2. **次要方案：影像群組重加權集成 `image_cluster_bagging`。** 保留原三折訓練／一折校準。
   每個訓練影像抽一個 Exp(1) 因子，同圖面板共享，再將每個 group/class 權重總量還原到原先的
   平方根來源權重。固定訓練五頭，先平均機率，再以同一 inner calibration 重新選門檻。
   這是借用隨機重加權與 bagging 思路的工程方法，不是有效樣本數或後驗不確定性的估計。
3. **次要方案：相對特徵消融 `relative_thermal`。** 保留原 split、HGB、來源權重，
   固定刪除 mean、median、q95、q99、std、mad、iqr、p99_minus_median、saturation、
   dark_fraction、chroma，共 11 欄，保留其餘 113 欄。用來檢查對絕對亮度／色彩依賴的影響，
   並不宣稱剩餘特徵完全不受曝光或色盤影響。

原圖、面板、來源均不能跨 train／cal／outer；門檻 prior 仍來自唯一、未加權 training GT。
外層結果只用於報告，不再依結果改成員、票數、特徵或模型參數。這一輪不讀 test_set，
不生成新的提交，也不將先前 public 結果當作個別測試影像的標籤。

技術依據：

- [Bommes 等：PV IR 的 supervised contrastive learning 與跨電站評估](https://arxiv.org/abs/2112.02922)
  明確研究不同電站間的 domain shift，支持把來源泛化列為問題；本輪並未重現它的 ResNet／contrastive 方法。
- [Breiman：Bagging Predictors](https://doi.org/10.1007/BF00058655) 討論聚合重抽訓練集所得的預測器。
  [Rubin：The Bayesian Bootstrap](https://people.eecs.berkeley.edu/~jordan/sail/readings/rubin.pdf)
  與 [Owen、Eckles 的相關資料重加權研究](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-6/issue-3/Bootstrapping-data-arrays-of-arbitrary-order/10.1214/12-AOAS547.pdf)
  提供隨機正權重的依據。本專案按原圖共享乘數再固定來源／類別質量，屬於具體改編。

後續尚待實驗的兩個方向：對官方完整 frame 做 palette／JPEG／tone augmentation 後重算真實鄰板 context；
或僅用外部單板資料訓練 local-only heat-score，將其分數作主分類器的輔助特徵。
`train_add` 沒有完整鄰板資訊，不能直接填零當作同圖比較；外部 hotspot 語義也不能直接等同競賽類別。
固定色盤逆映射不列優先，因為既有 Phase1 合成實驗已有未知色盤不穩定的跡象；
[FLIR 的 AGC 說明](https://oem.flir.com/en-ca/learn/thermal-integration-made-easy/agc--tuning-with-boson--boson/)
亦說明顯示影像經過訊號壓縮及映射，反查 LUT 不等於恢復真實溫度。

執行方式：

```powershell
.venv/Scripts/python.exe -X utf8 scripts/ir_hotspot/compare_source_ensemble.py
```

本輪輸出位於 `outputs/ir_hotspot/source_ensemble_v5/`，保留各頭模型、切分、權重、分數、門檻、票數及來源快照。

### v5 完成結果與採用判斷

| 相同五折開發驗證 | TIoU_hotspot | F1_TIoU | 全正常 fold4 誤報 |
|---|---:|---:|---:|
| v4 來源權重基準 | 0.456081 | 0.684160 | 75 |
| **多組來源校準投票（預定主方案）** | **0.571271** | **0.722956** | **49** |
| 影像群組重加權集成 | 0.502382 | 0.699633 | 55 |
| 刪除 11 個絕對亮度／色彩特徵 | 0.259618 | 0.618331 | 56 |

主方案 TIoU_hotspot 增加 0.115190（相對 +25.3%），F1_TIoU 增加 0.038797，
通過事先設定的改善條件。Hotspot 的官方加權 precision 由 0.450458 升至 0.659369，
recall 由 0.461846 升至 0.503940；總 hotspot 預測由 470 降至 349。
這支持優先保留多組校準／來源投票的方向，並保留現有完整 124 維特徵。
影像重加權可列為另一個改善候選，本輪未額外測試兩者組合，不能假定改善可相加。

仍有明確限制：主方案 fold2 由 0.793753 降至 0.747618；fold1 的 0.778273 只對應 7 個 GT hotspot。
Fold4 誤報從 75 降到 49，主要來自 G12 的 57→16，G06／G08／G09／G11 的誤報反而增加。
該折使用 3/4 票，其他折是 2/3，較保守票數比例也可能影響誤報下降。
不能把結果說成每個來源都更好，或歸因於單一校準組件。

46 個模型的資料邊界、權重、三組分數、門檻、NMS、票數，及 15 組完整預測與官方指標均獨立重算通過。
全部面板位置與 EO 輸出保持一致，五折 crack TIoU 仍為 0.746290。
[完整結果](../outputs/ir_hotspot/source_ensemble_v5/results.md)、
[獨立驗證](../outputs/ir_hotspot/source_ensemble_v5_audit/v5_independent_verification.json)、
[各來源誤報](../outputs/ir_hotspot/source_ensemble_v5_audit/fold4_false_positives_by_group.json)。

v5 研究比較階段沒有產生或提交新的 test_set JSON。已確認的 public hotspot 分數是使用者回報的 v4 提交 0.34473；
v5 的 0.571271 是本地開發五折，不能直接與 public 分數相減或換算成預期排行榜成績。

## v5 test_set 提交檔（2026-11-11）

依後續使用者要求，已產生
[submission_ir_hotspot_source_vote_v5.json](../outputs/ir_hotspot/test_source_vote_v5_20261111/submission_ir_hotspot_source_vote_v5.json)，
由使用者自行提交。沒有上傳或取得新版排行榜分數。

部署保留全部 16 個已驗證的校準分支與原始門檻。各 head 先做原 label-only NMS，
outer0–3 各用 2/3、outer4 用 3/4 得到五組判定，再由五組等權 3/5 決定最終分類。
未改為 16 頭直接總票決，未平均不同尺度的機率，也未根據 test 預測數量重新調門檻。
第二層投票是固定部署集成方式；0.571271 仍只對應前述每個 outer 自己 bundle 的本地驗證。

基底仍為隊友 0.6324079 提交的確切 ZIP member，面板與 EO 與前次 0.6791148 提交亦完全一致。
重用已獨立驗證的 124 維 test 特徵，並重新核對特徵／程式／原始基底／696 張 IR 原圖 hash、
欄位及候選順序；沒有重新訓練或讀取 test 標籤。

| 檢查項目 | 結果 |
|---|---:|
| 影像 | 1,392／1,392 |
| 全部物件與幾何 | 63,417 個，全部保留 |
| EO | 36,267 個物件，含 39 個 crack，所有欄位原樣保留 |
| IR hotspot | 前次 711 → 本次 644 |
| 相較前次 IR 改標 | 55 個 normal→hotspot；122 個 hotspot→normal |
| 灰階／偽彩色 hotspot | 109／535 |
| 官方格式檢查 | 通過，6,431,595 bytes |

16 個模型分數、各頭 NMS、五組內層投票及最終 3/5 投票已獨立重播一致；
696 張原圖來源已核對，另重抽 9 張原圖、474 個面板的特徵，逐位元一致。
理由文字只依最終分類相對原基底更新，保留標籤者保留原 reason。
[完整獨立驗證](../outputs/ir_hotspot/test_source_vote_v5_audit_20261111/scores_votes_independent_verification.json)。

提交檔 SHA256：`9f7f50c6e9fa5e51ce395cc499172546c43ca2ade7f055e767fb677b3cd7fbdb`。
上述預測數量不代表準確率；實際結果應與上一版 public TIoU_hotspot=0.34473 比較。

重現命令（使用新的輸出目錄）：

```powershell
.venv/Scripts/python.exe -X utf8 scripts/ir_hotspot/make_source_vote_submission.py --out outputs/ir_hotspot/test_source_vote_v5_reproduction
```
