# 太陽能板瑕疵檢測與根因分析：最終提交檔重現程式

本資料夾從官方測試影像重現最後一次有效提交 `submission_m16a_graylow11.json`（Public 0.8967946），SHA-256 為 `6d1d18f775d7727c891f36feec5c9b46722f6a3c5a7d23a8a18f9fa8b7427fac`。

> 每一段的驗證狀態見第 7 節。

## 1. 流程總覽

| 段落 | 輸入 → 輸出 | 內容 | 程式 | 機器 |
|---|---|---|---|---|
| prep | 官方訓練集 → `data\yolo\` | LabelMe 轉 YOLO 格式；依「有無瑕疵」分層 8:2 切分，seed 42 | `src\labelme_to_yolo_seg.py` | CPU |
| A0a | 測試影像 → `submission_current_model_compact.json` | EO、IR 各一個 YOLO11n-seg（信心值 0.25）＋ Qwen2.5-VL-3B QLoRA 產生根因文字，再存成單行 JSON | `src\make_final_submission_current_model.py`、`tools\compact_json.py` | GPU |
| A0b | 測試影像＋A0a → `hybrid_hotspot_union_submission.json` | 隊友分支：YOLO11m-seg（3 類）→ 模組候選 → DINOv2 特徵 → 堆疊分類 → 與 A0a 的 hotspot 聯集 | `A0b_images_to_hybrid\run_A0b.py` | GPU（YOLO）＋CPU |
| A0c | A0b → `submission_hotspot_union_conf_0.020.json`（Public 0.6324079） | IR 色彩域判定 → 偽彩色 hotspot 升級、EO crack ×4 模型 → EO crack domain 模型 → 偽彩色 hotspot 聯集（信心值 0.02） | `src\classify_ir_true_color_v2.py`、`make_submission_final_hybrid_v1.py`、`make_submission_v2_eodomain.py`、`sweep_and_make_hotspot_union.py` | GPU |
| A1 | A0c → M4（Public 0.7399528） | v4／v5／P4 熱斑分類器（HistGradientBoosting）＋ 規則 M1–M4 | `A1_v4_to_M4\run_A1.py` | CPU |
| A2 | M4 → m7c | PVF-10 故障型態分類器（MobileNetV3-small）＋ crack 句型、環形熱斑、crack 場景傳播規則 | `A2_M4_to_m7c\run_A2.py` | CPU |
| A3 | m7c → m16a（Public 0.8967946） | crack 型態判定 → 六步後處理（crack 清理、多邊形填補、灰階最熱模組、偽彩色內部亮點、平坦 g2 還原、灰階場景與亮點） | `src\crack_types_auto.py`、`src\make_final.py` | CPU |

每一段的輸出都與當時使用的檔案比對 SHA-256（`expected\sha256.json`），結果寫在 `results\sha256_check.log`。

## 2. 資料放置

官方資料不隨本資料夾散布，請依下列結構放置（路徑相對於本資料夾）：

```
test_images.csv                 官方測試影像清單
test\EO\image\test_001.jpg …    官方測試集 EO 影像（696 張）
test\IR\image\test_001.jpg …    官方測試集 IR 影像（696 張）
data\raw\EO\images\*.jpg        官方訓練集 EO 影像
data\raw\EO\labels\*.json       官方訓練集 EO 標註（LabelMe 格式）
data\raw\IR\images\*.jpg        官方訓練集 IR 影像
data\raw\IR\labels\*.json       官方訓練集 IR 標註
```

外部資料只有 PVF-10（A2 的分類器訓練用；推論不需要），下載方式見 `A2_M4_to_m7c\README.md`。

## 3. 環境與安裝

本隊實測環境（機器 A）：Windows 11、Intel Core i5-12450H、NVIDIA GeForce RTX 2050 4 GB（驅動 555.97，CUDA 12.5）、16 GB RAM、Python 3.11.16。完整硬體與套件資訊見 `env\`。

```powershell
conda create -n ai_cup python=3.11 -y
conda activate ai_cup
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124
```

A0b、A1、A2 在另一個環境執行（`run_all.ps1` 會以 `conda run -n a1` 呼叫）：

```powershell
conda create -n a1 python=3.13.2 -y
conda activate a1
pip install -r env\requirements_A1.txt                 # numpy 2.5.3、OpenCV 4.13.0、scikit-learn 1.9.1 等
pip install -r A0b_images_to_hybrid\requirements.txt   # 再加 torch 2.14.1、ultralytics 8.4.177、transformers 5.19.0
conda activate ai_cup
```

- A0b 的 YOLO 步驟需要 CUDA 版 torch。要在本機 GPU 跑時，先依 CUDA 版本從 pytorch.org 安裝 torch 2.14.1，再裝其餘套件；PyPI 的 Windows 版 torch 只有 CPU。
- A0b 的 YOLO11m-seg 測試推論原本在 A100（torch 2.14.1+cu130）上執行。要逐位元重現，需要同型 GPU；CPU 或其他 GPU 會有 ±0.0002 的分數差異。
- 沒有同型 GPU 時，可以用 `run_all.ps1 -A0bYoloPreds <baseline_all_test_final.json>` 讀入 A100 的推論結果（SHA-256 `6dbc5f04…`），只跳過 YOLO 這一步，其餘步驟照常從影像重算。

A1 的熱影像特徵對 OpenCV、numpy 版本敏感：在 `ai_cup` 環境（OpenCV 5.0.0、numpy 2.4.6）執行時，696 張 IR 影像中有 17 張結果不同（hotspot 多 10 個、少 8 個）；改用上述版本後與上傳檔逐位元相同。

- Ultralytics 8.4.173；A1 的 joblib 模型以 scikit-learn 1.9.1 存檔。
- A0a 第一次執行時，transformers 會從 Hugging Face 下載 `Qwen/Qwen2.5-VL-3B-Instruct`（約 7.5 GB），之後以 4-bit 載入，並套用 `results\qwen25vl_qlora_r8_full\final_adapter\` 的 LoRA 權重。
- 程式中的路徑以 Windows 格式撰寫，請在 Windows 執行。

## 4. 只用已訓練權重推論（產生提交檔）

```powershell
conda activate ai_cup
cd <本資料夾>
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

- 最終輸出：`submission\submission_m16a_graylow11.json`。
- 中間檔：`results\`（各段提交檔）、`results\A1\`、`results\A2\`、`results\final_build\`（A3 每一步的檔案與 `report.json`）。
- 也可以只跑指定段落，例如 `run_all.ps1 -Stages A2,A3`。A2 的輸出資料夾已存在時會停止，重跑前請先刪除 `results\A2\`。

### 使用的權重

| 檔案 | 模型 | 用於 |
|---|---|---|
| `results\EO\baseline\weights\best.pt` | YOLO11n-seg，EO | A0a |
| `results\IR\baseline\weights\best.pt` | YOLO11n-seg，IR | A0a |
| `results\qwen25vl_qlora_r8_full\final_adapter\` | Qwen2.5-VL-3B-Instruct 的 QLoRA adapter（r = 8） | A0a |
| `results\teammate_IR\weights\last.pt`；`facebook/dinov2-small`（commit `ed25f3a3…`，第一次執行自動下載）；`A0b_images_to_hybrid\outputs\phase3\01_candidates\`（訓練集 OOF 候選與嵌入，堆疊分類器每次執行時以此重新訓練） | YOLO11m-seg 3 類、DINOv2 ViT-S/14、堆疊分類器 | A0b |
| `runs\segment\results\EO\crack_oversample_x4\weights\best.pt` | YOLO11n-seg，EO crack ×4 過採樣 | A0c |
| `runs\segment\results\EO_domain_training\crack_domain_ft_v1\weights\best.pt` | 上一個模型以亮化／眩光合成資料微調 | A0c |
| `runs\segment\results\IR_pseudocolor_training\finetune_v1_3class\weights\best.pt` | YOLO11m-seg，偽彩色 IR 微調 | A0c |
| `results\teammate_IR\weights\last.pt` | 隊友 YOLO11m-seg 3 類（偽彩色微調的起點） | 訓練 |
| `A1_v4_to_M4\models\` | v4（5 個）、v5（16 個）、P4（10 個）HistGradientBoosting | A1 |
| `A2_M4_to_m7c\models\pvf10_mobilenetv3_small.pt` | PVF-10 MobileNetV3-small | A2 |

## 5. 從訓練到產生提交檔

```powershell
powershell -ExecutionPolicy Bypass -File train_all.ps1    # 本隊 A0a、A0c 的模型與資料
# 隊友的模型：A0b_images_to_hybrid\README.md（5 折 YOLO、baseline_all）、A1_v4_to_M4\README.md、A2_M4_to_m7c\README.md
powershell -ExecutionPolicy Bypass -File run_all.ps1
```

`train_all.ps1` 依序執行：

1. 資料切分。
2. EO crack ×4 過採樣。
3. EO 亮化／眩光合成（seed 42）。
4. IR 灰階轉 INFERNO／MAGMA 偽彩色合成。
5. 五個 YOLO 模型訓練。
6. Qwen2.5-VL QLoRA 訓練：r 8、alpha 16、dropout 0.05、lr 2e-4、1 epoch、batch 1 × 累積 8、seed 42。

每個 YOLO 模型的完整設定與每個 epoch 的紀錄在 `configs\train_runs\<模型>\args.yaml` 與 `results.csv`。

**注意**：`train_all.ps1` 會覆蓋本資料夾附的權重；若要保留，請在副本中執行。

## 6. 執行時間（機器 A 實測）

| 項目 | 時間 |
|---|---|
| YOLO 推論，每個模型 696 張（不含暖機） | EO baseline 69.0 秒；EO crack domain 53.1 秒；IR 偽彩色 46.0 秒；YOLO11m-seg 1280 148.2 秒 |
| A1（CPU） | 機器 A 669 秒；隊友 i5-1235U 筆電 4 分 50 秒 |
| A0b（隊友筆電 CPU，跳過 YOLO） | 50 分 29 秒（DINOv2 約 49 分） |
| A2（隊友筆電 CPU） | 4 分 2 秒 |
| A3 | 約 1,410 秒 |
| A0a 全段（含 Qwen） | 約 30 分鐘 |
| 訓練：EO baseline／IR baseline／EO crack ×4／EO crack domain／IR 偽彩色 | 7,907／3,494／6,989／2,873／4,689 秒 |

## 7. 重現性與隨機差異

2026-12-17 在機器 A 的全新資料夾執行 `run_all.ps1 -Stages prep,A0c,A1,A2,A3`：A0c、A1、A2、A3 的每個檢查點都與當時的檔案逐位元相同，最終輸出即上傳的 m16a（`6d1d18f7…`）。A0a 另外單獨重跑驗證。A0b 由隊友另外驗證。因此除了 A0b 的 YOLO11m-seg 推論（需 A100）以外，從測試影像到 m16a 的每一步都已實際重跑並逐位元相同。

| 段落 | 驗證狀態 |
|---|---|
| A0a | 已驗證：2026-12-17 從測試影像重跑，輸出與當時檔案逐位元相同 |
| A0b | 已驗證（隊友筆電）：讀入 A100 的 YOLO 推論後，偽彩色判定、灰階 PNG、候選、DINOv2 嵌入、stack_v2（`53525116…`）與 A0a 聯集後的 hybrid（`18a3ab72…`）皆逐位元相同；YOLO 步驟需同型 GPU 才逐位元相同 |
| A0c | 已驗證：機器 A 以 `run_all.ps1` 執行，IR 色彩域表、兩個中間檔與 0.6324079 提交檔皆逐位元相同 |
| A1 | 已驗證：隊友筆電與機器 A（2026-12-17，Python 3.13.2、OpenCV 4.13.0）各自從影像重跑，四個檢查點與 M4 皆逐位元相同 |
| A2 | 隊友筆電與機器 A（`run_all.ps1`）：從 M4 與影像重算 PVF-10 類型表、環形分數與規則，m7a、m7c 皆逐位元相同；`module_table.csv` 只有不被 A3 讀取的註記欄 `pools` 不同 |
| A3 | 已驗證：機器 A 以 `run_all.ps1` 讀入 A2 的 m7c 與 `module_table.csv`，最終檔與上傳的 m16a 逐位元相同 |

- 固定 seed 重新訓練後，v4（5 個 HGB）與 v5（16 個 HGB）對測試資料的預測機率與原模型完全相同；PVF-10 分類器權重逐位元相同（隊友在 CPU 上實測）。
- YOLO 與 Qwen 的重新訓練都設了 seed 與 `deterministic=True`，但 GPU 運算不保證逐位元相同，未實測重新訓練後的差異範圍。
- 不同版本的 OpenCV／JPEG 解碼器可能讓多邊形頂點移動 1 像素；A2、A3 的程式在 SHA-256 不同時會列出內容差異（標籤、文字、最大頂點位移）。

## 8. 根因文字

最終提交檔的根因文字全部取自官方訓練標註的原句，共 13 種，不由 LLM／VLM 產生。

- crack 依模組亮度型態選句（`src\crack_types_auto.py`）。
- hotspot 依色彩域與規則選句（A2、A3）。

A0a 的 Qwen2.5-VL 文字只出現在中間檔，A2 之前已全部被取代。

## 9. 授權聲明

- 本資料夾的 Qwen2.5-VL LoRA adapter（`results\qwen25vl_qlora_r8_full\final_adapter\`）**Built with Qwen**。Qwen is licensed under the Qwen RESEARCH LICENSE AGREEMENT, Copyright (c) Alibaba Cloud. All Rights Reserved. 授權全文與 NOTICE 放在同一資料夾（`LICENSE_Qwen`、`NOTICE`），僅供非商業研究與評估使用。
- YOLO 模型以 Ultralytics（AGPL-3.0）訓練與推論；本隊以此訓練的程式碼與權重全部公開於本 repository。
- DINOv2（Apache-2.0）權重由程式執行時自 Hugging Face 下載，本資料夾不再散布。
- PVF-10 資料集（作者自訂授權：非商業研究免費使用、須引用論文）不隨本資料夾散布；本資料夾只含以其訓練的分類器權重。
