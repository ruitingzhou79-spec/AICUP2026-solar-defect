# A0b：測試影像 → stack_v2 → hybrid_hotspot_union，一條指令

輸入**測試影像**與隊友的 **`submission_current_model_compact.json`**，依序跑原本的 phase 0–3 程式，輸出：

- `stack_v2_submission.json`（`53525116…`）
- `hybrid_hotspot_union_submission.json`（`18a3ab72…`）

每一步的輸出都會和當初的檔案比對。

## 環境

- **Python 3.13.2**，套件版本固定在 `requirements.txt`。這些是驗證時實際載入的版本。
- **scikit-learn 一定要 1.9.1**：stack_v2 執行時會重新訓練 scikit-learn 模型，版本不同結果可能不同。
- **YOLO 那一步要用 GPU**：先依 CUDA 版本從 pytorch.org 安裝 torch／torchvision，再裝其餘套件。原本的測試推論是在 A100 上，用 torch 2.14.1+cu130、Python 3.11.17。
- **DINOv2 權重**：第一次執行會從 Hugging Face 下載（約 90 MB），需要網路。版本已用 commit 固定。

```bash
pip install -r requirements.txt
```

## 執行

```bash
python run_A0b.py --test-root <資料集>/9_30_test_set/test --reference submission_current_model_compact.json --device 0 --out out_A0b
```

| 參數 | 說明 |
|---|---|
| `--test-root` | 底下要有 `IR/image/*.jpg` 與 `EO/image/*.jpg` |
| `--weights` | 預設讀 `models/baseline_all_last.pt`。**請先把 0.6324079 包裡的 `core/models/teammate_base_3class/last.pt` 複製過去並改成這個名字**（SHA-256 `1512fc60…`，45.3 MB；程式會檢查） |
| `--reference` | 隊友模型的提交檔（SHA-256 `8dfe0849…`），隊長會另外提供 |
| `--device` | `0` 是第一張 GPU；`cpu` 也能跑，但很慢，而且 YOLO 輸出不一定與 GPU 逐位元相同 |
| `--yolo-preds` | 選用。直接用現成的 `baseline_all_test_final.json`，跳過 YOLO 那一步（沒有 GPU 時用來檢查後面幾步） |
| `--from-stack` | 選用。只跑步驟 7：拿現成的 `stack_v2_submission.json` 與 `--reference` 做聯集，幾秒鐘。例：`python run_A0b.py --test-root <…>/test --from-stack out_A0b/stack/stack_v2_submission.json --reference submission_current_model_compact.json --out out_A0b_union` |

**執行位置**：程式會把中間檔寫進本資料夾的 `outputs/phase0/07_testset/` 與 `derived/ir_gray/`（原程式讀這兩個固定路徑），其他輸出都寫在 `--out`。

| 輸出 | 路徑 |
|---|---|
| YOLO 測試預測（含分數） | `out_A0b/preds/baseline_all_test_final.json` |
| 測試候選 | `out_A0b/cands/baseline_all_test_final.pkl` |
| DINOv2 embedding | `out_A0b/cands/baseline_all_test_final_emb_EO.npz`、`…_emb_EO_rest.npz` |
| **stack_v2** | `out_A0b/stack/stack_v2_submission.json` |
| **hybrid** | `out_A0b/union/hybrid_hotspot_union_submission.json` |
| 執行紀錄 | `out_A0b/run_A0b_report.json`（每個輸出的 SHA-256、是否與原檔相同、秒數、機器） |

## 步驟

| 步驟 | 內容 | 原程式 |
|---|---|---|
| 1 | 每張測試 IR 的偽彩色判定（通道差平均 > 12） | `p0_7_testset.py` 的同一段計算與輸出格式 |
| 2 | 測試 IR 轉單通道 PNG（偽彩色用 CIE L* 反推，灰階原樣） | `p1_2_convert_test.py` 的轉換迴圈（省略它對訓練集的診斷統計） |
| 3 | YOLO11m-seg `baseline_all` 推論＋CV 選出的後處理（`postprocess_final.json`） | `scripts/phase2/p2_3_predict.py --split test --imgsz 1280` |
| 4 | 測試候選與特徵 | `scripts/phase3/p3_1_build_candidates.py --split test` |
| 5 | EO 候選的 DINOv2-small embedding，短邊 ≥ 60 px | `scripts/phase3/p3_2_embed.py --min-short 60` |
| 6 | stack_v2：裂痕分類器＋熱斑堆疊 | `scripts/phase3/p3_8_make_submission_stack.py --name stack_v2 --crack-min-short 120` |
| 7 | 與隊友提交檔做 hotspot 聯集 | `scripts/phase3/p3_9_teammate_fusion.py --hotspot-mode union` |

步驟 5 補充：

- 原本是分兩批跑的。第一批是全部灰階影像，加上用 seed 20261010 抽出的 40 張偽彩色影像；第二批是其餘影像。
- 這裡照同樣的分批重跑，所以兩個 `.npz` 的內容順序和原檔一樣。

步驟 7 的參數：panel_iou 0.5、panel_coverage 0.8、hotspot_union_iou 0.1、seed 20261010。

## 已驗證（2026-12-17，筆電 CPU）

在全新資料夾用 `--yolo-preds`，也就是當初 A100 產生的 `baseline_all_test_final.json`（`6dbc5f04…`）跑步驟 1、2、4、5、6：

| 檔案 | 結果 |
|---|---|
| `test_ir_pseudocolor.csv` | 與 phase 0 原檔相同 |
| `derived/ir_gray` 696 張 PNG | 全部相同 |
| `baseline_all_test_final.pkl`（63,449 個候選） | 相同 |
| `…_emb_EO.npz`（11,323 個）、`…_emb_EO_rest.npz`（17,258 個） | 索引與 768 維向量**逐位元相同** |
| **`stack_v2_submission.json`** | **相同（`53525116…`）** |

時間與機器：

- 用最終版 zip 在全新資料夾跑：共 48 分 33 秒（Python 計時 2,913 秒），其中 DINOv2 embedding 47 分、stack_v2 12 秒。報告在 `out_A0b/run_A0b_report.json`，每個輸出都記了 SHA-256。
- 機器：Intel Core i5-1235U 筆電，只用 CPU。
- 若在 GPU 機器上跑，YOLO 與 DINOv2 都會快很多。

**沒有在這裡驗證的兩步**：

- **步驟 3（YOLO）要用 GPU 才能逐位元相同。**
  - 我們在筆電 CPU 上用 3 張影像試跑：指令可以正常執行，物件數與類別都相同，但分數有 ±0.0002 的差異，部分多邊形的頂點與物件順序也不同。
  - 所以要逐位元重現，請在 A100（或同型 GPU）上用 `--device 0` 跑，比對 `baseline_all_test_final.json` 是否為 `6dbc5f045d9d1fd0…`。
  - 用 CPU 跑完整個 A0b 時，stack_v2 是否仍相同，我們沒有測。
- **步驟 7**：我們這邊已經沒有 `submission_current_model_compact.json`。拿到後加 `--reference` 即可，會比對輸出是否為 `18a3ab72…`。

## 訓練端產物（步驟 6 讀的，已附）

| 檔案 | 產生指令 | 來源 |
|---|---|---|
| `outputs/phase3/01_candidates/baseline_oof.pkl` | `python scripts/phase3/p3_1_build_candidates.py --split oof --preds-dir server_results/phase2_baseline/outputs/phase2/preds --name baseline` | 5 折 YOLO（`fold_site`）對各自驗證折的預測：`server_results/phase2_baseline/…/baseline_f{0-4}_val.json`（已附） |
| `outputs/phase3/01_candidates/ogcv_oof.pkl` | `python scripts/phase3/p3_1_build_candidates.py --split oof --preds-dir server_results/ogcv/outputs/phase2/preds --name ogcv --fold-col fold_group` | 5 折 YOLO（官方 `fold_group`）的驗證預測：`server_results/ogcv/…/ogcv_f{0-4}_val.json`（已附） |
| `outputs/phase3/01_candidates/baseline_oof_emb_EO.npz` | `python scripts/phase3/p3_2_embed.py --cands outputs/phase3/01_candidates/baseline_oof.pkl --modality EO` | — |
| `outputs/phase3/01_candidates/baseline_oof_emb_EO_60_120.npz` | `python scripts/phase3/p3_2_embed.py --cands outputs/phase3/01_candidates/baseline_oof.pkl --modality EO --min-short 60 --max-short 120 --tag _60_120` | — |

這兩組 5 折預測是在 A100 上產生的，每折一次：

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/server/run_all_folds.sh 0 1 2 3 4
CUDA_VISIBLE_DEVICES=0 NAME=ogcv FOLD_COL=fold_group bash scripts/server/run_all_folds.sh 0 1 2 3 4
```

- 每折各自執行 `p2_1` 匯出、`p2_2` 訓練（1280、100 epoch、seed 20261010），再用 `best.pt` 跑 `p2_3 --split val`。
- 這 10 個權重在伺服器的 `runs/phase2/baseline_f{0-4}/weights/best.pt` 與 `runs/phase2/ogcv_f{0-4}/weights/best.pt`。
- **權重不在這個包裡，要從伺服器上傳到雲端再附連結**：每個約 45 MB（`baseline_all` 的 `last.pt` 是 45.3 MB），10 個約 450 MB。

## DINOv2 權重

- **模型**：Hugging Face `facebook/dinov2-small`，ViT-S/14。
  - 固定在 commit `ed25f3a31f01632728cabb09d1542f84ab7b0056`（2023-09-06）。
  - 由 `transformers` 5.19.0 的 `AutoModel.from_pretrained` 自動下載。
- **授權**：
  - 模型卡標示 Apache-2.0。
  - 官方 GitHub `facebookresearch/dinov2` 的 README 寫明程式與模型權重以 Apache License 2.0 釋出。
  - 例外的是 Cell-DINO、XRay-DINO，與本隊無關。
- **論文**：Oquab et al., "DINOv2: Learning Robust Visual Features without Supervision", arXiv:2304.07193, 2023。
- 以上請隊員親自打開頁面核對。

## 檔案

| 路徑 | 內容 |
|---|---|
| `run_A0b.py` | 主程式 |
| `models/` | 放 YOLO11m-seg `baseline_all` 權重的位置（檔案本身在 0.6324079 包裡，這裡沒有重複附上；訓練程式與指令見 A1 包的 `training_code/`） |
| `scripts/phase2`、`scripts/phase3`、`scripts/phase0/p0_5_reasons.py` | 原程式。改動只有三處：`aicup/data.py` 的測試影像路徑改成可由環境變數 `AICUP_TEST_ROOT` 指定；`p3_2_embed.py` 加 `--revision` 固定 DINOv2 版本；`p2_3_predict.py` 在 Windows 上印格式檢查結果時不因編碼而報錯 |
| `scripts/server/` | 伺服器上的訓練腳本（5 折與 `baseline_all`） |
| `outputs/phase2/08_postprocess/baseline/postprocess_final.json` | YOLO 後處理設定（CV 選出） |
| `outputs/phase3/01_candidates/` | 訓練端 OOF 候選與 embedding |
| `server_results/…/*_val.json` | 10 個 5 折 YOLO 的驗證預測 |
| `derived/submission/test_images.csv`、`external/evaluation_kit/`、`train_set/9_16_train_set/make_submission.py` | 主辦單位的格式檢查程式與測試影像清單 |
| `expected/sha256.json` | 當初各步檔案的 SHA-256，只用來比對 |
