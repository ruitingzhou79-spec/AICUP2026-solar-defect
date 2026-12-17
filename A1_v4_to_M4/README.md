# A1：0.6324079 → M4（public 0.7399528），一條指令

輸入**測試影像**與 A0 的 **0.6324079 提交檔**，直接輸出 M4。v4、v5、P4 三個模型都在這裡從影像重算，不讀任何事先算好的測試輸出；M1–M4 的門檻都寫在 `reproduce.py`，過程中沒有手動步驟。

## 環境

```bash
pip install scikit-learn==1.9.1 numpy scipy pandas opencv-python shapely threadpoolctl joblib
```

- 模型是 scikit-learn 1.9.1 存的 joblib／pickle，請用同一版本。
- 只用 CPU，不需要 GPU。
- 我們實測用的完整套件版本在 `env/pip_freeze_laptop_venv.txt`（Python 3.13.2、NumPy 2.5.3、SciPy 1.18.1、pandas 3.0.5、OpenCV 4.13.0、shapely 2.2.0）。

## 執行

```bash
python run_A1.py --base submission_hotspot_union_conf_0.020.json --test-root <資料集>/9_30_test_set/test --out out_A1
```

| | 檔名 |
|---|---|
| 輸入 1 | `submission_hotspot_union_conf_0.020.json`（A0 輸出，public 0.6324079，SHA-256 `5979e524…`） |
| 輸入 2 | `--test-root` 底下的 `IR/image/test_XXX.jpg`（696 張） |
| 最終輸出 | `out_A1/m4/submission_m3_rm_v0_noncompact_text_cue.json`（= M4，SHA-256 `f41b2269…`） |
| 中間檔 | `out_A1/inputs/`：v4、v5、P4 的提交檔與 v4 票數；`out_A1/features/`：影像特徵；`out_A1/m4/`：每一步的檔案與改動清單 |
| 執行紀錄 | `out_A1/run_A1_report.json`：每一步的 SHA-256、是否與當初的檔案相同、秒數、機器 |

## 已驗證（2026-12-17）

在全新資料夾從頭跑一次，五個檢查點全部逐位元相同：

| 步驟 | 內容 | 與當初的檔案 | 時間 |
|---|---|---|---|
| 1 v4 | 124 維熱影像特徵 → 5 個 HGB → 各自門檻＋重疊抑制 → ≥3/5 票 | 相同（`1c0fa8a9…`） | 165.5 秒 |
| 2 v5 | 同一組特徵 → 16 個 HGB，分 5 組各自多數決 → 組間 ≥3/5 | 相同（`9f7f50c6…`） | 29.7 秒 |
| 3 影像特徵 | 偽彩色判定、白點 DoH、近白像素、緊湊白塊 | — | 53.4 秒 |
| 4 P4 | 10 個 HGB（絕對／圖內相對特徵）＋場景混合＋亮斑排序 | 相同（`4a4aa38c…`） | 34.5 秒 |
| 5 M1–M4 | union → M1 → M2 → M3 → M4 | 每一步都相同；M4 = 上傳檔 `f41b2269…` | 6.9 秒 |
| 合計 | | | **4 分 50 秒** |

把這個資料夾打包成 zip，解壓到另一個新資料夾再跑一次，結果同樣全部相同；這次用了 5 分 34 秒，因為當時筆電同時在跑其他程式。

機器：Windows 11 筆電，Intel Core i5-1235U（10 核 12 執行緒），16 GB RAM，只用 CPU。

## 每一步的規則與門檻

| 步驟 | 規則（只動偽彩色 IR 影像的模組標籤） |
|---|---|
| union | 0.6324079、v5、P4 三份中有標 hotspot、但 v4 沒標的模組 → 加入 |
| M1 | 刪 v4 的偽彩色 hotspot 中 `doh_peak < 20000` 且 `wmax < 235` 者；加 `doh_peak ≥ 45000` 者 |
| M2 | 刪 union 加入者中 `doh_peak < 20000` 且 `wmax < 235` 者 |
| M3 | 加 `doh_peak_defect ≥ 27000` 且 v4 票數 ≥ 1 者 |
| M4 | 刪 v4 票數 = 0 的 hotspot；刪 `doh_peak < 20000`、`n235 > 0`、`ring_like = 0` 者 |
| 每步之後 | 依跨模態規則改寫 reason（`common.text_cue`），句子都是訓練集原句 |

P4 的兩個門檻（`models/p4/p4_config.json`：presence −8.7958、第二塊模組 −9.6511）是 `make_probe.py` 用**訓練集**的 out-of-fold 候選選出來的固定值，沒有用測試資料。重新計算這兩個值的程式在 `training_code/outputs/ir_hotspot/probe_rel_top1_20261112/make_probe.py`。

## 檔案

| 路徑 | 內容 |
|---|---|
| `run_A1.py` | 主程式（v4、v5、P4 推論，再呼叫下面兩支） |
| `features.py` | 從測試影像算偽彩色旗標與模組特徵 |
| `reproduce.py`、`common.py` | union → M4 的規則與 reason 改寫 |
| `aicup/` | 熱影像特徵、重疊抑制、提交格式檢查（共 7 個模組） |
| `models/v4/` | v4 的 5 個 HGB（`fold0–4.joblib`）與門檻、特徵名稱、SHA-256 |
| `models/v5/` | v5 的 16 個 HGB（`outer{o}_cal{c}.joblib`）與門檻 |
| `models/p4/` | P4 的 HGB 模型（`decode_cache.pkl`）與兩個固定門檻 |
| `expected/sha256.json` | 當初各步上傳檔的 SHA-256 |
| `env/` | 筆電的 `pip freeze` |
| `training_code/` | 訓練與前處理的原始程式（見 `回覆清單.md` 第 3 節） |
| `回覆清單.md` | 對「請隊友補的資料」逐項回覆（A0 來源、程式與權重清單、重新訓練是否相同、報告欄位） |
