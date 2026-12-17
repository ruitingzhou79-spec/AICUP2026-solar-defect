# A2：M4（public 0.7399528）→ m7c，一條指令

輸入 **A1 輸出的 M4** 與**測試影像**，直接輸出 m7c，並產生 A3 要讀的 `module_table.csv`。

- PVF-10 類型表和環形分數都從影像重算，不讀事先算好的表。
- 規則門檻都寫在程式裡，沒有手動步驟。

## 環境

- **Python 3.13.2**，套件版本固定在 `requirements.txt`。這些是驗證時實際載入的版本，例如 torch 2.14.1（CPU 版）、OpenCV 4.13.0。
- 只用 CPU。

```bash
pip install -r requirements.txt
```

## 執行

```bash
python run_A2.py --m4 out_A1/m4/submission_m3_rm_v0_noncompact_text_cue.json --image-root <資料集>/9_30_test_set --out out_A2
```

- `--m4`：A1 的輸出，SHA-256 `f41b2269…`。不是這個檔會直接停止。
- `--image-root`：底下要有 `test/IR/image` 與 `test/EO/image`（注意：比 A1 的 `--test-root` 高一層）。

| 輸出 | 路徑 |
|---|---|
| **m7c（最終檔）** | `out_A2/chain/crack/submission_m7c_crack_scene_plus2.json` |
| m7a | `out_A2/chain/crack/submission_m7a_crack_scene.json` |
| A3 要讀的表 | `out_A2/scores/module_table.csv` |
| PVF-10 類型表 | `out_A2/pvf10/test_types.csv` |
| 環形分數 | `out_A2/scores/test_ring_score.csv` |
| 中間各步（m4_text、m5a、m5b、m6a） | `out_A2/chain/` |
| 執行紀錄（SHA-256 比對、秒數、機器） | `out_A2/run_A2_report.json` |

## 步驟

| 步驟 | 內容 | 程式 |
|---|---|---|
| 1 | 每張 IR 影像的偽彩色判定（非黑像素的通道差平均 > 12；與 A1 `features.py` 同一個函式） | `run_A2.py` |
| 2 | PVF-10 分類器（MobileNetV3-small，4 向翻轉 TTA）對偽彩色影像的每個模組算 10 類機率 | `scripts/pvf10/train_pvf10_types.py --model` |
| 3 | 每個模組的環形分數 | `scripts/hotspot/ring_score.py` |
| 4 | M4 → crack 句子 → m5a → m5b（P(break) ≥ 0.3 加、< 0.1 刪）→ m6a（右緣環形）→ m7a／m7c（同場景 crack 傳播＋貼合遮罩） | `scripts/handoff/reproduce_chain.py` |
| 5 | A3 用的模組表 | `scripts/handoff/module_table.py --best m7a` |

### `--base` 與 `--domains` 的說明

原本的 `train_pvf10_types.py` 有兩個預設路徑：

- **`--base datasets/tile_cls/index/base_submission.json`**：就是 **M4 本身**，SHA-256 `f41b2269…` 完全相同。這裡直接傳入 A1 輸出的 M4。
- **`--domains outputs/tile_cls/server_final_20261115/set2/test_scores.csv`**：
  - 這是 tile_cls（ConvNeXt）在伺服器上的輸出，但 PVF-10 只用它的 `domain` 欄位，決定哪些影像算偽彩色。
  - 那份表的 `pseudo` 影像共 200 張，與 A1 `features.py` 判定的偽彩色影像**完全是同一組 200 張**。
  - 所以這裡改用步驟 1 從影像算的判定，**不需要 tile_cls 模型**。
  - 結果的 `test_types.csv` 與原檔逐位元相同。

## 已驗證（2026-12-17）

把資料夾複製到全新目錄，從 A1 輸出的 M4 與測試影像跑一次：

| 檔案 | 與交接包裡的檔案 |
|---|---|
| `test_types.csv` | 相同（`4ad87b67…`） |
| `test_ring_score.csv` | 相同（`a2ec6280…`） |
| m4_text、m5a、m5b、m6a | 每一個都相同 |
| m7a | 相同（`ebd11003…`） |
| **m7c** | **相同（`0e56af19…`）** |
| `module_table.csv` | 16,305 列、20 欄中 **19 欄完全相同**；只有 `pools` 欄不同（見下） |

時間：4 分 2 秒，其中 PVF-10 約 2 分、crack 傳播約 2 分。機器：Intel Core i5-1235U 筆電，只用 CPU。

### `module_table.csv` 的 `pools` 欄

這一欄只是**註記**：記錄每個模組曾經出現在哪些早期 probe 提交檔裡（例如 v4、union、M1–M3）。它不是任何模型的分數。

- `module_table.py` 只有在找得到那 8 個舊 probe 檔時才會填這一欄。
- 交接包裡那份表是在我們原專案資料夾產生的，所以有 1,827 列填了值。
- 新資料夾沒有那些舊檔，這一欄是空的；其他 19 欄完全相同。

**請確認 A3 的 `make_final.py` 是否讀 `pools` 欄。** 如果沒有，用這份表跑 A3 得到的 m16a 應該不變，建議直接跑一次比對 m16a 的 SHA-256。

## 檔案

| 路徑 | 內容 |
|---|---|
| `run_A2.py` | 主程式 |
| `scripts/` | 交接包（2026-11-16）裡的同一批程式。改動只有兩處：`reproduce_chain.py` 改成由參數接收 M4、類型表、環形表；relabel 步驟改用重算的類型表 |
| `models/pvf10_mobilenetv3_small.pt` | PVF-10 分類器權重。SHA-256 `51ba046e…`，與交接包裡 `reproduce_chain.py` 讀的是同一個檔；固定 seed 重新訓練也得到逐位元相同的權重 |
| `aicup/`、`configs/`、`external/` | 共用模組、crack 句子設定、官方格式檢查程式 |
| `expected/` | 交接包裡的原始檔與 SHA-256，**只用來比對，從不當輸入讀取** |

PVF-10 的訓練程式就是同一支 `scripts/pvf10/train_pvf10_types.py`：不加 `--model` 是訓練，需要 `PVF-10.zip` 與 torchvision 的 ImageNet 權重，指令與設定見 A1 包的 `回覆清單.md`。
