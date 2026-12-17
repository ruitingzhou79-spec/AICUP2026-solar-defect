# 伺服器操作說明（Phase 2 baseline）

適用環境：4 張 A100 80GB，只用 1 張；有 conda、可連外網；個人空間約 35GB。

## 0. 本機打包（Windows）

在專案根目錄執行：

```
.venv\Scripts\python scripts\server\pack_for_upload.py --with-data
```

會產生兩個檔案：

- `upload/aicup_code.zip`：程式，加上 CV 分組和 Phase 1 轉換好的測試 IR，約 70MB。之後程式有修改，只需要重新打包這個。
- `upload/aicup_data.zip`：原始比賽資料，約 1GB，只需要上傳一次。

## 1. 上傳並解壓（MobaXterm）

用 MobaXterm 左側的 SFTP 面板，把兩個 zip 拖到伺服器上的工作目錄，例如 `~/aicup/`。然後：

```bash
cd ~/aicup
unzip -q aicup_data.zip
unzip -qo aicup_code.zip      # -o：覆蓋舊版程式
```

解壓後的目錄結構必須和本機相同，也就是 `~/aicup/train_set/9_16_train_set/train/...`、`~/aicup/aicup/`、`~/aicup/scripts/`。

## 2. 建立 conda 環境（只做一次，約 10 分鐘，約佔 6–8GB）

```bash
cd ~/aicup
bash scripts/server/setup_env.sh          # 建立名為 aicup 的環境
conda activate aicup
```

最後一行輸出要看到 `cuda True gpus 4`。

## 3. 選一張空閒的 GPU

```bash
nvidia-smi
```

找記憶體使用量接近 0 的那張（目前是 1 或 3）。以下用 `CUDA_VISIBLE_DEVICES=1` 為例，程式內部看到的就只有這一張。

## 4. 冒煙測試（約 15 分鐘）：只訓練 1 個 epoch，確認整條流程在 GPU 上能跑完

```bash
CUDA_VISIBLE_DEVICES=1 NAME=smoke EPOCHS=1 bash scripts/server/run_fold.sh 0
```

結尾出現 `done fold 0` 就代表成功。分數會很低，這是正常的。第一次執行時會下載 `yolo11m-seg.pt`（約 50MB）和 `bert-base-chinese`（約 400MB）。

## 5. 正式跑 fold 0（約 2 小時）

```bash
CUDA_VISIBLE_DEVICES=1 nohup bash scripts/server/run_all_folds.sh 0 > logs/baseline_cv_f0.log 2>&1 &
tail -f logs/baseline_f0.log            # 看進度，Ctrl+C 只會停止 tail，不會中斷訓練
```

跑完後把結果打包下載（見第 7 步）給我看。確認訓練狀況正常後，再接著跑其他 fold。

## 6. 其他 fold（約 8 小時，依序執行）

```bash
CUDA_VISIBLE_DEVICES=1 nohup bash scripts/server/run_all_folds.sh 1 2 3 4 > logs/baseline_cv_f1-4.log 2>&1 &
```

全部跑完後再彙整一次：

```bash
python scripts/phase2/p2_5_summarize_cv.py --name baseline
```

## 7. 把結果帶回本機

```bash
cd ~/aicup
zip -r phase2_results.zip outputs/phase2 logs runs/phase2/*/results.csv runs/phase2/*/*.png runs/phase2/*/args.yaml
```

用 MobaXterm 下載 `phase2_results.zip`，放到本機專案根目錄後告訴我。權重檔（`runs/phase2/*/weights/*.pt`）先留在伺服器上，不用下載。

## 空間估計

| 項目 | 大小 |
|---|---|
| conda 環境 | 約 6–8GB |
| 原始資料 + 程式 | 約 1.1GB |
| `datasets/`（用 symlink，不複製圖片） | < 10MB |
| 每個 fold 的訓練輸出（權重和圖） | 約 100–150MB |
| Hugging Face 和 Ultralytics 的快取 | 約 0.5GB |

合計約 10GB，在 35GB 配額內。

## 8. 最終模型和第一份提交檔（CV 完成之後）

先上傳新版的 `aicup_code.zip` 並解壓（`unzip -qo aicup_code.zip`）。CV 已經跑完，所以覆蓋腳本是安全的。然後在 tmux 裡執行：

```bash
cd <伺服器上的專案資料夾> && conda activate aicup
CUDA_VISIBLE_DEVICES=1 bash scripts/server/run_final.sh 2>&1 | tee logs/baseline_final.log
```

這個腳本會：

1. 用全部 1,046 組訓練資料訓練，設定和 CV 相同（100 個 epoch，不做逐 epoch 驗證），約 1.5 小時；
2. 用最後一個 epoch 的權重推論 696 組測試影像；
3. 套用 CV 選出的後處理（`postprocess_final.json`）；
4. 產生 `outputs/phase2/preds/baseline_all_test_submission.json`，並跑 `make_submission.py --check`。

完成後把這兩個檔案帶回本機：`outputs/phase2/preds/baseline_all_test_submission.json` 和 `baseline_all_test_final.json`（後者含分數，用來檢查）。**不要直接上傳到比賽平台**，送出前我會先檢查並和你確認。

## 9. 官方分組 CV（2026-10-23 起）

官方的 evaluation kit 和 `train_groups.csv` 公布後，CV 改成「整個官方群留出」。目的是讓 CV 反映測試集「全新拍攝場次」的情況：

| fold | 官方群 | 影像數 | 內容 |
|---|---|---|---|
| 0 | G04 | 305 | C1 crack、H1/H4 hotspot |
| 1 | G01 | 288 | C2 表層 crack |
| 2 | G02 | 197 | H2 遠景小熱點 |
| 3 | G03 + G10 + G07 | 153 | H3 條狀發熱、少量 C2 |
| 4 | G11 + G12 + G09 + G05 + G08 + G06 | 103 | 沒有異常 |

先上傳新版的 `aicup_code.zip` 並解壓。fold 的分組已經寫在 `train_pair_groups.csv` 的 `fold_group` 欄。然後在 tmux 裡執行（約 6–7 小時）：

```bash
cd <伺服器上的專案資料夾> && conda activate aicup
CUDA_VISIBLE_DEVICES=1 NAME=ogcv FOLD_COL=fold_group bash scripts/server/run_all_folds.sh 0 1 2 3 4 2>&1 | tee logs/ogcv_cv.log
```

- 設定和 baseline 相同（YOLO11m-seg、1280、100 個 epoch），只有切法不同。
- 評估結果的 `*.metrics.json` 裡新增 `official` 欄位，是用官方算法算出的分數。文字分數用的是本地代用的參考描述，只能當參考。
- 預設不跑 IR round-trip 驗證（`RT=0`），要跑的話加上 `RT=1`。

完成後打包帶回本機：

```bash
mkdir -p logs_clean && for f in logs/ogcv*.log; do grep -vE '(^|[^0-9])[0-9]{1,2}% ' "$f" > "logs_clean/$(basename "$f")"; done
zip -r ogcv_results.zip outputs/phase2/preds/ogcv_* logs_clean/ogcv* runs/phase2/ogcv_*/results.csv runs/phase2/ogcv_*/*.png runs/phase2/ogcv_*/args.yaml
```
