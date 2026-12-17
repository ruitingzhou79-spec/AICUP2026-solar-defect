# Retrains every model of our branches (A0a, A0c) with the settings that produced the shipped weights.
# The settings are the ones recorded by Ultralytics in configs\train_runs\<run>\args.yaml.
# WARNING: exist_ok=True writes into the same folders as the shipped weights and replaces them.
# Run in a copy of this folder if the shipped weights must be kept.
#
#   powershell -ExecutionPolicy Bypass -File train_all.ps1
#
# The teammate models (A0b YOLO11m-seg, A1 HGB, A2 PVF-10) have their own training commands:
# A0b_images_to_hybrid\README.md, A1_v4_to_M4\README.md (training_code\), A2_M4_to_m7c\README.md.
param([string]$MainEnv = "ai_cup")
$ErrorActionPreference = "Stop"
# resolve the env's own python / yolo: "powershell -File" starts a new shell whose profile may activate base
$Python = (& conda run -n $MainEnv python -c "import sys; print(sys.executable)").Trim()
$Yolo = Join-Path (Split-Path -Parent $Python) "Scripts\yolo.exe"
Write-Host "python: $Python"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
function Run([string]$label, [string]$exe, [string[]]$argv) {
  Write-Host ""
  Write-Host ">>> $label"
  Write-Host "    $exe $($argv -join ' ')"
  $t = Get-Date
  & $exe @argv
  if ($LASTEXITCODE -ne 0) { throw "failed: $label" }
  Write-Host ("    done in {0:N0} s" -f ((Get-Date) - $t).TotalSeconds)
}
$common = @("imgsz=640", "batch=2", "seed=0", "deterministic=True", "workers=0", "device=0", "exist_ok=True")

# 1. data: stratified 8:2 split (seed 42) and synthetic / oversampled sets
Run "split EO" $Python @("src\labelme_to_yolo_seg.py", "--type", "EO")
Run "split IR" $Python @("src\labelme_to_yolo_seg.py", "--type", "IR")
Run "EO crack x4 oversampling" $Python @("src\build_crack_oversample_expA.py", "--data-yaml", "data\yolo\EO\data.yaml",
                                         "--factor", "4", "--output-dir", "results\EO_crack_oversample_x4")
Run "EO brightness / glare synthesis" $Python @("src\build_eo_domain_aug_dataset.py")
Run "IR pseudo-colour synthesis" $Python @("src\build_ir_pseudocolor_aug_3class.py")

# 2. A0a models: YOLO11n-seg from the COCO-pretrained yolo11n-seg.pt (downloaded by Ultralytics)
Run "EO baseline" $Yolo (@("segment", "train", "model=yolo11n-seg.pt", "data=data\yolo\EO\data.yaml", "epochs=50",
                         "project=results\EO", "name=baseline") + $common)
Run "IR baseline" $Yolo (@("segment", "train", "model=yolo11n-seg.pt", "data=data\yolo\IR\data.yaml", "epochs=50",
                         "project=results\IR", "name=baseline") + $common)
# Ultralytics 8.4 may save a relative project under runs\segment\; run_all.ps1 reads results\<EO|IR>\baseline
foreach ($m in @("EO", "IR")) {
  $src = "runs\segment\results\$m\baseline\weights\best.pt"
  if (Test-Path $src) {
    New-Item -ItemType Directory -Force -Path "results\$m\baseline\weights" | Out-Null
    Copy-Item $src "results\$m\baseline\weights\best.pt" -Force
  }
}

# 3. A0c models
Run "EO crack x4" $Yolo (@("segment", "train", "model=yolo11n-seg.pt", "data=results\EO_crack_oversample_x4\data_oversample.yaml",
                         "epochs=50", "save_period=1", "project=results\EO", "name=crack_oversample_x4") + $common)
Run "EO crack domain fine-tune" $Yolo (@("segment", "train", "model=runs\segment\results\EO\crack_oversample_x4\weights\best.pt",
    "data=results\EO_domain_aug\data.yaml", "epochs=15", "save_period=1", "optimizer=AdamW", "lr0=0.0003", "lrf=0.1",
    "cos_lr=True", "warmup_epochs=1", "close_mosaic=5", "hsv_h=0", "hsv_s=0", "hsv_v=0", "degrees=5", "translate=0.1",
    "scale=0.35", "perspective=0.0005", "mosaic=0.2", "erasing=0.4",
    "project=results\EO_domain_training", "name=crack_domain_ft_v1") + $common)
# starts from the teammate's YOLO11m-seg (results\teammate_IR\weights\last.pt = A0b base model)
Run "IR pseudo-colour fine-tune" $Yolo (@("segment", "train", "model=results\teammate_IR\weights\last.pt",
    "data=results\IR_pseudocolor_aug_3class\data.yaml", "epochs=15", "save_period=1", "optimizer=AdamW", "lr0=0.0005",
    "lrf=0.1", "cos_lr=True", "warmup_epochs=1", "close_mosaic=10", "hsv_h=0", "hsv_s=0", "hsv_v=0", "mosaic=0",
    "scale=0.5", "project=results\IR_pseudocolor_training", "name=finetune_v1_3class") + $common)

# 4. A0a reason model: Qwen2.5-VL-3B-Instruct QLoRA (r = 8)
Run "VLM data: single crops" $Python @("src\build_vlm_dataset.py")
Run "VLM data: crops" $Python @("src\create_vlm_crops.py")
Run "VLM data: EO-IR panel matching" $Python @("src\match_eo_ir_panels_v7_fast.py")
Run "VLM data: multimodal" $Python @("src\build_multimodal_vlm_dataset.py")
Run "VLM data: QLoRA format" $Python @("src\build_qlora_training_dataset.py")
Run "Qwen2.5-VL QLoRA" $Python @("src\train_qwen25vl_qlora.py")
Write-Host "training finished; now run run_all.ps1"
