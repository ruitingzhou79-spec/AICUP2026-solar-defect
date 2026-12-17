# Inference with the trained weights: test images -> submission_m16a_graylow11.json (the last valid upload).
# Every intermediate file is compared with the SHA-256 of the file that was used at the time
# (expected\sha256.json and each teammate package's expected\); verdicts go to results\sha256_check.log.
#
#   powershell -ExecutionPolicy Bypass -File run_all.ps1                         # all stages
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -Stages A2,A3           # chosen stages only
#   powershell -ExecutionPolicy Bypass -File run_all.ps1 -A0bYoloPreds <file>    # A0b without its GPU YOLO step
#
# Two Python environments (README.md, section 3):
#   ai_cup : Python 3.11, CUDA torch  -> prep, A0a, A0c, A3   (-MainEnv)
#   a1     : Python 3.13.2            -> A0b, A1, A2   (-PyEnv; results depend on numpy / OpenCV versions)
param(
  [string[]]$Stages = @("prep", "A0a", "A0b", "A0c", "A1", "A2", "A3"),
  [string]$MainEnv = "ai_cup",
  [string]$PyEnv = "a1",
  [string]$A0bDevice = "0",
  [string]$A0bYoloPreds = ""
)
$ErrorActionPreference = "Stop"
# "powershell -File" passes "A2,A3" as one string: split it here
$Stages = @($Stages | ForEach-Object { $_ -split "," } | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
$known = @("prep", "A0a", "A0b", "A0c", "A1", "A2", "A3")
foreach ($s in $Stages) { if ($known -notcontains $s) { throw "unknown stage: $s (use $($known -join ', '))" } }
Write-Host ("stages: " + ($Stages -join ", "))
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
function Want([string]$s) { return ($Stages -contains $s) }
function Done([datetime]$t) { Write-Host ("    done in {0:N0} s" -f ((Get-Date) - $t).TotalSeconds) }
# every step names its conda env explicitly: "powershell -File" starts a new shell whose profile may activate base
function Run([string]$label, [string[]]$argv) {
  Write-Host ""; Write-Host ">>> $label   (conda env $MainEnv)"; Write-Host "    python $($argv -join ' ')"
  $t = Get-Date; & conda run -n $MainEnv --no-capture-output python @argv
  if ($LASTEXITCODE -ne 0) { throw "stage failed: $label" }
  Done $t
}
function Run313([string]$label, [string[]]$argv) {
  Write-Host ""; Write-Host ">>> $label   (conda env $PyEnv)"; Write-Host "    python $($argv -join ' ')"
  $t = Get-Date; & conda run -n $PyEnv --no-capture-output python @argv
  if ($LASTEXITCODE -ne 0) { throw "stage failed: $label" }
  Done $t
}
function Check([string]$path, [string]$key) { & conda run -n $MainEnv --no-capture-output python tools\sha256_check.py $path $key }

foreach ($p in @("test\EO\image", "test\IR\image", "test_images.csv")) {
  if (-not (Test-Path $p)) { throw "missing $p : put the official data in place first (README.md, section 2)" }
}
New-Item -ItemType Directory -Force -Path results | Out-Null
$t0 = Get-Date

if (Want "prep") {
  # stratified 8:2 split of the official training set (seed 42); used by the IR colour classifier in A0c
  Run "prep: split EO" @("src\labelme_to_yolo_seg.py", "--type", "EO")
  Run "prep: split IR" @("src\labelme_to_yolo_seg.py", "--type", "IR")
}

if (Want "A0a") {
  # EO / IR baseline YOLO11n-seg + Qwen2.5-VL-3B LoRA reasons (GPU, about 30 min on an RTX 2050)
  Run "A0a: current model" @("src\make_final_submission_current_model.py", "--output", "results\submission_current_model.json")
  Run "A0a: one-line JSON" @("tools\compact_json.py", "results\submission_current_model.json", "results\submission_current_model_compact.json")
  Check "results\submission_current_model_compact.json" "submission_current_model_compact.json"
}

if (Want "A0b") {
  # teammate: YOLO11m-seg (3 classes) -> candidates -> DINOv2 -> stacking (stack_v2) -> union with A0a
  $a = @("A0b_images_to_hybrid\run_A0b.py", "--test-root", "test", "--weights", "results\teammate_IR\weights\last.pt",
         "--reference", "results\submission_current_model_compact.json", "--device", $A0bDevice, "--out", "results\A0b")
  if ($A0bYoloPreds -ne "") { $a += @("--yolo-preds", $A0bYoloPreds) }
  Run313 "A0b: images -> stack_v2 -> hybrid" $a
  Copy-Item "results\A0b\union\hybrid_hotspot_union_submission.json" "results\hybrid_hotspot_union_submission.json" -Force
  Check "results\A0b\stack\stack_v2_submission.json" "stack_v2_submission.json"
  Check "results\hybrid_hotspot_union_submission.json" "hybrid_hotspot_union_submission.json"
}

if (Want "A0c") {
  Run "A0c: IR colour domain" @("src\classify_ir_true_color_v2.py")
  Check "results\ir_color_classifier\ir_color_classification.csv" "ir_color_classification.csv"
  Run "A0c: hybrid v1" @("src\make_submission_final_hybrid_v1.py", "--base-json", "results\hybrid_hotspot_union_submission.json",
                         "--output", "results\submission_final_hybrid_v1.json")
  Check "results\submission_final_hybrid_v1.json" "submission_final_hybrid_v1.json"
  Run "A0c: EO crack domain model" @("src\make_submission_v2_eodomain.py")
  Check "results\submission_final_hybrid_v2_eodomain.json" "submission_final_hybrid_v2_eodomain.json"
  Run "A0c: pseudo-colour hotspot union" @("src\sweep_and_make_hotspot_union.py", "--write-conf", "0.02",
                                            "--output", "results\submission_hotspot_union_conf_0.020.json")
  Check "results\submission_hotspot_union_conf_0.020.json" "submission_hotspot_union_conf_0.020.json"
}

if (Want "A1") {
  # teammate: v4 / v5 / P4 HistGradientBoosting + rules M1-M4 (CPU)
  Run313 "A1: 0.6324079 -> M4" @("A1_v4_to_M4\run_A1.py", "--base", "results\submission_hotspot_union_conf_0.020.json",
                                 "--test-root", "test", "--out", "results\A1")
  Check "results\A1\m4\submission_m3_rm_v0_noncompact_text_cue.json" "M4"
}

if (Want "A2") {
  # teammate: PVF-10 fault types + ring scores from the images, rules -> m7a / m7c, module table for A3 (CPU)
  Run313 "A2: M4 -> m7c" @("A2_M4_to_m7c\run_A2.py", "--m4", "results\A1\m4\submission_m3_rm_v0_noncompact_text_cue.json",
                           "--image-root", ".", "--out", "results\A2")
  New-Item -ItemType Directory -Force -Path "results\A2\submissions" | Out-Null
  Copy-Item "results\A2\chain\crack\submission_m7c_crack_scene_plus2.json" "results\A2\submissions\" -Force
  Check "results\A2\submissions\submission_m7c_crack_scene_plus2.json" "submission_m7c_crack_scene_plus2.json"
}

if (Want "A3") {
  # reads results\A2\submissions\ (m7c) and results\A2\scores\module_table.csv
  Run "A3: crack module type" @("src\crack_types_auto.py", "--root", ".",
                                "--submission", "results\A2\submissions\submission_m7c_crack_scene_plus2.json",
                                "--out", "results\final_build\crack_types_auto.json")
  Run "A3: m7c -> m16a" @("src\make_final.py", "--root", ".", "--handoff", "results\A2",
                          "--crack-types", "results\final_build\crack_types_auto.json")
  Check "results\final_build\final.json" "submission_m16a_graylow11.json"
  New-Item -ItemType Directory -Force -Path submission | Out-Null
  Copy-Item "results\final_build\final.json" "submission\submission_m16a_graylow11.json" -Force
  Write-Host ""; Write-Host "final submission: submission\submission_m16a_graylow11.json"
}

Write-Host ("total {0:N0} s; verdicts in results\sha256_check.log" -f ((Get-Date) - $t0).TotalSeconds)
