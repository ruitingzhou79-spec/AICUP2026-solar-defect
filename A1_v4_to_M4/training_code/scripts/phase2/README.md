# Phase 2 scripts (evaluator + YOLO-seg baseline)

Library: `aicup/evaluate.py` (TIoU + BERTScore), `aicup/labels.py` (cleaned GT),
`aicup/geometry.py` (quads), `aicup/preprocess.py` (image loading, IR normalisation),
`aicup/reasons.py` (cause rule). Server walkthrough (Chinese): `docs/server_howto.md`.

| step | script | where | outputs |
|---|---|---|---|
| 0 | `p2_0_evaluator_checks.py` | local (CPU) | `outputs/phase2/00_evaluator_checks/` |
| 1 | `p2_1_export_yolo.py --fold K` | server | `datasets/yolo_fold_site_fK/` (symlinks + labels + data.yaml) |
| 2 | `p2_2_train.py --data ... --name ...` | server (1 GPU) | `runs/phase2/<name>/` |
| 3 | `p2_3_predict.py --split val|test` | server | `outputs/phase2/preds/*.json` (+ `_submission.json` for test) |
| 4 | `p2_4_evaluate.py --pred ... --fold K` | server or local | `*.metrics.json`, `*.thr.json` |
| 5 | `p2_5_summarize_cv.py --name baseline` | server or local | `<name>_cv_summary.json`, `<name>_cv_thr.json` |
| 7 | `p2_7_error_analysis.py --preds-dir ... --name baseline` | local | `outputs/phase2/07_error_analysis/<name>/` |
| 8 | `p2_8_postprocess_cv.py --preds-dir ... [--variants V0,V7]` | local | `outputs/phase2/08_postprocess/<name>/cv_table_*.md` |
| 9 | `p2_9_final_pipeline_cv.py --preds-dir ...` | local | `postprocess_final.json` (test-time config), `final_pipeline_cv.json` |
| check | `p2_6_check_augment.py --data .../data.yaml` | local or server | `outputs/phase2/06_aug_check/` (labels follow augmentation?) |

`scripts/server/run_fold.sh K` chains 1-4 for one fold (val + val with IR pseudocolor round
trip, the deferred Phase 1 check); `run_all_folds.sh` loops folds and runs step 5;
`run_final.sh` trains on all data and writes the test submission with `postprocess_final.json`.
All `--limit` flags are for smoke tests only.
