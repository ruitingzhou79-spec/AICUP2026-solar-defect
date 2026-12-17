"""Summarize a completed, frozen v5 comparison; never select or deploy a model."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from aicup.ir_hotspot_crops import read_json_unique, sha256_file
from aicup.ir_hotspot_eval import assert_preserved, modality_of
from scripts.ir_hotspot.compare_pretrained import fingerprint, write_json

BASELINE = "tempered_prior_dedup"
PRIMARY = "nested_source_vote"
BAGGING = "image_cluster_bagging"
RELATIVE = "relative_thermal"
METHODS = (PRIMARY, BAGGING, RELATIVE)
NAMES = {BASELINE: "v4 平方根群組權重（參考）", PRIMARY: "內層來源校準後票選（主方案）",
         BAGGING: "影像群集隨機權重 bagging（次要）", RELATIVE: "相對特徵 HGB（次要）"}
AUDIT_CHECKS = ("source_snapshots_match", "all_five_folds", "all_partitions_outer_safe",
                "all_training_weights_independently_rebuilt", "all_model_scores_reproduced",
                "all_calibrations_independently_recomputed", "all_saved_predictions_replayed_exactly",
                "all_majority_votes_reproduced", "all_full_hotspot_rescores_match",
                "all_changed_normal_statistics_match", "all_pooled_statistics_match",
                "original_five_tempered_heads_reproduced", "all_normal_outer_fold_included",
                "relative_columns_exactly_113")
PAPERS = {
    "nested_validation": "https://link.springer.com/article/10.1186/1471-2105-7-91",
    "bagging": "https://doi.org/10.1007/BF00058655",
    "bayesian_bootstrap": "https://projecteuclid.org/journals/annals-of-statistics/volume-9/issue-1/The-Bayesian-Bootstrap/10.1214/aos/1176345338.full",
}


def local_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Artifact path leaves its directory: {relative}")
    return path


def match_tree(actual, expected, context):
    """Compare numeric sufficient statistics without tolerating missing fields."""
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"Metric schema differs: {context}")
        for key in expected:
            match_tree(actual[key], expected[key], f"{context}.{key}")
    elif isinstance(expected, (float, int)) and not isinstance(expected, bool):
        if isinstance(actual, bool) or not isinstance(actual, (float, int)) or not math.isfinite(actual):
            raise ValueError(f"Nonfinite/non-numeric metric: {context}")
        if isinstance(expected, int):
            if not isinstance(actual, int) or actual != expected:
                raise ValueError(f"Integer metric differs: {context}")
        elif not math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Metric differs: {context}: {actual} != {expected}")
    elif actual != expected:
        raise ValueError(f"Value differs: {context}")


def independent_pool(rows):
    """Pool official recall/precision masses, never the mean of fold F1."""
    per_class = {}
    for label in ("solar_panel", "hotspot", "crack"):
        parts = [row["per_class"][label] for row in rows]
        for part in parts:
            for key in ("n_gt", "n_pred"):
                if type(part[key]) is not int or part[key] < 0:
                    raise ValueError("Invalid metric count")
            if any(not math.isfinite(part[key]) or not 0 <= part[key] <= 1 for key in ("R", "P", "F1")):
                raise ValueError("Invalid metric probability")
        n_gt, n_pred = (sum(part[key] for part in parts) for key in ("n_gt", "n_pred"))
        recall = sum(part["R"] * part["n_gt"] for part in parts) / n_gt if n_gt else 0.
        precision = sum(part["P"] * part["n_pred"] for part in parts) / n_pred if n_pred else 0.
        score = 2 * recall * precision / (recall + precision) if recall + precision else 0.
        per_class[label] = {"F1": score, "R": recall, "P": precision, "n_gt": n_gt, "n_pred": n_pred}
    present = [row["F1"] for row in per_class.values() if row["n_gt"] or row["n_pred"]]
    return {"F1_TIoU": sum(present) / len(present) if present else 0.,
            **{f"TIoU_{label}": row["F1"] for label, row in per_class.items()}, "per_class": per_class}


def fold4_counts(base, prediction):
    retained = promoted = original = 0
    for key, objects in base.items():
        if modality_of(key) != "IR":
            continue
        for before, after in zip(objects, prediction[key]):
            original += before["label"] == "hotspot"
            retained += before["label"] == after["label"] == "hotspot"
            promoted += before["label"] == "solar_panel" and after["label"] == "hotspot"
    return {"original_detector_hotspots": original, "original_retained": retained,
            "original_removed": original - retained, "new_false_positives": promoted,
            "false_positives": retained + promoted}


def validate_run(args):
    # Never read partial results or fabricate missing outer folds.
    report_path = args.run / "comparison.json"
    if not report_path.is_file():
        raise FileNotFoundError("Final comparison.json is absent; incomplete runs cannot be summarized")
    report, saved = read_json_unique(report_path), read_json_unique(args.run / "config.json")
    config, identity = report["config"], report["run_fingerprint"]
    if saved != {"run_fingerprint": identity, "config": config} or fingerprint(config) != identity:
        raise ValueError("Run configuration identity differs")
    if config["protocol"]["primary"] != PRIMARY or config["protocol"]["secondary"] != [BAGGING, RELATIVE]:
        raise ValueError("Predeclared primary or methods changed")
    if set(report["pooled"]) != {BASELINE, *METHODS}:
        raise ValueError("Final method set differs")
    folds = report["folds"]
    if len(folds) != 5 or sorted(row["outer_fold"] for row in folds) != list(range(5)):
        raise ValueError("All five unique outer folds are required")
    folds = sorted(folds, key=lambda row: row["outer_fold"])
    for name, digest in config["code"].items():
        if sha256_file(local_path(args.run / "source_snapshot", name)) != digest:
            raise ValueError(f"Source snapshot differs: {name}")
        if sha256_file(local_path(ROOT, name)) != digest:
            raise ValueError(f"Current validation dependency differs from the frozen run: {name}")
    source_path = args.source / "comparison.json"
    if sha256_file(source_path) != config["source_comparison_sha256"]:
        raise ValueError("Source v4 comparison differs")
    source = read_json_unique(source_path)
    if source["run_fingerprint"] != config["source_run_fingerprint"]:
        raise ValueError("Source v4 identity differs")
    if len(source["folds"]) != 5 or {row["outer_fold"] for row in source["folds"]} != set(range(5)):
        raise ValueError("Incomplete source comparison")
    previous = {row["outer_fold"]: row for row in source["folds"]}
    if sha256_file(args.competition / "metadata.json") != config["competition_manifest_sha256"]:
        raise ValueError("Competition manifest differs")
    manifest = read_json_unique(args.competition / "metadata.json")
    if sha256_file(args.competition / "base_predictions.json") != manifest["outputs"]["base_predictions.json"]["sha256"]:
        raise ValueError("Original detector artifact differs")
    raw = read_json_unique(args.competition / "base_predictions.json")
    base = {key: [obj for obj in objects if float(obj.get("score", 1.)) >= .25] for key, objects in raw.items()}
    if assert_preserved(base, base) != report["preservation"]:
        raise ValueError("Full original geometry/EO preservation differs")
    seen, false_positives, per_fold = set(), {}, []
    for fold in folds:
        outer, directory = fold["outer_fold"], args.run / f"fold{fold['outer_fold']}"
        if read_json_unique(directory / "report.json") != fold or set(fold["methods"]) != set(METHODS):
            raise ValueError("Incomplete or inconsistent fold report")
        for name, digest in fold["artifacts"].items():
            if sha256_file(local_path(directory, name)) != digest:
                raise ValueError(f"Fold artifact differs: fold{outer}/{name}")
        old = previous[outer]["methods"][BASELINE]
        match_tree(fold["baseline"], old["metrics"], f"fold{outer}.baseline")
        old_path = args.source / f"fold{outer}" / BASELINE / "predictions.json"
        if sha256_file(old_path) != old["artifacts"]["predictions.json"]:
            raise ValueError("Source baseline predictions changed")
        baseline_predictions = read_json_unique(old_path)
        base_fold = {key: value for key, value in base.items() if key in baseline_predictions}
        if list(base_fold) != list(baseline_predictions) or seen.intersection(base_fold):
            raise ValueError("Outer image sets overlap or image order differs")
        seen.update(base_fold)
        assert_preserved(base_fold, baseline_predictions)
        expected_heads = config["nested_calibration_folds"][str(outer)]
        expected_schedule = [cal for cal in range(4) if cal != outer]
        if expected_heads != expected_schedule:
            raise ValueError("Unexpected nested head schedule")
        primary = fold["methods"][PRIMARY]
        aggregation = primary["aggregation"]
        if len(primary["heads"]) != len(expected_heads) or [h["fit"]["split"]["calibration_fold"] for h in primary["heads"]] != expected_heads:
            raise ValueError("Nested heads incomplete")
        if aggregation["head_count"] != len(expected_heads) or aggregation["required_votes"] != len(expected_heads)//2+1:
            raise ValueError("Strict majority policy differs")
        if len(fold["methods"][BAGGING]["heads"]) != 5 or len(fold["methods"][RELATIVE]["heads"]) != 1:
            raise ValueError("Secondary heads incomplete")
        record = {"outer_fold": outer, "nested_head_count": aggregation["head_count"],
                  "nested_required_votes": aggregation["required_votes"], "metrics": {BASELINE: fold["baseline"]}}
        if outer == 4:
            false_positives[BASELINE] = fold4_counts(base_fold, baseline_predictions)
        for method in METHODS:
            row = fold["methods"][method]
            if row["method"] != method or row["outer_fold"] != outer or row["run_fingerprint"] != identity:
                raise ValueError("Method identity differs")
            if read_json_unique(directory / method / "report.json") != row:
                raise ValueError("Method report differs")
            for required in (f"{method}/report.json", f"{method}/predictions.json"):
                if required not in fold["artifacts"]:
                    raise ValueError("Required artifact is unbound")
            predictions = read_json_unique(directory / method / "predictions.json")
            if assert_preserved(base_fold, predictions) != row["preservation"]:
                raise ValueError("Prediction preservation audit differs")
            if any(predictions[key][index] != base_fold[key][index] for key, index in fold["protected_objects"]):
                raise ValueError("Protected object changed")
            if sum(len(values) for values in predictions.values()) != sum(p["n_pred"] for p in row["metrics"]["per_class"].values()):
                raise ValueError("Metric object count differs")
            if row["metrics"]["per_class"]["hotspot"]["n_gt"] != fold["baseline"]["per_class"]["hotspot"]["n_gt"]:
                raise ValueError("Evaluation ground truth differs")
            record["metrics"][method] = row["metrics"]
            if outer == 4:
                false_positives[method] = fold4_counts(base_fold, predictions)
        per_fold.append(record)
    if seen != set(base):
        raise ValueError("Outer folds do not cover the full original evaluation scope")
    pooled = {method: independent_pool([row["metrics"][method] for row in per_fold]) for method in (BASELINE, *METHODS)}
    match_tree(pooled, report["pooled"], "pooled")
    match_tree(pooled[BASELINE], report["reference"], "reference")
    match_tree(pooled[BASELINE], source["pooled"][BASELINE], "v4.reference")
    for method in (BASELINE, *METHODS):
        metrics = per_fold[4]["metrics"][method]["per_class"]["hotspot"]
        if metrics["n_gt"] != 0 or metrics["n_pred"] != false_positives[method]["false_positives"]:
            raise ValueError("Fold4 is not the fully normal false-positive evaluation")
    original_fp = previous[4]["baseline"]["per_class"]["hotspot"]
    if original_fp["n_gt"] != 0 or original_fp["n_pred"] != false_positives[BASELINE]["original_detector_hotspots"]:
        raise ValueError("Original detector fold4 count differs")
    passed = pooled[PRIMARY]["TIoU_hotspot"] > pooled[BASELINE]["TIoU_hotspot"] and pooled[PRIMARY]["F1_TIoU"] >= pooled[BASELINE]["F1_TIoU"]
    expected_gate = {"method": PRIMARY, "passed": passed, "rule": config["protocol"]["gate"], "automatic_deployment": False}
    if report["gate"] != expected_gate:
        raise ValueError("Predeclared primary gate differs")
    audit = {"status": "not_yet_available", "full_model_score_replay_claimed": False}
    if args.audit.is_file():
        independent = read_json_unique(args.audit)
        if independent["run_fingerprint"] != identity or independent["comparison_sha256"] != sha256_file(report_path):
            raise ValueError("Independent audit belongs to another comparison")
        if not all(independent.get(key) is True for key in AUDIT_CHECKS) or independent.get("verified_heads") != 46:
            raise ValueError("Independent audit is incomplete")
        audit = {"status": "passed", "verified_heads": 46, "sha256": sha256_file(args.audit),
                 "checks": {key: independent[key] for key in AUDIT_CHECKS}}
    return report, pooled, per_fold, false_positives, audit


def run(args):
    report, pooled, folds, false_positives, audit = validate_run(args)
    group_path = args.audit.parent / "fold4_false_positives_by_group.json"
    grouped = None
    if group_path.is_file():
        grouped = read_json_unique(group_path)
        if grouped.get("run_fingerprint") != report["run_fingerprint"] or grouped.get("comparison_sha256") != sha256_file(args.run / "comparison.json"):
            raise ValueError("Fold4 group diagnosis is not bound to this comparison")
        if grouped["outer_fold"] != 4 or grouped["hotspot_ground_truth"] != 0 or set(grouped["methods"]) != {BASELINE, *METHODS}:
            raise ValueError("Fold4 group diagnosis scope differs")
        groups = sorted(grouped["groups"])
        if groups != sorted(next(row for row in report["folds"] if row["outer_fold"] == 4)["validation_groups"]):
            raise ValueError("Fold4 source groups differ")
        for method in (BASELINE, *METHODS):
            item = grouped["methods"][method]
            if set(item["by_group"]) != set(groups):
                raise ValueError("Incomplete per-group false-positive counts")
            for group, values in item["by_group"].items():
                if any(type(values[key]) is not int or values[key] < 0 for key in ("hotspot_false_positives", "all_candidates")):
                    raise ValueError("Invalid per-group counts")
                if values["all_candidates"] != grouped["methods"][BASELINE]["by_group"][group]["all_candidates"]:
                    raise ValueError("Per-group candidate scope changed")
            total = sum(values["hotspot_false_positives"] for values in item["by_group"].values())
            if total != item["hotspot_false_positives"] or total != false_positives[method]["false_positives"]:
                raise ValueError("Per-group counts do not equal actual fold4 predictions")
    baseline = pooled[BASELINE]
    deltas = {method: {key: pooled[method][key] - baseline[key] for key in ("TIoU_hotspot", "F1_TIoU")} for method in METHODS}
    descriptive_highest = max((BAGGING, RELATIVE), key=lambda method: pooled[method]["TIoU_hotspot"])
    summary = {"schema": 1, "run_fingerprint": report["run_fingerprint"],
               "comparison_sha256": sha256_file(args.run / "comparison.json"), "pooled": pooled,
               "delta_vs_v4": deltas, "per_fold": folds, "fold4_false_positives": false_positives,
               "primary_gate": report["gate"], "automatic_deployment": False,
               "descriptive_highest_secondary": {"method": descriptive_highest, "selection_or_deployment": False},
               "validation": {"artifact_hashes_match": True, "source_snapshots_match": True,
                              "all_five_folds": True, "saved_geometry_eo_protected_objects_preserved": True,
                              "pooled_statistics_reconstructed": True, "independent_audit": audit},
               "public_submission_context": {"source": "user-reported prior v4 submission", "hotspot_TIoU": .34473,
                                             "heads": 5, "required_votes": 3, "part_of_v5_evaluation": False},
               "limitations": report["config"]["protocol"]["limits"] + [
                   "Outer0-3 require 2/3 votes; outer4 requires 3/4, so lower fold4 FP can partly reflect stricter voting proportion",
                   "Secondary results are exploratory; the primary gate is never replaced by the highest outer score"],
               "papers": PAPERS}
    if grouped is not None:
        summary["fold4_false_positives_by_group"] = grouped
        summary["fold4_group_diagnosis_sha256"] = sha256_file(group_path)
    lines = ["# 來源校準集成：固定五折 v5", "",
             "本輪保留原面板定位、全部物件與 EO 分支；三個方法及主方案通過條件在外層結果產生前固定。以下是開發五折官方定位統計，P/R 亦為 TIoU 加權 precision/recall。", "",
             "| 方法 | TIoU_hotspot | F1_TIoU | hotspot P | hotspot R | hotspot 預測數 |",
             "|---|---:|---:|---:|---:|---:|"]
    for method in (BASELINE, *METHODS):
        metric, hot = pooled[method], pooled[method]["per_class"]["hotspot"]
        lines.append(f"| {NAMES[method]} | {metric['TIoU_hotspot']:.6f} | {metric['F1_TIoU']:.6f} | {hot['P']:.6f} | {hot['R']:.6f} | {hot['n_pred']} |")
    decision = "通過" if report["gate"]["passed"] else "未通過"
    lines += ["", f"主方案相對 v4：hotspot **{deltas[PRIMARY]['TIoU_hotspot']:+.6f}**、F1_TIoU **{deltas[PRIMARY]['F1_TIoU']:+.6f}**；**{decision}**預先固定的『hotspot 提升且 F1_TIoU 不下降』條件。沒有自動更換模型或產生提交。", "",
              "| 次要方法 | hotspot 差值 | F1_TIoU 差值 |", "|---|---:|---:|"]
    for method in (BAGGING, RELATIVE):
        lines.append(f"| {NAMES[method]} | {deltas[method]['TIoU_hotspot']:+.6f} | {deltas[method]['F1_TIoU']:+.6f} |")
    lines += ["", f"次要方法中 hotspot 較高者為「{NAMES[descriptive_highest]}」，僅描述已觀測結果；不據此外層排名替換主方案或重調門檻。", "",
              "## 逐折結果", "", "| 外層 fold | hotspot GT | 主方案頭數 | 必要票數 | v4 參考 hotspot | 主方案 hotspot | bagging hotspot | 相對特徵 hotspot |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for fold in folds:
        values = " | ".join(f"{fold['metrics'][method]['TIoU_hotspot']:.6f}" for method in (BASELINE, *METHODS))
        n_gt = fold["metrics"][BASELINE]["per_class"]["hotspot"]["n_gt"]
        lines.append(f"| {fold['outer_fold']} | {n_gt} | {fold['nested_head_count']} | {fold['nested_required_votes']} | {values} |")
    lines += ["", "outer0–3 是 2/3 票，outer4 是 3/4 票。fold4 的較低誤報可能部分來自更保守的票比例，不能全部歸因於來源泛化改善。Bagging 的五頭先平均機率再校準，相對特徵是單頭，均不適用必要票數欄。各折正例數差異大，尤其 fold1 只有 7 個 hotspot，其高分不能代表所有來源均穩定改善。", "",
              "## 全正常 fold4 誤報", "",
              f"同一批原定位物件中，原偵測器有 {false_positives[BASELINE]['original_detector_hotspots']} 個 hotspot 誤報；v4 參考剩 {false_positives[BASELINE]['false_positives']} 個。此折沒有 hotspot GT，因此下列 hotspot 預測全部是誤報。", "",
              "| 方法 | 誤報總數 | 保留原誤報 | 移除原誤報 | 原 normal 新增誤報 | 相對 v4 減少 |",
              "|---|---:|---:|---:|---:|---:|"]
    for method in (BASELINE, *METHODS):
        item = false_positives[method]
        decrease = false_positives[BASELINE]["false_positives"] - item["false_positives"]
        lines.append(f"| {NAMES[method]} | {item['false_positives']} | {item['original_retained']} | {item['original_removed']} | {item['new_false_positives']} | {decrease:+d} |")
    if grouped is not None:
        lines += ["", "| fold4 來源 | v4 誤報 | 主方案誤報 | bagging 誤報 | 相對特徵誤報 |", "|---|---:|---:|---:|---:|"]
        differences = {}
        for group in sorted(grouped["groups"]):
            values = [grouped["methods"][method]["by_group"][group]["hotspot_false_positives"] for method in (BASELINE, *METHODS)]
            differences[group] = values[0] - values[1]
            lines.append(f"| {group} | " + " | ".join(map(str, values)) + " |")
        improved = sorted((group for group, value in differences.items() if value > 0), key=lambda group: -differences[group])
        worsened = sorted(group for group, value in differences.items() if value < 0)
        def transition(group):
            before = grouped["methods"][BASELINE]["by_group"][group]["hotspot_false_positives"]
            after = grouped["methods"][PRIMARY]["by_group"][group]["hotspot_false_positives"]
            return f"{group} {before}→{after}"
        text = "來源改善並不一致。"
        if improved:
            text += f"主方案最大的誤報減少來自 {transition(improved[0])}。"
        if worsened:
            text += "但 " + "、".join(transition(group) for group in worsened) + " 反而上升。"
        text += "這是固定結果的事後診斷，沒有據此重調方案；全正常折的 3/4 票規則也較保守。"
        lines += ["", text]
    lines += ["", "## 技術與部署差異", "",
              "主方案針對每個外層 fold，輪流以其他有雙類標籤的 fold 校準，剩餘三折訓練。每頭保留 v4 的平方根群組／類別權重、HGB、原始訓練正例比例校準，先各自執行標籤 NMS，再做嚴格多數票。所有頭的訓練與校準均排除該外層；fold4 僅不能作雙類校準，仍保留於合法訓練與外層評估。內外層隔離遵循模型選擇與評估分離的原則；本專案的來源票選是自行設計，並非照搬該論文演算法。[Varma 與 Simon（2006）](" + PAPERS["nested_validation"] + ")。", "",
              "Bagging 在原 train/cal split 對每張訓練影像抽一次 Exp(1) 權重，同影像面板共享該因子，再把每個群組／類別的總權重回復原平方根質量；五個模型平均機率後另在原 inner GT 校準。它借用擾動訓練資料後集成，以及隨機權重 bootstrap 的想法；群集與分層回正規化是本專案改法，不能解讀成完整 Bayesian posterior uncertainty。[Breiman（1996）](" + PAPERS["bagging"] + ")、[Rubin（1981）](" + PAPERS["bayesian_bootstrap"] + ")。", "",
              "相對特徵消融固定移除 11 個亮度／色度統計，保留 113 個其餘形狀、殘差、對比與上下文欄位，其他設定沿用原 split。這不保證嚴格亮度或偽彩色不變性。", "",
              "先前使用者回報的 public hotspot **0.34473**，來自舊 v4 五個模型各用自己的門檻與 NMS 後做 **3/5** 票選。此處是每個 outer 都排除該 fold 的新 **3／4 頭 nested CV**；既非同一套模型評估，也非同一資料集。不能直接把本表數字減去 0.34473 當成排行榜增益。", "",
              "## 驗證與限制", "",
              "已驗證完整五折、固定方法集合、config／source snapshot／輸出 SHA、全部預測的 key／順序／幾何／EO／保護物件，以及從每類 recall／precision 充分統計量重建 pooled 結果；未直接平均五折 F1。"]
    lines += (["", "獨立稽核另通過 46 頭模型分數、訓練權重、train/cal/outer 邊界、校準、NMS／票選、保存預測與官方定位統計的重播。"] if audit["status"] == "passed" else
              ["", "獨立模型分數與官方逐物件統計重播尚未納入此摘要；上述 artifact 與 pooled 檢查不等同重新執行完整官方評估。"])
    lines += ["", "這批開發五折已反覆分析；原 detector 也曾依 validation 選 best.pt，不能視為全新未接觸 benchmark。分類器只用 GT crops 訓練與校準，candidate 僅用於自己的 outer 推論；GT 與 detector candidate 仍可能有分布差異。訓練／驗證 IR 為灰階，尚無真實偽彩色改善證據。", "",
              "本輪沒有使用 test_set 作推論、訓練、門檻選擇或評估；沒有計算 F1_TEXT 或競賽總分，也沒有自動產生或上傳提交。", ""]
    write_json(args.run / "summary.json", summary)
    temporary = args.run / "results.md.tmp"
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(args.run / "results.md")
    print(f"Verified complete summary: {args.run / 'results.md'}")
    print(f"Primary gate passed: {report['gate']['passed']}; independent audit: {audit['status']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5")
    parser.add_argument("--source", type=Path, default=ROOT / "outputs/ir_hotspot/reclassification_v4")
    parser.add_argument("--competition", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--audit", type=Path, default=ROOT / "outputs/ir_hotspot/source_ensemble_v5_audit/v5_independent_verification.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
