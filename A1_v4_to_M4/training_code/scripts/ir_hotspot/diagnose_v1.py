"""Post-hoc diagnosis of saved v1 classifiers; never trains or selects a new model.

Oracle thresholds in this report are descriptive upper bounds on the inspected
GT crops. They use diagnostic labels and MUST NOT be used as unbiased evaluation.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from aicup.ir_hotspot_crops import load_rgb, rgb_module_crop
from aicup.official_eval import kit_polygon, tiou_image


def distribution(scores):
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        return {"n": 0}
    return {"n": len(scores), "min": float(scores.min()), "q10": float(np.quantile(scores, .1)),
            "median": float(np.median(scores)), "q90": float(np.quantile(scores, .9)),
            "q99": float(np.quantile(scores, .99)), "max": float(scores.max()),
            "below_0.02": int((scores < .02).sum()), "at_least_0.5": int((scores >= .5).sum())}


def oracle(labels, scores):
    if not np.asarray(labels).any():
        return None
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # Include all-positive at zero and all-negative just above the maximum.
    # With positive calibration examples the all-negative F1 is zero and cannot
    # win, even when its sentinel is slightly above the probability interval.
    thresholds = np.r_[0., thresholds, np.nextafter(float(np.max(scores)), np.inf)]
    precision = np.r_[float(np.mean(labels)), precision[:-1], 0.]
    recall = np.r_[1., recall[:-1], 0.]
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
    best = max(range(len(thresholds)), key=lambda i: (f1[i], precision[i], thresholds[i]))
    return {"warning": "POST-HOC GT-CROP F1 UPPER BOUND ONLY; NOT A DEPLOYMENT THRESHOLD",
            "threshold": float(thresholds[best]), "f1": float(f1[best]),
            "precision": float(precision[best]), "recall": float(recall[best])}


def hotspot_metric(sums):
    sum_r, sum_s, ng, npred = sums
    recall, precision = sum_r / max(ng, 1), sum_s / max(npred, 1)
    return {"TIoU_hotspot": 2 * recall * precision / max(recall + precision, 1e-15),
            "recall": recall, "precision": precision, "gt": int(ng), "predictions": int(npred),
            "sufficient_statistics": [float(v) for v in sums]}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "outputs/ir_hotspot/external_v1")
    parser.add_argument("--data", type=Path, default=ROOT / "datasets/ir_hotspot_competition")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/ir_hotspot/diagnosis_v1")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    # Freeze diagnosis to code archived with v1, even while new experiments evolve.
    spec = importlib.util.spec_from_file_location("archived_ir_classifier_v1", args.run / "executed_code/ir_hotspot_classifier.py")
    classifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(classifier)
    comparison = json.loads((args.run / "comparison.json").read_text(encoding="utf-8"))
    metadata = json.loads((args.data / "metadata.json").read_text(encoding="utf-8"))
    truth = json.loads((args.data / "ground_truth_raw.json").read_text(encoding="utf-8"))
    base = json.loads((args.data / "base_predictions.json").read_text(encoding="utf-8"))
    gt = np.load(args.data / "gt_crops.npz", allow_pickle=False)
    candidates = np.load(args.data / "candidate_crops.npz", allow_pickle=False)
    images, labels, folds = gt["images"], gt["labels"], gt["folds"]
    ids, keys, indices = gt["ids"], gt["keys"], gt["object_indices"]
    gt_records = [json.loads(line) for line in (args.data / "gt_records.jsonl").read_text(encoding="utf-8").splitlines()]
    mismatches = []
    for i, (key, index, label) in enumerate(zip(keys, indices, labels)):
        obj = truth[str(key)][int(index)]
        if int(obj["label"] == "hotspot") != int(label) or gt_records[i]["id"] != ids[i] or gt_records[i]["label"] != int(label):
            mismatches.append(str(ids[i]))

    # Independently replay representative crops from original images and label JSON.
    replay, sample_indices = [], []
    image_cache, label_cache = {}, {}
    for fold in sorted(set(folds.tolist())):
        for label in (0, 1):
            available = np.flatnonzero((folds == fold) & (labels == label))
            if not len(available):
                continue
            chosen = available[np.linspace(0, len(available) - 1, min(3, len(available)), dtype=int)]
            for index in chosen:
                stem = Path(str(keys[index])).stem
                image_path = Path(metadata["train_root"]) / "IR" / "image" / f"{stem}.jpg"
                label_path = Path(metadata["train_root"]) / "IR" / "label" / f"{stem}.json"
                if stem not in image_cache:
                    image_cache[stem] = load_rgb(image_path)
                    label_cache[stem] = json.loads(label_path.read_text(encoding="utf-8"))["shapes"]
                original = label_cache[stem][int(indices[index])]
                crop = rgb_module_crop(image_cache[stem], original["points"])
                replay.append({"id": str(ids[index]), "raw_label": original["label"], "encoded_label": int(labels[index]),
                               "label_correct": int(original["label"] == "hotspot") == int(labels[index]),
                               "pixels_identical": bool(np.array_equal(crop, images[index]))})
                sample_indices.append(int(index))
    report = {"purpose": "Post-hoc diagnosis of v1, not a new unbiased comparison",
              "label_audit": {"all_gt_records_checked": len(labels), "mismatches": mismatches, "source_replays": replay},
              "data": [], "models": [], "hotspot_candidate_matches": [],
              "exact_inner_calibration_caveat": "Alternative policy selected after diagnosing v1. Thresholds use inner calibration labels only; no outer oracle threshold is adopted. This is not an untouched test estimate."}
    for fold in sorted(set(folds.tolist())):
        mask = folds == fold
        report["data"].append({"fold": int(fold), "n": int(mask.sum()), "positives": int(labels[mask].sum()),
                               "groups": sorted(set(gt["groups"][mask].tolist())),
                               "normal_mean_intensity": distribution(images[mask & (labels == 0)].mean((1, 2, 3))),
                               "hotspot_mean_intensity": distribution(images[mask & (labels == 1)].mean((1, 2, 3)))})

    confidence = comparison["protocol"]["detector_confidence"]
    candidate_lookup = {(str(key), int(index)): str(cid) for key, index, cid in
                        zip(candidates["keys"], candidates["object_indices"], candidates["ids"])}
    poly_cache = {}
    for i in np.flatnonzero(labels == 1):
        key, obj_index = str(keys[i]), int(indices[i])
        if key not in poly_cache:
            poly_cache[key] = [(j, obj, kit_polygon(obj["points"])) for j, obj in enumerate(base[key])
                               if float(obj.get("score", 1.0)) >= confidence and (key, j) in candidate_lookup]
        polygon = kit_polygon(truth[key][obj_index]["points"])
        best = (0., None, None)
        for j, obj, candidate in poly_cache[key]:
            if polygon is None or candidate is None or not polygon.intersects(candidate):
                continue
            intersection = polygon.intersection(candidate).area
            iou = intersection / (polygon.area + candidate.area - intersection)
            if iou > best[0]:
                best = (iou, j, obj)
        report["hotspot_candidate_matches"].append({"gt_id": str(ids[i]), "gt_row": int(i), "fold": int(folds[i]),
            "best_iou": best[0], "candidate_id": candidate_lookup[(key, best[1])] if best[1] is not None else None,
            "baseline_label": best[2]["label"] if best[2] else None, "scores": {}})

    outer_scores = {}
    pooled = {method: {policy: np.zeros(4) for policy in ("legacy", "fixed_0.5", "exact_inner_calibration")}
              for method in ("official_only", "external_then_official")}
    for fold in comparison["folds"]:
        outer, inner = fold["outer_fold"], fold["calibration_fold"]
        for method in ("official_only", "external_then_official"):
            folder = args.run / f"fold{outer}" / method
            checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            model = classifier.ModuleClassifier()
            model.load_state_dict(checkpoint["state_dict"])
            scores = classifier.predict(model, images, device="cpu")
            threshold = float(checkpoint["threshold"])
            cal_mask = folds == inner
            exact_cal = oracle(labels[cal_mask], scores[cal_mask])
            exact_threshold = exact_cal["threshold"]
            model_report = {"outer_fold": outer, "calibration_fold": inner, "method": method,
                            "saved_threshold": threshold, "last_training_loss": fold["methods"][method]["history"][-1]["loss"],
                            "splits": {}, "exact_inner_threshold": exact_threshold,
                            "exact_inner_calibration_metrics": classifier.binary_metrics(labels[cal_mask], scores[cal_mask], exact_threshold)}
            for split, mask in {"train": (folds != outer) & (folds != inner), "calibration": folds == inner,
                                "outer": folds == outer}.items():
                y, p = labels[mask], scores[mask]
                model_report["splits"][split] = {
                    "saved_threshold": classifier.binary_metrics(y, p, threshold),
                    "threshold_0.5": classifier.binary_metrics(y, p, .5),
                    "exact_inner_threshold": classifier.binary_metrics(y, p, exact_threshold),
                    "normal_scores": distribution(p[y == 0]), "hotspot_scores": distribution(p[y == 1]),
                    "posthoc_oracle_gt_crop_f1": oracle(y, p)}
            saved = np.load(folder / "scores_original.npz", allow_pickle=False)
            candidate_scores = dict(zip(saved["ids"].tolist(), saved["scores"].tolist()))
            model_report["hotspot_localisation_by_threshold_policy"] = {}
            fold_keys = sorted(set(keys[folds == outer].tolist()))
            for policy, operating_point in (("legacy", threshold), ("fixed_0.5", .5), ("exact_inner_calibration", exact_threshold)):
                totals = np.zeros(4)
                for key in fold_keys:
                    hot_predictions = []
                    for object_index, obj in enumerate(base[key]):
                        if float(obj.get("score", 1.0)) < confidence:
                            continue
                        cid = candidate_lookup.get((key, object_index))
                        probability = candidate_scores.get(cid)
                        if probability is None:
                            keep = obj["label"] == "hotspot"
                        else:
                            keep = probability >= operating_point
                        if keep:
                            hot_predictions.append({**obj, "label": "hotspot"})
                    hot_gt = [obj for obj in truth[key] if obj["label"] == "hotspot"]
                    totals += np.asarray(tiou_image(hot_gt, hot_predictions))
                model_report["hotspot_localisation_by_threshold_policy"][policy] = hotspot_metric(totals)
                pooled[method][policy] += totals
            expected_tiou = fold["methods"][method]["variants"]["original"]["metrics"]["TIoU_hotspot"]
            reproduced = model_report["hotspot_localisation_by_threshold_policy"]["legacy"]["TIoU_hotspot"]
            if abs(expected_tiou - reproduced) > 1e-9:
                raise ValueError(f"Legacy hotspot localisation did not reproduce: {outer} {method}: {reproduced} vs {expected_tiou}")
            matched_probabilities = []
            for match in report["hotspot_candidate_matches"]:
                if match["fold"] != outer:
                    continue
                value = candidate_scores.get(match["candidate_id"])
                match["scores"][method] = {"candidate_probability": value, "gt_crop_probability": float(scores[match["gt_row"]]),
                                           "saved_threshold": threshold, "accepted": value is not None and value >= threshold}
                if match["best_iou"] >= .5 and value is not None:
                    matched_probabilities.append(value)
            matched_probabilities = np.array(matched_probabilities)
            model_report["true_hotspots_with_candidate_iou_at_least_0.5"] = {
                "scores": distribution(matched_probabilities),
                "accepted_saved_threshold": int((matched_probabilities >= threshold).sum()),
                "accepted_0.5": int((matched_probabilities >= .5).sum())}
            report["models"].append(model_report)
            if method == "official_only":
                outer_scores[outer] = scores
            np.savez_compressed(args.out / f"fold{outer}_{method}_gt_scores.npz", ids=ids, scores=scores)
            write(args.out / "diagnosis.partial.json", report)
            print(json.dumps({"fold": outer, "method": method, "threshold": threshold,
                "train_ap": model_report["splits"]["train"]["saved_threshold"]["ap"],
                "cal_ap": model_report["splits"]["calibration"]["saved_threshold"]["ap"],
                "outer_ap": model_report["splits"]["outer"]["saved_threshold"]["ap"],
                "exact_inner_threshold": exact_threshold,
                "exact_inner_hotspot_tiou": model_report["hotspot_localisation_by_threshold_policy"]["exact_inner_calibration"]["TIoU_hotspot"],
                "outer_pos_median": model_report["splits"]["outer"]["hotspot_scores"].get("median")}), flush=True)

    # Show all independently replayed crops, labels and saved outer-model probabilities.
    width, height, columns = 180, 170, 6
    montage = Image.new("RGB", (width * columns, height * 5), "white")
    draw = ImageDraw.Draw(montage)
    for fold in range(5):
        chosen = [i for i in sample_indices if folds[i] == fold]
        for col, index in enumerate(chosen):
            x, y = col * width, fold * height
            tile = Image.fromarray(images[index]).resize((64, 128))
            montage.paste(tile, (x + 58, y + 24))
            draw.text((x + 4, y + 2), f"f{fold} {'HOT' if labels[index] else 'normal'} p={outer_scores[fold][index]:.3g}", fill="black")
            draw.text((x + 4, y + 153), str(ids[index])[:28], fill="black")
    montage.save(args.out / "source_crop_audit.png")
    report["pooled_hotspot_localisation"] = {method: {policy: hotspot_metric(sums) for policy, sums in values.items()}
                                              for method, values in pooled.items()}
    write(args.out / "diagnosis.json", report)
    lines = ["# v1 小型 CNN 事後診斷", "", "本報告只檢查既有權重，不重訓、不修改原模型與正式輸出，也不替代新的獨立比較。",
             "", f"全量 {len(labels):,} 筆 GT 的 label/索引檢查錯誤數：{len(mismatches)}；原圖重製 {len(replay)} 個 crop，全部像素一致：{all(r['pixels_identical'] and r['label_correct'] for r in replay)}。",
             "", "| 方法 | outer/cal | train AP | cal AP | outer AP | outer AUC | 門檻 | outer TP/FP/FN |",
             "|---|---|---:|---:|---:|---:|---:|---|" ]
    def fmt(value):
        return "n/a" if value is None else f"{value:.5f}"
    for row in report["models"]:
        tr, cal, outer = [row["splits"][name]["saved_threshold"] for name in ("train", "calibration", "outer")]
        lines.append(f"| {row['method']} | {row['outer_fold']}/{row['calibration_fold']} | {fmt(tr['ap'])} | {fmt(cal['ap'])} | {fmt(outer['ap'])} | {fmt(outer['auc'])} | {row['saved_threshold']:.3g} | {outer['tp']}/{outer['fp']}/{outer['fn']} |")
    lines.extend(["", "## 僅改校準政策的診斷", "", "精確門檻由內層 calibration 的實際分數選擇，未使用 outer 標籤選擇；政策本身是在查看 v1 結果後提出，仍不是全新未接觸的測試。",
                  "", "| 方法 | 舊門檻 hotspot TIoU | 固定 0.5 | 精確 inner 校準 |", "|---|---:|---:|---:|"])
    for method, policies in report["pooled_hotspot_localisation"].items():
        lines.append(f"| {method} | {policies['legacy']['TIoU_hotspot']:.6f} | {policies['fixed_0.5']['TIoU_hotspot']:.6f} | {policies['exact_inner_calibration']['TIoU_hotspot']:.6f} |")
    lines.extend(["", "詳細 JSON 含各 split 機率分位數、固定 0.5 與既有門檻、GT 熱斑對應候選框的 IoU/機率，以及標示為事後上限的 GT-crop 最佳 F1。",
                  "事後最佳門檻使用已查看的標籤，只能診斷門檻刻度問題，不可用來宣稱新的未偏估分數或直接採用。",
                  "fold4 沒有 hotspot GT；其 AP/AUC 不定義，該 fold 的 0 分不能單獨解讀為召回失敗。",
                  "候選框匹配逐 GT 取最高 IoU，並非一對一的正式定位評分；只用於檢查定位與分類哪一步失敗。"])
    (args.out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
