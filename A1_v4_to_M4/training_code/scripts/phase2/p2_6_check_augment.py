"""Phase 2 check: do augmented polygons stay on their panels? (Ultralytics training pipeline)

Pulls samples from the exact training dataset/transforms (same hyperparameters as p2_2_train)
and measures alignment using the data's own property "black background == union of polygons":
    black_in_poly   fraction of pixels inside the transformed polygons that are black (<= 15)
    fg_outside_poly fraction of visible panel pixels (not black, not the 114-grey padding)
                    lying outside every transformed polygon
Both are ~0 when labels follow the image. A control draws the *untransformed* polygons on the
augmented image (what you would get if labels were not rotated) to show the metrics react.
Also renders the final training target (Format's masks, 1/mask_ratio resolution) on the image.

Usage:
    python scripts/phase2/p2_6_check_augment.py --data datasets/yolo_fold_site_f0/data.yaml [--n 24]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np

from aicup.data import REPO
from aicup.manifest import seed_everything, write_manifest

HYP_TRAIN = dict(degrees=10.0, translate=0.1, scale=0.5, perspective=0.0005, shear=0.0, fliplr=0.5, flipud=0.5,
                 mosaic=1.0, mixup=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.3, hsv_v=0.2)
# same geometry as training but no HSV: HSV rescales the 114-grey padding, which the
# fg_outside_poly metric would then mistake for visible panels
HYP_TRAIN_GEOM = dict(HYP_TRAIN, hsv_s=0.0, hsv_v=0.0)
HYP_ROT_ONLY = dict(degrees=45.0, translate=0.0, scale=0.0, perspective=0.0, shear=0.0, fliplr=0.0, flipud=0.0,
                    mosaic=0.0, mixup=0.0, copy_paste=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)


def build(data_yaml, imgsz, hyp):
    from ultralytics.cfg import get_cfg
    from ultralytics.data import build_yolo_dataset
    from ultralytics.data.utils import check_det_dataset

    cfg = get_cfg(overrides=dict(task="segment", imgsz=imgsz, **hyp))
    data = check_det_dataset(str(data_yaml))
    return build_yolo_dataset(cfg, data["train"], batch=4, data=data, mode="train", rect=False, stride=32)


def poly_mask(segs, shape):
    m = np.zeros(shape, np.uint8)
    for s in segs:
        if len(s) >= 3:
            cv2.fillPoly(m, [np.round(s).astype(np.int32)], 1)
    return m.astype(bool)


def metrics(img, segs):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pad = (img == 114).all(axis=2)
    black = gray <= 15
    pm = poly_mask(segs, gray.shape)
    k = np.ones((5, 5), np.uint8)  # ignore a thin band at polygon edges (interpolation)
    inner = cv2.erode(pm.astype(np.uint8), k).astype(bool)
    outer = cv2.dilate(pm.astype(np.uint8), k).astype(bool)
    fg = ~black & ~pad
    return (float((inner & black).sum() / max(inner.sum(), 1)),
            float((fg & ~outer).sum() / max(fg.sum(), 1)))


def sample(ds, i):
    """Run every transform except the final Format -> image + transformed polygons (pixels)."""
    labels = ds.get_image_and_label(i)
    orig_img, orig_inst = labels["img"].copy(), labels["instances"]
    orig_inst.denormalize(orig_img.shape[1], orig_img.shape[0]) if orig_inst.normalized else None
    orig_segs = [s.copy() for s in orig_inst.segments]
    labels = ds.get_image_and_label(i)
    for t in ds.transforms.transforms[:-1]:
        labels = t(labels)
    inst = labels["instances"]
    h, w = labels["img"].shape[:2]
    if inst.normalized:
        inst.denormalize(w, h)
    return labels["img"], [s for s in inst.segments], orig_segs, orig_img.shape[:2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", type=Path, default=REPO / "outputs" / "phase2" / "06_aug_check")
    args = ap.parse_args()
    seed_everything()
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, hyp in (("rotation_only_45deg", HYP_ROT_ONLY), ("training_geometry_no_hsv", HYP_TRAIN_GEOM),
                      ("training_hyp", HYP_TRAIN)):
        ds = build(args.data, args.imgsz, hyp)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(ds), min(args.n, len(ds)), replace=False)
        ok, ctrl, tiles = [], [], []
        for i in idx:
            img, segs, orig_segs, (oh, ow) = sample(ds, int(i))
            ok.append(metrics(img, segs))
            if name == "rotation_only_45deg":
                # control: original polygons letterboxed the same way but NOT rotated
                r = min(img.shape[0] / oh, img.shape[1] / ow)
                dx, dy = (img.shape[1] - ow * r) / 2, (img.shape[0] - oh * r) / 2
                ctrl.append(metrics(img, [s * r + [dx, dy] for s in orig_segs]))
            if len(tiles) < 6:
                vis = img.copy()
                for s in segs:
                    cv2.polylines(vis, [np.round(s).astype(np.int32)], True, (0, 0, 255), 2)
                tiles.append(cv2.resize(vis, (480, 480)))
        # final training target (masks after Format) for one sample
        out = ds[int(idx[0])]
        im = out["img"].permute(1, 2, 0).numpy().copy()  # CHW RGB? ultralytics keeps BGR order in tensor
        m = out["masks"].numpy()
        m = (m.max(0) if m.ndim == 3 else m) > 0
        m = cv2.resize(m.astype(np.uint8), (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        over = im.copy()
        over[m.astype(bool)] = (0.5 * over[m.astype(bool)] + [0, 0, 127]).astype(np.uint8)
        cv2.imwrite(str(args.out / f"{name}_final_target_mask.jpg"), cv2.resize(over, (640, 640)))
        cv2.imwrite(str(args.out / f"{name}_polygons.jpg"), np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:6])]))
        ok = np.array(ok)
        report[name] = {"n": len(ok), "black_in_poly_median/max": [round(float(np.median(ok[:, 0])), 4), round(float(ok[:, 0].max()), 4)],
                        "fg_outside_poly_median/max": [round(float(np.median(ok[:, 1])), 4), round(float(ok[:, 1].max()), 4)]}
        if ctrl:
            c = np.array(ctrl)
            report[name]["CONTROL_unrotated_labels"] = {
                "black_in_poly_median": round(float(np.median(c[:, 0])), 4),
                "fg_outside_poly_median": round(float(np.median(c[:, 1])), 4)}
    print(json.dumps(report, indent=1))
    (args.out / "aug_check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    write_manifest(args.out, __file__, vars(args))


if __name__ == "__main__":
    main()
