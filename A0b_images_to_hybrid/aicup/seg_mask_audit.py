"""Optional observation of segmentation drops; never changes detections or fills masks."""
from __future__ import annotations
from collections import Counter
import importlib.metadata

import numpy as np


def predictor_class(multi_label=False):
    # This observation depends on construct_result scaling the incoming boxes in place.
    # Pin its implementation and test both retina paths before changing library versions.
    if importlib.metadata.version('ultralytics') != '8.4.177':
        raise RuntimeError('Mask audit requires ultralytics==8.4.177')
    from ultralytics.models.yolo.segment.predict import SegmentationPredictor

    class AuditedPredictor(SegmentationPredictor):
        def postprocess(self, preds, img, orig_imgs):
            if not multi_label:
                return super().postprocess(preds, img, orig_imgs)
            # Match the pinned validator's multi_label NMS, while retaining predictor mask
            # processing and coordinates. This is an optional ablation, not a new default.
            from ultralytics.utils import nms, ops
            if getattr(self.model, 'end2end', False) or getattr(self, '_feats', None) is not None:
                raise ValueError('Multi-label ablation supports standard YOLO11 segmentation only')
            proto = preds[0][1] if isinstance(preds[0], tuple) else preds[1]
            kept = nms.non_max_suppression(preds[0], self.args.conf, self.args.iou,
                classes=self.args.classes, agnostic=self.args.agnostic_nms,
                multi_label=True, max_det=self.args.max_det, nc=len(self.model.names),
                end2end=False, rotated=False)
            if not isinstance(orig_imgs, list):
                orig_imgs = ops.convert_torch2numpy_batch(orig_imgs)[..., ::-1]
            return self.construct_results(kept, img, orig_imgs, proto)

        def construct_result(self, pred, img, orig_img, img_path, proto):
            result = super().construct_result(pred, img, orig_img, img_path, proto)
            # super() filters a NEW tensor for empty masks. The caller's pred still has all
            # post-NMS rows, with coordinates now scaled to the original image.
            result.audit_boxes_before_mask_filter = pred[:, :6].detach().cpu().numpy().copy()
            return result

    return AuditedPredictor


class MaskAudit:
    def __init__(self, names, thresholds=(.01, .05, .25, .4, .5, .7)):
        self.names = names
        self.thresholds = thresholds
        self.counts = {stage: {name: {str(t): 0 for t in thresholds} for name in names}
                       for stage in ('before_ultralytics_mask_filter', 'after_ultralytics_mask_filter', 'exported')}
        self.rejections = []
        self.images = 0
        self.at_max_det = []

    def add_count(self, stage, label, score):
        for threshold in self.thresholds:
            self.counts[stage][label][str(threshold)] += int(score >= threshold)

    def observe_result(self, key, result):
        raw = np.asarray(result.audit_boxes_before_mask_filter, dtype=float).reshape(-1, 6)
        kept = np.asarray(result.boxes.data.detach().cpu(), dtype=float).reshape(-1, 6)
        if not np.isfinite(raw).all() or not np.isfinite(kept).all():
            raise ValueError('Non-finite boxes in mask audit')
        # Count multisets, not sets: identical rows must not conceal a discarded duplicate.
        remaining = Counter(tuple(r) for r in kept)
        for row in raw:
            label, score = self.names[int(row[5])], float(row[4])
            self.add_count('before_ultralytics_mask_filter', label, score)
            signature = tuple(row)
            if remaining[signature]:
                remaining[signature] -= 1
            else:
                self.rejections.append({'key': key, 'label': label, 'score': score, 'box_xyxy': row[:4].tolist(),
                    'stage': 'ultralytics_mask_filter', 'reason': 'empty_mask_removed_before_Results'})
        if any(remaining.values()):
            raise RuntimeError('Kept boxes not found in pre-filter boxes; audit implementation no longer compatible')
        for row in kept:
            self.add_count('after_ultralytics_mask_filter', self.names[int(row[5])], float(row[4]))
        self.images += 1
        if len(raw) >= 500:
            self.at_max_det.append(key)

    def observe_polygon(self, key, label, score, box, raw_points, exported_points, survives_without_simplification=None):
        if exported_points is not None:
            self.add_count('exported', label, score)
            return
        p = np.asarray(raw_points, dtype=float).reshape(-1, 2)
        finite = bool(np.isfinite(p).all())
        self.rejections.append({'key': key, 'label': label, 'score': float(score),
            'box_xyxy': np.asarray(box, dtype=float).tolist(), 'stage': 'polygon_export',
            'reason': 'contour_fewer_than_3_vertices' if len(p) < 3 else 'clipped_or_simplified_polygon_invalid',
            'raw_vertex_count': len(p), 'raw_points': p.tolist() if finite else None,
            'survives_without_simplification': survives_without_simplification})

    def report(self):
        # Conservation at every threshold, for every class, catches silent zip/filter losses.
        for label in self.names:
            for t in self.thresholds:
                counts = [self.counts[s][label][str(t)] for s in self.counts]
                upstream = sum(r['label']==label and r['score']>=t and r['stage']=='ultralytics_mask_filter' for r in self.rejections)
                downstream = sum(r['label']==label and r['score']>=t and r['stage']=='polygon_export' for r in self.rejections)
                if counts[0] != counts[1]+upstream or counts[1] != counts[2]+downstream:
                    raise RuntimeError(f'Mask audit counts do not reconcile: {label}, threshold {t}')
        return {'schema': 1, 'images': self.images, 'stage_counts_by_class_and_threshold': self.counts,
                'images_at_max_det_500': self.at_max_det,
                'rejections': self.rejections, 'conservation_check': 'passed',
                'scope': 'After configured class selection and NMS; no full per-anchor class vector or NMS-suppressed boxes.'}
