"""Extract anomaly-only predicted reason references from an existing submission; no GT."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    data = json.loads(args.source.read_text(encoding='utf-8'))
    source = args.source.resolve()
    payload = {'kind': 'previous_submission_predictions_NOT_ground_truth',
        'source_submission': source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source),
        'source_submission_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'purpose': 'Reuse reason text only for same-class, one-to-one polygon matches; never add detections or labels. New anomalies use the existing cross-modal representative-sentence rule.',
        'predictions': {k: [o for o in v if o['label'] != 'solar_panel'] for k, v in data.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    print(args.out)


if __name__ == '__main__':
    main()
