"""Phase 3 step 2: DINOv2 embeddings of rectified module crops (for subtle EO cracks).

Only candidates whose short side is >= --min-short (EO cracks only exist in close-ups, short
side >= 250 px) are embedded. Crop: module rectified to 112x224 (long axis vertical), squashed to
224x224, ImageNet normalisation; embedding = [CLS, mean of patch tokens] (2 x 384 for ViT-S/14).

Usage:
    python scripts/phase3/p3_2_embed.py --cands outputs/phase3/01_candidates/baseline_oof.pkl --modality EO
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pandas as pd
import torch

from aicup.manifest import seed_everything, write_manifest
from aicup.modules import rectify
from aicup.preprocess import load_image

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", type=Path, required=True)
    ap.add_argument("--modality", default="EO")
    ap.add_argument("--min-short", type=float, default=120.0)
    ap.add_argument("--max-short", type=float, default=1e9)
    ap.add_argument("--model", default="facebook/dinov2-small")
    ap.add_argument("--revision", default=None, help="Hugging Face commit of the model (run_A0b.py pins ed25f3a3...)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--only-stems", type=Path, default=None, help="text file with one stem per line to restrict to")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args()
    seed_everything()
    from transformers import AutoModel

    df = pd.read_pickle(args.cands)
    sel = df[(df.modality == args.modality) & (df.short >= args.min_short) & (df.short < args.max_short)]
    if args.only_stems:
        keep = set(args.only_stems.read_text(encoding="utf-8").split())
        sel = sel[sel.stem.isin(keep)]
    split = "train" if "gt_label" in df else "test"
    print(f"{len(sel)} {args.modality} candidates to embed", flush=True)
    model = AutoModel.from_pretrained(args.model, revision=args.revision).eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    embs, idx, batch, bidx = [], [], [], []

    def flush():
        if not batch:
            return
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
        with torch.no_grad():
            h = model(pixel_values=x).last_hidden_state
        embs.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).numpy().astype(np.float32))
        idx.extend(bidx)
        batch.clear()
        bidx.clear()

    cache = {}
    for n, (i, r) in enumerate(sel.iterrows()):
        if r.key not in cache:
            cache.clear()
            cache[r.key] = load_image(r.stem, r.modality, split)[..., ::-1]  # RGB
        crop = rectify(cache[r.key], r.points, size=(112, 224))
        crop = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        batch.append((crop - MEAN) / STD)
        bidx.append(i)
        if len(batch) == args.batch:
            flush()
        if n % 1000 == 0:
            print(n, flush=True)
    flush()
    E = np.concatenate(embs) if embs else np.zeros((0, 768), np.float32)
    out = args.cands.with_name(f"{args.cands.stem}_emb_{args.modality}{args.tag}.npz")
    np.savez_compressed(out, index=np.array(idx), emb=E)
    print("wrote", out, E.shape)
    write_manifest(out.parent, __file__, vars(args))


if __name__ == "__main__":
    main()
