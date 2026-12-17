r"""Draw case-study figures for the report: original image + predicted polygons + reason text.

    python tools\make_case_figures.py --root C:\Users\User\AI_CUP_Solar ^
        --submission results\submission_m16a_graylow11.json ^
        --keys test/EO/image/test_354.jpg test/IR/image/test_002.jpg --out results\cases

Colours: crack red, hotspot yellow, solar_panel thin green. Each output is <name>_case.jpg: the image with
polygons (left) and the same image without them (right), the reasons of crack/hotspot objects underneath.
Optional --ref <other submission> draws that file's crack/hotspot polygons dashed in cyan (e.g. a removed group).
"""
import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

COL = {"crack": (255, 40, 40), "hotspot": (255, 230, 0), "solar_panel": (60, 200, 60)}
FONTS = [r"C:\Windows\Fonts\kaiu.ttf", r"C:\Windows\Fonts\msjh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]


def font(size):
    for f in FONTS:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--submission", type=Path, required=True)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--ref-label", default="青色框：參考檔中的 crack／hotspot")
    ap.add_argument("--keys", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=Path("results/cases"))
    a = ap.parse_args()
    P = lambda p: p if p.is_absolute() else a.root / p
    sub = json.loads(P(a.submission).read_text(encoding="utf-8"))
    ref = json.loads(P(a.ref).read_text(encoding="utf-8")) if a.ref else {}
    out = P(a.out); out.mkdir(parents=True, exist_ok=True)
    for key in a.keys:
        img = Image.open(a.root / key).convert("RGB"); w, h = img.size
        lay = img.copy(); dr = ImageDraw.Draw(lay)
        reasons = []
        for o in sub.get(key, []):
            pts = [tuple(p) for p in o["points"]]; lab = o["label"]
            dr.polygon(pts, outline=COL.get(lab, (255, 255, 255)), width=max(1, w // 900) if lab == "solar_panel" else max(3, w // 220))
            if lab != "solar_panel":
                reasons.append(f"[{lab}] {o.get('reason', '')}")
        for o in ref.get(key, []):
            if o["label"] != "solar_panel":
                dr.line([tuple(p) for p in o["points"]] + [tuple(o["points"][0])], fill=(0, 220, 255), width=max(3, w // 260))
        f = font(max(14, w // 40)); lines = list(dict.fromkeys(reasons))[:6] or ["（最終檔：無 crack／hotspot）"]
        if a.ref and any(o["label"] != "solar_panel" for o in ref.get(key, [])):
            lines.append(a.ref_label)
        th = (f.size + 6) * len(lines) + 12
        canvas = Image.new("RGB", (2 * w + 10, h + th), "white")
        canvas.paste(lay, (0, 0)); canvas.paste(img, (w + 10, 0))
        cd = ImageDraw.Draw(canvas)
        for i, t in enumerate(lines):
            cd.text((6, h + 6 + i * (f.size + 6)), t, fill=(0, 0, 0), font=f)
        name = key.replace("/", "_").replace(".jpg", "")
        canvas.save(out / f"{name}_case.jpg", quality=92); print("wrote", out / f"{name}_case.jpg")


if __name__ == "__main__":
    main()
