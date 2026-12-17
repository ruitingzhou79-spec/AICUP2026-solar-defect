r"""Rebuild the final submission from the teammate's m7c, every step by program, and compare each step with
the file that was uploaded.

    python src\make_final.py --root C:\Users\User\AI_CUP_Solar ^
        --handoff C:\Users\User\AI_CUP_Solar\aicup_handoff_20261116 ^
        --crack-types results\final_build\crack_types_auto.json

Steps (each one reads the previous file; nothing is overwritten; output goes to results\final_build\):
  1  crack clean-up              cracks typed 'other' by src\crack_types_auto.py are dropped; a solar_panel lying
                                 under a kept crack is dropped (one label per module); g2 modules become hotspots
                                                                          -> compare results\submission_m10b_g2_crack43.json
  2  polygon fill                every IR/EO module grows into the uncovered foreground next to it
                                                                          -> compare results\submission_m11b_fill_both.json
  3  grayscale hottest module    grayscale frames with 5-12 modules: the module whose p99 is highest in the frame
                                 by >= 1.0 frame-sd becomes a hotspot     -> compare results\submission_m12b_gray16.json
  4  pseudo-colour inner spot    modules the M4 model had labelled ('back' group, not g2) with t_inner >= 0.5
                                                                          -> compare results\submission_m13b_inner69.json
  5  pseudo-colour flat g2       g2 hotspots with t_inner < 0.3 go back to solar_panel
                                                                          -> compare results\submission_m14a_nox47.json
  6  grayscale scenes + spots    grayscale frames are grouped into 14 layout scenes together with the training
                                 frames; hotspots in scenes where at most --scene-max-rate of the training frames
                                 carry a hotspot are removed; M4-labelled pseudo-colour modules with a saturated
                                 spot at the right edge become hotspots   -> compare results\submission_m16a_graylow11.json
                                                                             (and results\submission_m15a_close37_spot43.json)
Every threshold was chosen as described in claude/upload_log.md; nothing is set per image.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fill_polygons_v2 as fp                                   # noqa: E402
from gray_hotspot_cv import frame_features, saturation          # noqa: E402
from pseudo_features import module_rows                         # noqa: E402
from pseudo_spots import spots                                  # noqa: E402
from gray_scenes import describe                                # noqa: E402

H2 = "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。"
H3 = "可能為旁路二極體故障或電池串內部斷路，使該區工作異常。"


def read(p):
    img = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(p)
    return img


def copy(s):
    return json.loads(json.dumps(s))


def counts(s):
    c = {}
    for v in s.values():
        for o in v:
            c[o["label"]] = c.get(o["label"], 0) + 1
    return c


def bb(p):
    p = np.array(p, float)
    return p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()


def iou(A, B):
    ix = max(0, min(A[2], B[2]) - max(A[0], B[0])); iy = max(0, min(A[3], B[3]) - max(A[1], B[1])); I = ix * iy
    u = (A[2] - A[0]) * (A[3] - A[1]) + (B[2] - B[0]) * (B[3] - B[1]) - I
    return I / u if u > 0 else 0


def gray_keys(sub, root, max_sat=12.0):
    out = []
    for k in sorted(x for x in sub if "/IR/" in x):
        if sub[k] and saturation(read(root / k)) <= max_sat:
            out.append(k)
    return out


# ---------------------------------------------------------------- steps
def step1(m7c, table, types):
    out = copy(m7c)
    g2 = table[table.candidate == "g2"]
    for k, i in zip(g2.key, g2.object_index):
        o = out[k][int(i)]; assert o["label"] == "solar_panel", (k, i)
        o["label"], o["reason"] = "hotspot", H2
    log = {"g2": len(g2), "cracks_dropped": [], "solar_under_crack": 0}
    for k, v in out.items():
        if "/EO/" not in k:
            continue
        drop = set()
        for i, o in enumerate(v):
            if o["label"] != "crack":
                continue
            under = [j for j, s in enumerate(v) if s["label"] == "solar_panel" and iou(bb(o["points"]), bb(s["points"])) > 0.5]
            if types.get(f"{k}#{i}") == "other":
                if under:
                    drop.add(i)
                else:
                    o["label"] = "solar_panel"; o.pop("reason", None)
                log["cracks_dropped"].append(f"{k}#{i}")
            else:
                drop.update(under); log["solar_under_crack"] += len(under)
        out[k] = [o for i, o in enumerate(v) if i not in drop]
    for v in out.values():
        for o in v:
            if o["label"] == "solar_panel":
                o.pop("confidence", None)
    return out, log


def step2(sub, root):
    out = copy(sub); n = 0
    for key in sub:
        if not sub[key]:
            continue
        mod = "IR" if "/IR/" in key else "EO"
        img = read(root / key)
        idxs = [i for i, o in enumerate(sub[key]) if o["label"] != "crack" and len(o["points"]) >= 3]
        fp.S = 4 if mod == "IR" else 2
        new = fp.fill_foreground([sub[key][i]["points"] for i in idxs], img, 15 if mod == "IR" else 12,
                                 3.0 if mod == "IR" else 4.0, False)
        for i, q in zip(idxs, new):
            if q is not None:
                out[key][i]["points"] = q; n += 1
    return out, {"polygons_changed": n}


def step3(sub, root, gray):
    rows = []
    for k in gray:
        objs = [(j, o) for j, o in enumerate(sub[k]) if len(o["points"]) >= 3]
        F = frame_features(read(root / k), [o["points"] for _, o in objs])
        for (j, o), f in zip(objs, F):
            rows.append({"key": k, "object_index": j, "label": o["label"], "p99_z": float(f[5])})
    d = pd.DataFrame(rows)
    d["rank"] = d.groupby("key")["p99_z"].rank(ascending=False, method="first")
    second = d.groupby("key")["p99_z"].transform(lambda s: s.nlargest(2).iloc[-1] if len(s) > 1 else s.iloc[0])
    d["margin"] = d["p99_z"] - second
    d["n"] = d.groupby("key")["p99_z"].transform("size")
    pick = d[(d["rank"] == 1) & (d.margin >= 1.0) & (d.label == "solar_panel") & (d.n >= 5) & (d.n < 13)]
    out = copy(sub)
    for k, i in zip(pick.key, pick.object_index):
        out[k][int(i)]["label"], out[k][int(i)]["reason"] = "hotspot", H3
    return out, {"gray_hottest_added": len(pick)}, pick


def pseudo_tables(sub, root, table):
    recs = []
    for key in sorted(set(table.key)):
        img = read(root / key); polys = [o["points"] for o in sub[key]]
        for i, (o, r, s) in enumerate(zip(sub[key], module_rows(img, polys), spots(img, polys))):
            if r is not None:
                rec = {"key": key, "object_index": i, "label_now": o["label"], "t_inner": r["t_inner"]}
                if s is not None:
                    rec.update(spot_u=s["spot_u"], spot_prom=s["spot_prom"], spot_peak=s["spot_peak"])
                recs.append(rec)
    return table.merge(pd.DataFrame(recs), on=["key", "object_index"], how="left")


def step4(sub, M):
    free = M[(M.label_now != "hotspot") & M.t_inner.notna()]
    A = free[(free.group == "back") & (free.candidate != "g2") & (free.t_inner >= 0.5)]
    out = copy(sub)
    for k, i in zip(A.key, A.object_index):
        o = out[k][int(i)]; assert o["label"] == "solar_panel"
        o["label"], o["reason"] = "hotspot", H2
    return out, {"inner_spot_added": len(A)}, A


def step5(sub, M):
    X = M[(M.label_now == "hotspot") & (M.t_inner < 0.3) & (M.candidate == "g2")]
    out = copy(sub)
    for k, i in zip(X.key, X.object_index):
        o = out[k][int(i)]; assert o["label"] == "hotspot"
        o["label"] = "solar_panel"; o.pop("reason", None)
    return out, {"flat_g2_removed": len(X)}


def scenes(sub, root, gray, k=14):
    rows, vecs = [], []
    for f in sorted((root / "data/raw/IR/labels").glob("*.json")):
        sh = [s for s in json.loads(f.read_text(encoding="utf-8"))["shapes"] if len(s["points"]) >= 3]
        if not sh:
            continue
        v, d = describe(read(root / "data/raw/IR/images" / (f.stem + ".jpg")), [s["points"] for s in sh])
        rows.append({"frame": f.stem, "split": "train", "n_hot": sum(s["label"] == "hotspot" for s in sh), **d}); vecs.append(v)
    for key in gray:
        v, d = describe(read(root / key), [o["points"] for o in sub[key]])
        rows.append({"frame": key, "split": "test", "n_hot": 0, **d}); vecs.append(v)
    D = pd.DataFrame(rows); V = np.array(vecs)
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    extra = StandardScaler().fit_transform(np.c_[np.log1p(D.n_modules), D.mod_area ** 0.5, D.fg_frac, D.mod_aspect])
    X = np.c_[V * (3.0 / np.sqrt(V.shape[1])) * 4, extra]
    D["scene"] = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
    rate = D[D.split == "train"].groupby("scene").n_hot.apply(lambda s: float((s > 0).mean()))
    D["train_rate"] = D.scene.map(rate).fillna(0.0)
    return D


def step6(sub, M, A, D, max_rate):
    out = copy(sub)
    low = D[(D.split == "test") & (D.train_rate <= max_rate)].frame
    removed = 0
    for k in low:
        for o in out[k]:
            if o["label"] == "hotspot":
                o["label"] = "solar_panel"; o.pop("reason", None); removed += 1
    inA = set(zip(A.key, A.object_index))
    S = M[(M.label_now != "hotspot") & (M.group == "back") & (M.candidate != "g2") & M.spot_u.between(0.72, 0.97)
          & (M.spot_prom >= 0.3) & (M.spot_peak >= 235)]
    S = S[[(k, i) not in inA for k, i in zip(S.key, S.object_index)]]
    added = 0
    for k, i in zip(S.key, S.object_index):
        o = out[k][int(i)]
        if o["label"] == "solar_panel":
            o["label"], o["reason"] = "hotspot", H2; added += 1
    return out, {"gray_low_scene_removed": removed, "right_edge_spot_added": added,
                 "low_scenes_train_rate": D[D.train_rate <= max_rate].groupby("scene").train_rate.first().round(2).to_dict()}


# ---------------------------------------------------------------- compare
def compare(new_path, ref_path):
    if not ref_path.exists():
        return "reference not found"
    a, b = new_path.read_bytes(), ref_path.read_bytes()
    if hashlib.sha256(a).digest() == hashlib.sha256(b).digest():
        return "IDENTICAL (SHA-256 matches)"
    x, y = json.loads(a), json.loads(b)
    lab = rea = pts = cnt = 0; shift = 0.0
    for k in y:
        if len(x.get(k, [])) != len(y[k]):
            cnt += 1; continue
        for p, q in zip(x[k], y[k]):
            lab += p["label"] != q["label"]; rea += p.get("reason") != q.get("reason")
            if p["points"] != q["points"]:
                pts += 1
                if len(p["points"]) == len(q["points"]):
                    shift = max(shift, float(np.abs(np.array(p["points"]) - np.array(q["points"])).max()))
    return f"differs: frames with other object count {cnt}, labels {lab}, reasons {rea}, polygons {pts} (largest shift {shift:.2f} px)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--handoff", type=Path, required=True)
    ap.add_argument("--crack-types", type=Path, required=True, help="output of src\\crack_types_auto.py")
    ap.add_argument("--scene-max-rate", type=float, default=0.10)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    root = a.root
    out = a.out or root / "results/final_build"
    out.mkdir(parents=True, exist_ok=True)
    res = root / "results"
    ct = a.crack_types if a.crack_types.is_absolute() else root / a.crack_types
    types = json.loads(ct.read_text(encoding="utf-8"))["cracks"]
    m7c = json.loads((a.handoff / "submissions/submission_m7c_crack_scene_plus2.json").read_text(encoding="utf-8"))
    table = pd.read_csv(a.handoff / "scores/module_table.csv")
    t0 = time.time(); report = []

    def save(name, sub, ref, log):
        p = out / f"{name}.json"
        p.write_text(json.dumps(sub, ensure_ascii=False), encoding="utf-8")
        line = f"{name:26s} {compare(p, res / ref) if ref else ''}"
        print(f"[{time.time()-t0:5.0f}s] {line}\n          {log} {counts(sub)}", flush=True)
        report.append((name, line, log))

    s1, l1 = step1(m7c, table, types); save("step1_crack_clean", s1, "submission_m10b_g2_crack43.json", l1)
    s2, l2 = step2(s1, root); save("step2_fill", s2, "submission_m11b_fill_both.json", l2)
    gray = gray_keys(s2, root)
    s3, l3, _ = step3(s2, root, gray); save("step3_gray_hottest", s3, "submission_m12b_gray16.json", l3)
    M = pseudo_tables(s3, root, table)
    s4, l4, A = step4(s3, M); save("step4_inner_spot", s4, "submission_m13b_inner69.json", l4)
    s5, l5 = step5(s4, M); save("step5_flat_g2", s5, "submission_m14a_nox47.json", l5)
    D = scenes(s5, root, gray); D.to_csv(out / "gray_scenes.csv", index=False)
    s6, l6 = step6(s5, M, A, D, a.scene_max_rate); save("final", s6, "submission_m16a_graylow11.json", l6)
    print("\nfinal vs m15a:", compare(out / "final.json", res / "submission_m15a_close37_spot43.json"))
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nwritten under {out}")


if __name__ == "__main__":
    main()
