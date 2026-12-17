"""Root-cause text for predicted anomalies (Phase 0 decision: zero-cost cross-modal rule).

Representative sentences = highest count-weighted mean BERTScore within each family
(bert-base-chinese, layer 8; outputs/phase0/05_reasons/bertscore.json).

Rule (pair level, no registration needed):
    crack   -> C1_deep          if the IR image of the same pair has a hotspot, else C2_surface
    hotspot -> H1_module_crack  if the EO image of the same pair has a crack,   else H2_internal
"""
from __future__ import annotations

SINGLE_BEST = {
    "crack": "該模組板破損，裂縫波及內部導電結構。",
    "hotspot": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。",
}

FAMILY_REP = {
    "C1_deep": "模組板破裂，破損已延伸並影響導電路徑。",
    "C2_surface": "模組面板有局部實體損傷，表面已破損。",
    "H1_module_crack": "推測為模組板破裂造成導電路徑受損及局部電阻增加，進而產生異常發熱。",
    "H2_internal": "研判為模組內部隱裂或電性異常，使局部電阻上升而產生異常發熱。",
    "H3_bypass_string": "推測可能旁路二極體導通/異常或部分電池串工作異常。",
    "H4_cell_crack": "電池片局部溫度異常，疑似裂紋損害導電路徑，電阻上升而發熱。",
}


def family_of(label: str, reason: str) -> str:
    """Cause family of a training reason (keyword rules, identical to Phase 0 p0_5_reasons.py)."""
    import re

    r = reason or ""
    if label == "crack":
        if re.search(r"導電|電流|電性|通路|導通|不僅止於表面|並非單純|貫穿|深及|內部", r):
            return "C1_deep"
        return "C2_surface"
    if re.search(r"旁路", r) or (re.search(r"電池串|整串|條狀", r) and not re.search(r"裂", r)):
        return "H3_bypass_string"
    if re.search(r"電池片|單片電池|該片電池", r) and "裂紋" in r:
        return "H4_cell_crack"
    if re.search(r"隱裂|微裂|電性|接觸", r) and "模組板" not in r:
        return "H2_internal"
    if re.search(r"破裂|破損|裂損|龜裂|碎裂|裂開", r):
        return "H1_module_crack"
    return "H2_internal"


def local_text_proxy(gts: dict, train_root=None) -> dict:
    """Give every anomaly GT a 'category' (its keyword family) and return proxy reference
    descriptions {family: all distinct training reasons of that family}. The official categories
    and references are hidden, so local F1_TEXT is only indicative."""
    from aicup.data import TRAIN_ROOT, load_annotation, stems

    root = train_root or TRAIN_ROOT
    refs: dict[str, set] = {}
    for s in stems(root):
        for m in ("EO", "IR"):
            for sh in load_annotation(s, m, root).shapes:
                if sh.label != "solar_panel" and sh.reason:
                    refs.setdefault(family_of(sh.label, sh.reason), set()).add(sh.reason.strip())
    for objs in gts.values():
        for o in objs:
            if o["label"] != "solar_panel":
                o["category"] = family_of(o["label"], o.get("reason"))
    return {k: sorted(v) for k, v in refs.items()}


def reason_for(label: str, partner_has_anomaly: bool | None, mode: str = "cue") -> str:
    """mode 'single' = one sentence per class; 'cue' = cross-modal rule (falls back to single)."""
    if mode == "single" or partner_has_anomaly is None:
        return SINGLE_BEST[label]
    if label == "crack":
        return FAMILY_REP["C1_deep" if partner_has_anomaly else "C2_surface"]
    return FAMILY_REP["H1_module_crack" if partner_has_anomaly else "H2_internal"]
