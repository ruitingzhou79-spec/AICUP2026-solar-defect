"""Decode YOLO class IDs from checkpoint metadata, never from assumed ID order."""
from collections.abc import Mapping, Sequence

VALID = frozenset(("solar_panel", "crack", "hotspot"))


def detection_label(names, class_id, modality):
    if modality not in ("EO", "IR"):
        raise ValueError(f"Unknown modality: {modality}")
    idx = int(class_id)
    if isinstance(names, Mapping):
        label = names.get(idx, names.get(str(idx)))
    elif isinstance(names, Sequence) and not isinstance(names, str) and 0 <= idx < len(names):
        label = names[idx]
    else:
        label = None
    if label not in VALID:
        raise ValueError(f"Unsupported class {idx}: {label!r}; check checkpoint names")
    if (modality == "EO" and label == "hotspot") or (modality == "IR" and label == "crack"):
        return None
    return label
