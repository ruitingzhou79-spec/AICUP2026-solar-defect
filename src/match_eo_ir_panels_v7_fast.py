from pathlib import Path
import json
import math
import itertools

import cv2
import numpy as np


# =========================================================
# Paths
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_ROOT = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "panel_matches_v7_fast"
)

OUTPUT_JSON = (
    OUTPUT_DIR
    / "panel_matches_v7_fast.json"
)


# =========================================================
# Run settings
# =========================================================

# True = 跑全部 1046 組
RUN_ALL = True

# 如果只是測試，可改 False
TARGET_STEMS = [
    "train_0001",
    "train_0007",
    "train_0012",
]


# =========================================================
# Fast-search settings
# =========================================================

# 每張圖最多測多少個 transform
MAX_TRANSFORM_SAMPLES = 5000

RANDOM_SEED = 42


# =========================================================
# Matching parameters
# =========================================================

MATCH_THRESHOLD_FACTOR = 0.45

MIN_SCALE = 0.20
MAX_SCALE = 5.00

# EO / IR 拍攝方向大致一致
MAX_ROTATION_DEG = 20.0

MIN_MATCHES = 2

# best / second best 差太小就標 uncertain
UNCERTAIN_SCORE_GAP = 2.0


# =========================================================
# Score weights
# =========================================================

MATCH_COUNT_WEIGHT = 10.0
GEOMETRY_WEIGHT = 10.0
SIZE_WEIGHT = 5.0
ORDER_WEIGHT = 8.0

CRACK_HOTSPOT_BONUS = 8.0
CRACK_NORMAL_PENALTY = 2.0
NORMAL_HOTSPOT_PENALTY = 1.0


# =========================================================
# IO
# =========================================================

def find_image(dataset, stem):

    folder = (
        DATA_ROOT
        / dataset
        / "images"
    )

    for ext in [
        ".jpg",
        ".jpeg",
        ".png",
        ".JPG",
        ".JPEG",
        ".PNG",
    ]:

        path = folder / f"{stem}{ext}"

        if path.exists():
            return path

    return None


def load_annotation(dataset, stem):

    path = (
        DATA_ROOT
        / dataset
        / "labels"
        / f"{stem}.json"
    )

    if not path.exists():
        return None

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as f:

        return json.load(f)


def get_all_stems():

    eo_label_dir = (
        DATA_ROOT
        / "EO"
        / "labels"
    )

    ir_label_dir = (
        DATA_ROOT
        / "IR"
        / "labels"
    )

    eo = {
        p.stem
        for p in eo_label_dir.glob("*.json")
    }

    ir = {
        p.stem
        for p in ir_label_dir.glob("*.json")
    }

    return sorted(
        eo & ir
    )


# =========================================================
# Panel geometry
# =========================================================

def polygon_center(points):

    pts = np.array(
        points,
        dtype=np.float32
    )

    center = np.mean(
        pts,
        axis=0
    )

    return (
        float(center[0]),
        float(center[1])
    )


def polygon_bbox(points):

    pts = np.array(
        points,
        dtype=np.float32
    )

    xmin = float(
        pts[:, 0].min()
    )

    xmax = float(
        pts[:, 0].max()
    )

    ymin = float(
        pts[:, 1].min()
    )

    ymax = float(
        pts[:, 1].max()
    )

    return (
        xmin,
        ymin,
        xmax,
        ymax
    )


def extract_panels(annotation):

    panels = []

    if annotation is None:
        return panels

    for shape_index, shape in enumerate(
        annotation.get("shapes", [])
    ):

        label = shape.get("label")

        if label not in [
            "solar_panel",
            "crack",
            "hotspot",
        ]:
            continue

        points = shape.get(
            "points",
            []
        )

        if len(points) < 3:
            continue

        cx, cy = polygon_center(
            points
        )

        (
            xmin,
            ymin,
            xmax,
            ymax
        ) = polygon_bbox(
            points
        )

        width = (
            xmax - xmin
        )

        height = (
            ymax - ymin
        )

        aspect_ratio = (
            width
            / max(
                height,
                1e-6
            )
        )

        panels.append({
            "shape_index": shape_index,
            "label": label,
            "points": points,
            "cx": cx,
            "cy": cy,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
        })

    return panels


def panel_centers_array(panels):

    return np.array(
        [
            [
                p["cx"],
                p["cy"]
            ]
            for p in panels
        ],
        dtype=np.float64
    )


# =========================================================
# Similarity transform
# =========================================================

def estimate_similarity_from_two_pairs(
    p1,
    p2,
    q1,
    q2
):

    p1 = np.asarray(
        p1,
        dtype=np.float64
    )

    p2 = np.asarray(
        p2,
        dtype=np.float64
    )

    q1 = np.asarray(
        q1,
        dtype=np.float64
    )

    q2 = np.asarray(
        q2,
        dtype=np.float64
    )

    dp = p2 - p1
    dq = q2 - q1

    norm_p = np.linalg.norm(
        dp
    )

    norm_q = np.linalg.norm(
        dq
    )

    if (
        norm_p < 1e-6
        or norm_q < 1e-6
    ):
        return None

    scale = (
        norm_q
        / norm_p
    )

    if (
        scale < MIN_SCALE
        or scale > MAX_SCALE
    ):
        return None

    angle_p = math.atan2(
        dp[1],
        dp[0]
    )

    angle_q = math.atan2(
        dq[1],
        dq[0]
    )

    theta = (
        angle_q
        - angle_p
    )

    angle_deg = math.degrees(
        theta
    )

    angle_deg = (
        (angle_deg + 180)
        % 360
        - 180
    )

    if abs(
        angle_deg
    ) > MAX_ROTATION_DEG:
        return None

    cos_t = math.cos(
        theta
    )

    sin_t = math.sin(
        theta
    )

    R = np.array(
        [
            [
                cos_t,
                -sin_t
            ],
            [
                sin_t,
                cos_t
            ]
        ],
        dtype=np.float64
    )

    t = (
        q1
        - scale
        * (
            R @ p1
        )
    )

    return {
        "scale": float(
            scale
        ),
        "angle_deg": float(
            angle_deg
        ),
        "R": R,
        "t": t,
    }


def transform_points(
    points,
    transform
):

    return (
        transform["scale"]
        * (
            points
            @ transform["R"].T
        )
        + transform["t"]
    )


# =========================================================
# Matching threshold
# =========================================================

def median_panel_diagonal(
    panels
):

    values = []

    for panel in panels:

        diagonal = math.sqrt(
            panel["width"] ** 2
            + panel["height"] ** 2
        )

        if diagonal > 0:
            values.append(
                diagonal
            )

    if not values:
        return 1.0

    return float(
        np.median(
            values
        )
    )


# =========================================================
# One-to-one nearest matching
# =========================================================

def greedy_nearest_matching(
    transformed_eo,
    ir_points,
    threshold
):

    candidates = []

    for eo_idx, p in enumerate(
        transformed_eo
    ):

        for ir_idx, q in enumerate(
            ir_points
        ):

            distance = float(
                np.linalg.norm(
                    p - q
                )
            )

            if distance <= threshold:

                candidates.append(
                    (
                        distance,
                        eo_idx,
                        ir_idx
                    )
                )

    candidates.sort(
        key=lambda x: x[0]
    )

    used_eo = set()
    used_ir = set()

    matches = []

    for (
        distance,
        eo_idx,
        ir_idx
    ) in candidates:

        if eo_idx in used_eo:
            continue

        if ir_idx in used_ir:
            continue

        used_eo.add(
            eo_idx
        )

        used_ir.add(
            ir_idx
        )

        matches.append({
            "eo_idx": eo_idx,
            "ir_idx": ir_idx,
            "distance": distance,
        })

    return matches


# =========================================================
# Order consistency
# =========================================================

def order_consistency_score(
    matches,
    eo_panels,
    ir_panels
):

    if len(matches) < 2:
        return 0.0

    comparisons = 0
    consistent = 0

    for i in range(
        len(matches)
    ):

        for j in range(
            i + 1,
            len(matches)
        ):

            m1 = matches[i]
            m2 = matches[j]

            eo1 = eo_panels[
                m1["eo_idx"]
            ]

            eo2 = eo_panels[
                m2["eo_idx"]
            ]

            ir1 = ir_panels[
                m1["ir_idx"]
            ]

            ir2 = ir_panels[
                m2["ir_idx"]
            ]

            # horizontal ordering
            eo_dx = (
                eo2["cx"]
                - eo1["cx"]
            )

            ir_dx = (
                ir2["cx"]
                - ir1["cx"]
            )

            if abs(
                eo_dx
            ) > 1e-6:

                comparisons += 1

                if (
                    eo_dx
                    * ir_dx
                    > 0
                ):
                    consistent += 1

            # vertical ordering
            eo_dy = (
                eo2["cy"]
                - eo1["cy"]
            )

            ir_dy = (
                ir2["cy"]
                - ir1["cy"]
            )

            if abs(
                eo_dy
            ) > 1e-6:

                comparisons += 1

                if (
                    eo_dy
                    * ir_dy
                    > 0
                ):
                    consistent += 1

    if comparisons == 0:
        return 0.0

    return (
        consistent
        / comparisons
    )


# =========================================================
# Hybrid score
# =========================================================

def hybrid_score(
    matches,
    eo_panels,
    ir_panels,
    mean_error,
    threshold
):

    if not matches:
        return -1e9

    # -----------------------------------------------------
    # match count
    # -----------------------------------------------------

    match_score = (
        len(matches)
        * MATCH_COUNT_WEIGHT
    )

    # -----------------------------------------------------
    # geometry
    # -----------------------------------------------------

    geometry_quality = max(
        0.0,
        1.0
        - (
            mean_error
            / max(
                threshold,
                1e-6
            )
        )
    )

    geometry_score = (
        geometry_quality
        * GEOMETRY_WEIGHT
    )

    # -----------------------------------------------------
    # aspect-ratio similarity
    # -----------------------------------------------------

    size_scores = []

    for match in matches:

        eo = eo_panels[
            match["eo_idx"]
        ]

        ir = ir_panels[
            match["ir_idx"]
        ]

        direct_diff = abs(
            eo["aspect_ratio"]
            - ir["aspect_ratio"]
        )

        reciprocal_diff = abs(
            eo["aspect_ratio"]
            - (
                1.0
                / max(
                    ir["aspect_ratio"],
                    1e-6
                )
            )
        )

        diff = min(
            direct_diff,
            reciprocal_diff
        )

        similarity = max(
            0.0,
            1.0 - diff
        )

        size_scores.append(
            similarity
        )

    if size_scores:

        size_score = (
            float(
                np.mean(
                    size_scores
                )
            )
            * SIZE_WEIGHT
        )

    else:

        size_score = 0.0

    # -----------------------------------------------------
    # defect consistency
    # -----------------------------------------------------

    defect_score = 0.0

    for match in matches:

        eo_label = (
            eo_panels[
                match["eo_idx"]
            ]["label"]
        )

        ir_label = (
            ir_panels[
                match["ir_idx"]
            ]["label"]
        )

        if (
            eo_label == "crack"
            and ir_label == "hotspot"
        ):

            defect_score += (
                CRACK_HOTSPOT_BONUS
            )

        elif (
            eo_label == "crack"
            and ir_label == "solar_panel"
        ):

            defect_score -= (
                CRACK_NORMAL_PENALTY
            )

        elif (
            eo_label == "solar_panel"
            and ir_label == "hotspot"
        ):

            defect_score -= (
                NORMAL_HOTSPOT_PENALTY
            )

    # -----------------------------------------------------
    # order consistency
    # -----------------------------------------------------

    order_quality = (
        order_consistency_score(
            matches,
            eo_panels,
            ir_panels
        )
    )

    order_score = (
        order_quality
        * ORDER_WEIGHT
    )

    total_score = (
        match_score
        + geometry_score
        + size_score
        + defect_score
        + order_score
    )

    return float(
        total_score
    )


# =========================================================
# Evaluate candidate transform
# =========================================================

def evaluate_transform(
    transform,
    eo_points,
    ir_points,
    eo_panels,
    ir_panels,
    threshold
):

    transformed_eo = (
        transform_points(
            eo_points,
            transform
        )
    )

    matches = (
        greedy_nearest_matching(
            transformed_eo,
            ir_points,
            threshold
        )
    )

    if matches:

        errors = [
            m["distance"]
            for m in matches
        ]

        mean_error = float(
            np.mean(
                errors
            )
        )

        max_error = float(
            np.max(
                errors
            )
        )

    else:

        mean_error = float(
            "inf"
        )

        max_error = float(
            "inf"
        )

    score = hybrid_score(
        matches,
        eo_panels,
        ir_panels,
        mean_error,
        threshold
    )

    return {
        "matches": matches,
        "transformed_eo": transformed_eo,
        "match_count": len(
            matches
        ),
        "mean_error": mean_error,
        "max_error": max_error,
        "score": score,
    }


# =========================================================
# Candidate deduplication
# =========================================================

def correspondence_signature(
    matches
):

    pairs = [
        (
            int(
                m["eo_idx"]
            ),
            int(
                m["ir_idx"]
            )
        )
        for m in matches
    ]

    pairs.sort()

    return tuple(
        pairs
    )


# =========================================================
# FAST V7 search
# =========================================================

def find_best_v7_fast_transform(
    eo_panels,
    ir_panels
):

    eo_points = (
        panel_centers_array(
            eo_panels
        )
    )

    ir_points = (
        panel_centers_array(
            ir_panels
        )
    )

    if (
        len(eo_points) < 2
        or len(ir_points) < 2
    ):
        return None

    threshold = (
        median_panel_diagonal(
            ir_panels
        )
        * MATCH_THRESHOLD_FACTOR
    )

    eo_pairs = list(
        itertools.combinations(
            range(
                len(eo_points)
            ),
            2
        )
    )

    ir_pairs = list(
        itertools.combinations(
            range(
                len(ir_points)
            ),
            2
        )
    )

    total_possible = (
        len(eo_pairs)
        * len(ir_pairs)
    )

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    # =====================================================
    # Small case:
    # exhaustive search
    # =====================================================

    if (
        total_possible
        <= MAX_TRANSFORM_SAMPLES
    ):

        pair_combinations = [
            (
                eo_pair,
                ir_pair
            )
            for eo_pair
            in eo_pairs
            for ir_pair
            in ir_pairs
        ]

        sampled_count = (
            total_possible
        )

        search_mode = (
            "exhaustive"
        )

    # =====================================================
    # Large case:
    # random sampling
    # =====================================================

    else:

        sampled = set()

        while (
            len(sampled)
            < MAX_TRANSFORM_SAMPLES
        ):

            eo_index = int(
                rng.integers(
                    0,
                    len(eo_pairs)
                )
            )

            ir_index = int(
                rng.integers(
                    0,
                    len(ir_pairs)
                )
            )

            sampled.add(
                (
                    eo_index,
                    ir_index
                )
            )

        pair_combinations = [
            (
                eo_pairs[
                    eo_index
                ],
                ir_pairs[
                    ir_index
                ]
            )
            for (
                eo_index,
                ir_index
            )
            in sampled
        ]

        sampled_count = (
            len(
                pair_combinations
            )
        )

        search_mode = (
            "random"
        )

    # =====================================================
    # Evaluate candidates
    # =====================================================

    unique_candidates = {}

    raw_candidate_count = 0

    for (
        eo_pair,
        ir_pair
    ) in pair_combinations:

        eo_i, eo_j = (
            eo_pair
        )

        ir_i, ir_j = (
            ir_pair
        )

        p1 = eo_points[
            eo_i
        ]

        p2 = eo_points[
            eo_j
        ]

        q1 = ir_points[
            ir_i
        ]

        q2 = ir_points[
            ir_j
        ]

        transform = (
            estimate_similarity_from_two_pairs(
                p1,
                p2,
                q1,
                q2
            )
        )

        if transform is None:
            continue

        evaluation = (
            evaluate_transform(
                transform,
                eo_points,
                ir_points,
                eo_panels,
                ir_panels,
                threshold
            )
        )

        if (
            evaluation[
                "match_count"
            ]
            < MIN_MATCHES
        ):
            continue

        raw_candidate_count += 1

        signature = (
            correspondence_signature(
                evaluation[
                    "matches"
                ]
            )
        )

        candidate = {
            "transform": transform,
            "evaluation": evaluation,
            "threshold": threshold,
            "score": evaluation[
                "score"
            ],
            "signature": signature,
        }

        # same correspondence:
        # only keep best transform
        if (
            signature
            not in unique_candidates
        ):

            unique_candidates[
                signature
            ] = candidate

        elif (
            candidate[
                "score"
            ]
            >
            unique_candidates[
                signature
            ][
                "score"
            ]
        ):

            unique_candidates[
                signature
            ] = candidate

    if not unique_candidates:
        return None

    candidates = list(
        unique_candidates.values()
    )

    candidates.sort(
        key=lambda x: x[
            "score"
        ],
        reverse=True
    )

    best = candidates[0]

    if len(
        candidates
    ) > 1:

        second = (
            candidates[1]
        )

        second_score = (
            second[
                "score"
            ]
        )

        score_gap = (
            best[
                "score"
            ]
            - second_score
        )

    else:

        second_score = None

        score_gap = float(
            "inf"
        )

    best[
        "second_best_score"
    ] = second_score

    best[
        "score_gap"
    ] = float(
        score_gap
    )

    best[
        "uncertain"
    ] = (
        score_gap
        < UNCERTAIN_SCORE_GAP
    )

    best[
        "raw_candidate_count"
    ] = int(
        raw_candidate_count
    )

    best[
        "unique_hypothesis_count"
    ] = int(
        len(
            candidates
        )
    )

    best[
        "total_possible_transforms"
    ] = int(
        total_possible
    )

    best[
        "sampled_transforms"
    ] = int(
        sampled_count
    )

    best[
        "search_mode"
    ] = (
        search_mode
    )

    return best


# =========================================================
# Visualization
# =========================================================

def draw_panel_matches(
    image,
    panels,
    matches
):

    output = (
        image.copy()
    )

    lookup = {}

    for match_id, match in enumerate(
        matches
    ):

        lookup[
            match[
                "eo_idx"
            ]
        ] = (
            match_id
        )

    # 此函數後面 EO / IR 分開處理，
    # 所以不直接用這個 lookup。
    return output


def draw_side(
    image,
    panels,
    matches,
    side
):

    output = (
        image.copy()
    )

    lookup = {}

    for match_id, match in enumerate(
        matches
    ):

        if side == "EO":

            idx = match[
                "eo_idx"
            ]

        else:

            idx = match[
                "ir_idx"
            ]

        lookup[
            idx
        ] = match_id

    for idx, panel in enumerate(
        panels
    ):

        pts = np.array(
            panel[
                "points"
            ],
            dtype=np.int32
        )

        if idx in lookup:

            color = (
                0,
                255,
                0
            )

            text = (
                f"M{lookup[idx]}"
            )

        else:

            color = (
                0,
                0,
                255
            )

            text = "X"

        cv2.polylines(
            output,
            [pts],
            True,
            color,
            3
        )

        cx = int(
            panel[
                "cx"
            ]
        )

        cy = int(
            panel[
                "cy"
            ]
        )

        cv2.putText(
            output,
            text,
            (
                cx - 22,
                cy
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            3
        )

        if (
            panel[
                "label"
            ]
            != "solar_panel"
        ):

            cv2.putText(
                output,
                panel[
                    "label"
                ],
                (
                    cx - 35,
                    cy - 32
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (
                    0,
                    0,
                    255
                ),
                2
            )

    return output


def draw_mapped_centers(
    image,
    mapped_centers
):

    output = (
        image.copy()
    )

    for idx, point in enumerate(
        mapped_centers
    ):

        x = int(
            point[0]
        )

        y = int(
            point[1]
        )

        if (
            0 <= x
            < output.shape[1]
            and
            0 <= y
            < output.shape[0]
        ):

            cv2.circle(
                output,
                (
                    x,
                    y
                ),
                7,
                (
                    255,
                    0,
                    255
                ),
                -1
            )

            cv2.putText(
                output,
                f"E{idx}",
                (
                    x + 8,
                    y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (
                    255,
                    0,
                    255
                ),
                1
            )

    return output


def add_status_text(
    image,
    best
):

    output = (
        image.copy()
    )

    second_score = (
        best[
            "second_best_score"
        ]
    )

    lines = [
        (
            f"Score: "
            f"{best['score']:.2f}"
        ),

        (
            "Second: "
            + (
                f"{second_score:.2f}"
                if second_score
                is not None
                else "N/A"
            )
        ),

        (
            f"Gap: "
            f"{best['score_gap']:.2f}"
        ),

        (
            f"Uncertain: "
            f"{best['uncertain']}"
        ),

        (
            f"Mode: "
            f"{best['search_mode']}"
        ),

        (
            f"Tested: "
            f"{best['sampled_transforms']}"
        ),
    ]

    y = 30

    for line in lines:

        cv2.putText(
            output,
            line,
            (
                15,
                y
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (
                255,
                255,
                0
            ),
            2
        )

        y += 26

    return output


def resize_same_height(
    image1,
    image2
):

    h1, w1 = (
        image1.shape[:2]
    )

    h2, w2 = (
        image2.shape[:2]
    )

    target_h = min(
        h1,
        h2
    )

    image1 = cv2.resize(
        image1,
        (
            int(
                w1
                * target_h
                / h1
            ),
            target_h
        )
    )

    image2 = cv2.resize(
        image2,
        (
            int(
                w2
                * target_h
                / h2
            ),
            target_h
        )
    )

    return (
        image1,
        image2
    )


# =========================================================
# Main
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    if RUN_ALL:

        stems = (
            get_all_stems()
        )

    else:

        stems = (
            TARGET_STEMS
        )

    print(
        f"Total image pairs to process: "
        f"{len(stems)}"
    )

    all_results = []

    high_confidence_count = 0
    uncertain_count = 0
    failed_count = 0

    for number, stem in enumerate(
        stems,
        start=1
    ):

        print()
        print(
            f"[{number}/{len(stems)}] "
            f"{stem}"
        )

        eo_annotation = (
            load_annotation(
                "EO",
                stem
            )
        )

        ir_annotation = (
            load_annotation(
                "IR",
                stem
            )
        )

        eo_panels = (
            extract_panels(
                eo_annotation
            )
        )

        ir_panels = (
            extract_panels(
                ir_annotation
            )
        )

        best = (
            find_best_v7_fast_transform(
                eo_panels,
                ir_panels
            )
        )

        if best is None:

            print(
                "  No valid transform."
            )

            failed_count += 1

            all_results.append({
                "stem": stem,
                "status": "failed",
                "eo_panel_count": len(
                    eo_panels
                ),
                "ir_panel_count": len(
                    ir_panels
                ),
            })

            continue

        transform = (
            best[
                "transform"
            ]
        )

        evaluation = (
            best[
                "evaluation"
            ]
        )

        matches = (
            evaluation[
                "matches"
            ]
        )

        if best[
            "uncertain"
        ]:

            status = (
                "uncertain"
            )

            uncertain_count += 1

        else:

            status = (
                "high_confidence"
            )

            high_confidence_count += 1

        print(
            f"  matched="
            f"{evaluation['match_count']}"
            f" score="
            f"{best['score']:.2f}"
            f" gap="
            f"{best['score_gap']:.2f}"
            f" uncertain="
            f"{best['uncertain']}"
            f" mode="
            f"{best['search_mode']}"
            f" tested="
            f"{best['sampled_transforms']}"
        )

        json_matches = []

        for match_id, match in enumerate(
            matches
        ):

            eo_panel = (
                eo_panels[
                    match[
                        "eo_idx"
                    ]
                ]
            )

            ir_panel = (
                ir_panels[
                    match[
                        "ir_idx"
                    ]
                ]
            )

            json_matches.append({
                "match_id": (
                    match_id
                ),

                "eo_panel_index": (
                    match[
                        "eo_idx"
                    ]
                ),

                "ir_panel_index": (
                    match[
                        "ir_idx"
                    ]
                ),

                "eo_shape_index": (
                    eo_panel[
                        "shape_index"
                    ]
                ),

                "ir_shape_index": (
                    ir_panel[
                        "shape_index"
                    ]
                ),

                "eo_label": (
                    eo_panel[
                        "label"
                    ]
                ),

                "ir_label": (
                    ir_panel[
                        "label"
                    ]
                ),

                "distance": float(
                    match[
                        "distance"
                    ]
                ),
            })

        result = {
            "stem": stem,

            "status": status,

            "eo_panel_count": len(
                eo_panels
            ),

            "ir_panel_count": len(
                ir_panels
            ),

            "matched_count": int(
                evaluation[
                    "match_count"
                ]
            ),

            "hybrid_score": float(
                best[
                    "score"
                ]
            ),

            "second_best_score": (
                float(
                    best[
                        "second_best_score"
                    ]
                )
                if best[
                    "second_best_score"
                ]
                is not None
                else None
            ),

            "score_gap": float(
                best[
                    "score_gap"
                ]
            ),

            "uncertain": bool(
                best[
                    "uncertain"
                ]
            ),

            "search_mode": (
                best[
                    "search_mode"
                ]
            ),

            "total_possible_transforms": int(
                best[
                    "total_possible_transforms"
                ]
            ),

            "sampled_transforms": int(
                best[
                    "sampled_transforms"
                ]
            ),

            "raw_candidate_count": int(
                best[
                    "raw_candidate_count"
                ]
            ),

            "unique_hypothesis_count": int(
                best[
                    "unique_hypothesis_count"
                ]
            ),

            "mean_error": float(
                evaluation[
                    "mean_error"
                ]
            ),

            "max_error": float(
                evaluation[
                    "max_error"
                ]
            ),

            "transform": {
                "scale": float(
                    transform[
                        "scale"
                    ]
                ),

                "angle_deg": float(
                    transform[
                        "angle_deg"
                    ]
                ),

                "tx": float(
                    transform[
                        "t"
                    ][0]
                ),

                "ty": float(
                    transform[
                        "t"
                    ][1]
                ),
            },

            "matches": (
                json_matches
            ),
        }

        all_results.append(
            result
        )

        # =================================================
        # Visualization
        # =================================================

        eo_path = (
            find_image(
                "EO",
                stem
            )
        )

        ir_path = (
            find_image(
                "IR",
                stem
            )
        )

        if (
            eo_path is not None
            and ir_path is not None
        ):

            eo_image = cv2.imread(
                str(
                    eo_path
                )
            )

            ir_image = cv2.imread(
                str(
                    ir_path
                )
            )

            eo_vis = (
                draw_side(
                    eo_image,
                    eo_panels,
                    matches,
                    "EO"
                )
            )

            ir_vis = (
                draw_side(
                    ir_image,
                    ir_panels,
                    matches,
                    "IR"
                )
            )

            ir_vis = (
                draw_mapped_centers(
                    ir_vis,
                    evaluation[
                        "transformed_eo"
                    ]
                )
            )

            ir_vis = (
                add_status_text(
                    ir_vis,
                    best
                )
            )

            (
                eo_vis,
                ir_vis
            ) = resize_same_height(
                eo_vis,
                ir_vis
            )

            combined = cv2.hconcat(
                [
                    eo_vis,
                    ir_vis
                ]
            )

            output_path = (
                OUTPUT_DIR
                / (
                    f"{stem}"
                    f"_matched_v7_fast.jpg"
                )
            )

            cv2.imwrite(
                str(
                    output_path
                ),
                combined
            )

    # =====================================================
    # Save JSON
    # =====================================================

    with open(
        OUTPUT_JSON,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            all_results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print()
    print("=" * 70)
    print(
        "V7-fast complete"
    )
    print("=" * 70)

    print(
        f"Total: "
        f"{len(stems)}"
    )

    print(
        f"High confidence: "
        f"{high_confidence_count}"
    )

    print(
        f"Uncertain: "
        f"{uncertain_count}"
    )

    print(
        f"Failed: "
        f"{failed_count}"
    )

    print()

    print(
        f"Output folder:\n"
        f"{OUTPUT_DIR}"
    )

    print()

    print(
        f"JSON:\n"
        f"{OUTPUT_JSON}"
    )


if __name__ == "__main__":
    main()