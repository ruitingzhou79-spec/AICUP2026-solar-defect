from pathlib import Path
import json
import math

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

BASE_JSON = (
    ROOT
    / r"results\submission_final_hybrid_v1.json"
)

EO_TEST_DIR = (
    ROOT
    / r"test\EO\image"
)

NEW_EO_MODEL = (
    ROOT
    / r"runs\segment\results\EO_domain_training\crack_domain_ft_v1\weights\best.pt"
)

OUTPUT_JSON = (
    ROOT
    / r"results\submission_final_hybrid_v2_eodomain.json"
)

CONF = 0.25

CRACK_REASON = (
    "影像中可見太陽能模組裂痕與局部結構損傷，"
    "研判可能由外力撞擊造成，並導致表面結構損傷。"
)

EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}


def sanitize_polygon(points):
    out = []

    for p in points or []:
        if (
            isinstance(p, (list, tuple))
            and len(p) == 2
        ):
            try:
                x = float(p[0])
                y = float(p[1])

                if (
                    math.isfinite(x)
                    and math.isfinite(y)
                ):
                    out.append(
                        [x, y]
                    )

            except Exception:
                pass

    return out


def get_image_path(folder, filename):
    p = folder / filename

    if p.exists():
        return p

    stem = Path(
        filename
    ).stem

    for ext in EXTS:
        q = folder / f"{stem}{ext}"

        if q.exists():
            return q

    return None


def extract_cracks(result):
    cracks = []

    if result.boxes is None:
        return cracks

    for i in range(
        len(result.boxes)
    ):
        cid = int(
            result.boxes.cls[
                i
            ].item()
        )

        label = str(
            result.names[
                cid
            ]
        ).strip().lower()

        if label != "crack":
            continue

        conf = float(
            result.boxes.conf[
                i
            ].item()
        )

        points = []

        if (
            result.masks is not None
            and result.masks.xy is not None
            and i
            < len(result.masks.xy)
        ):
            points = (
                sanitize_polygon(
                    result.masks.xy[
                        i
                    ].tolist()
                )
            )

        if len(points) < 3:
            x1, y1, x2, y2 = [
                float(v)
                for v
                in result.boxes.xyxy[
                    i
                ].tolist()
            ]

            points = [
                [x1, y1],
                [x2, y1],
                [x2, y2],
                [x1, y2],
            ]

        cracks.append(
            {
                "label":
                    "crack",

                "confidence":
                    conf,

                "points":
                    points,

                "reason":
                    CRACK_REASON,
            }
        )

    return cracks


def count_classes(data):
    counts = {
        "solar_panel": 0,
        "hotspot": 0,
        "crack": 0,
    }

    eo = {
        "solar_panel": 0,
        "hotspot": 0,
        "crack": 0,
    }

    ir = {
        "solar_panel": 0,
        "hotspot": 0,
        "crack": 0,
    }

    for key, objects in data.items():
        modality = (
            eo
            if "/EO/" in key
            else ir
        )

        for obj in objects:
            label = str(
                obj.get(
                    "label",
                    "",
                )
            ).strip().lower()

            if label in counts:
                counts[
                    label
                ] += 1

                modality[
                    label
                ] += 1

    return counts, eo, ir


def main():
    for p in [
        BASE_JSON,
        EO_TEST_DIR,
        NEW_EO_MODEL,
    ]:
        if not p.exists():
            raise FileNotFoundError(
                p
            )

    data = json.loads(
        BASE_JSON.read_text(
            encoding="utf-8"
        )
    )

    before, before_eo, before_ir = (
        count_classes(
            data
        )
    )

    print(
        "=" * 84
    )

    print(
        "EO DOMAIN MODEL SUBMISSION"
    )

    print(
        "=" * 84
    )

    print(
        "Base:",
        BASE_JSON
    )

    print(
        "EO model:",
        NEW_EO_MODEL
    )

    print(
        "Confidence:",
        CONF
    )

    print()

    print(
        "Before:",
        before
    )

    print(
        "Before EO:",
        before_eo
    )

    print(
        "Before IR:",
        before_ir
    )

    print()
    print(
        "Loading EO domain-finetuned model..."
    )

    model = YOLO(
        str(
            NEW_EO_MODEL
        )
    )

    eo_keys = sorted(
        key
        for key
        in data.keys()
        if key.startswith(
            "test/EO/image/"
        )
    )

    total_new_cracks = 0
    images_with_crack = 0

    for index, key in enumerate(
        eo_keys,
        start=1,
    ):
        filename = Path(
            key
        ).name

        image_path = (
            get_image_path(
                EO_TEST_DIR,
                filename,
            )
        )

        if image_path is None:
            raise FileNotFoundError(
                filename
            )

        # Keep every non-crack object
        # exactly as it was in the v1 submission.
        kept_objects = [
            obj
            for obj
            in data[
                key
            ]
            if str(
                obj.get(
                    "label",
                    "",
                )
            ).strip().lower()
            != "crack"
        ]

        result = model.predict(
            source=str(
                image_path
            ),
            conf=CONF,
            verbose=False,
        )[0]

        cracks = (
            extract_cracks(
                result
            )
        )

        kept_objects.extend(
            cracks
        )

        data[
            key
        ] = kept_objects

        total_new_cracks += len(
            cracks
        )

        if cracks:
            images_with_crack += 1

        if (
            index % 100 == 0
            or index
            == len(eo_keys)
        ):
            print(
                f"[{index}/"
                f"{len(eo_keys)}]"
            )

    after, after_eo, after_ir = (
        count_classes(
            data
        )
    )

    OUTPUT_JSON.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_JSON.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            separators=(
                ",",
                ":",
            ),
        )

    size_mb = (
        OUTPUT_JSON.stat().st_size
        / 1024
        / 1024
    )

    print()
    print(
        "=" * 84
    )

    print(
        "SUBMISSION COMPLETE"
    )

    print(
        "=" * 84
    )

    print(
        "EO images:",
        len(eo_keys)
    )

    print(
        "New EO cracks:",
        total_new_cracks
    )

    print(
        "EO images with crack:",
        images_with_crack
    )

    print()

    print(
        "After:",
        after
    )

    print(
        "After EO:",
        after_eo
    )

    print(
        "After IR:",
        after_ir
    )

    print(
        f"File size MB: "
        f"{size_mb:.2f}"
    )

    print()

    print(
        "Saved:"
    )

    print(
        OUTPUT_JSON
    )


if __name__ == "__main__":
    main()
