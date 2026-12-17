"""Small synthetic-ZIP regression checks; no original data is changed."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from aicup.ir_external_data import prepare


def image_bytes(color: tuple[int, int, int]) -> bytes:
    stream = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(stream, format="PNG")
    return stream.getvalue()


class ExternalDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.scratch_root = (REPO_ROOT / ".runtime" / "ir_hotspot_tests").resolve()
        self.scratch_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(dir=self.scratch_root, prefix="external_")
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(self.scratch_root))
        self.source = self.root / "source"
        self.source.mkdir()

    def tearDown(self) -> None:
        # Check the resolved recursive-cleanup target before TemporaryDirectory removes it.
        self.assertTrue(self.root.resolve().is_relative_to(self.scratch_root))
        self.assertNotEqual(self.root.resolve(), self.scratch_root)
        self.temporary.cleanup()

    def make_archives(self, ism: list[tuple[str, str, int]] | None = None,
                      pvf: list[tuple[str, int]] | None = None) -> None:
        if ism is None:
            ism = [("images/normal.png", "No-Anomaly", 10), ("images/hot.png", "Hot-Spot", 50)]
        with zipfile.ZipFile(self.source / "2020-02-14_InfraredSolarModules.zip", "w") as source:
            metadata = {str(index): {"image_filepath": path, "anomaly_class": label}
                        for index, (path, label, _) in enumerate(ism)}
            source.writestr("InfraredSolarModules/module_metadata.json", json.dumps(metadata))
            for path, _, value in ism:
                source.writestr("InfraredSolarModules/" + path, image_bytes((value, value, value)))
        with zipfile.ZipFile(self.source / "PVF-10.zip", "w") as source:
            for path, value in pvf or []:
                source.writestr("PVF-10/" + path, image_bytes((value, 0, 0)))

    def run_prepare(self) -> tuple[dict, list[dict]]:
        summary = prepare(out=self.root / "output", archive_dir=self.source, val_fraction=0.5)
        rows = [json.loads(line) for line in (self.root / "output" / "records.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        return summary, rows

    def test_numeric_prefixes_and_resized_versions(self) -> None:
        self.make_archives(pvf=[
            ("PVF_10_Ori/train/05hot cell/DJI_20230222130057_0210_T_000001.tif", 30),
            ("PVF_10_Ori/test/09hot cell/DJI_20230222130058_0211_T_000001.tif", 31),
            ("PVF_10_Ori/test/10healthy panel/DJI_20230222130059_0212_T_000001.tif", 40),
            ("PVF_10_112x112/train/05hot cell/DJI_20230222130057_0210_T_000001.png", 30),
        ])
        summary, rows = self.run_prepare()
        pvf_rows = [row for row in rows if row["dataset"] == "pvf10"]
        self.assertEqual(len(pvf_rows), 3)
        self.assertEqual([row["label"] for row in pvf_rows if row["source_class"] == "hot cell"], [1, 1])
        self.assertEqual(summary["datasets"]["pvf10"]["excluded_variant_image_counts"], {"PVF_10_112x112": 1})

    def test_duplicates_join_frames_and_conflicting_labels_are_excluded(self) -> None:
        self.make_archives(ism=[
            ("images/normal.png", "No-Anomaly", 10),
            ("images/hot_a.png", "Hot-Spot", 50),
            ("images/hot_b.png", "Hot-Spot", 50),
            ("images/conflict_a.png", "Hot-Spot", 100),
            ("images/conflict_b.png", "No-Anomaly", 100),
            ("images/crack.png", "Cracking", 200),
        ], pvf=[
            ("PVF_10_Ori/train/05hot cell/DJI_20230222130057_0210_T_000001.tif", 30),
            ("PVF_10_Ori/test/10healthy panel/DJI_20230222130057_0210_T_000002.tif", 40),
            ("PVF_10_Ori/test/09hot cell/DJI_20230222130058_0211_T_000001.tif", 30),
            ("PVF_10_Ori/train/10healthy panel/DJI_20230222130058_0211_T_000002.tif", 41),
        ])
        summary, rows = self.run_prepare()
        self.assertEqual(summary["duplicate_images_removed"], 2)
        self.assertEqual(summary["conflicting_images_excluded"], 2)
        self.assertEqual(len(rows), 5)
        pvf_rows = [row for row in rows if row["dataset"] == "pvf10"]
        self.assertEqual(len({row["group"] for row in pvf_rows}), 1)
        self.assertEqual(len({row["split"] for row in pvf_rows}), 1)
        self.assertNotIn("Cracking", {row["source_class"] for row in rows})
        self.assertEqual(len({row["pixel_sha256"] for row in rows}), len(rows))

    def test_archive_member_paths_cannot_escape_output(self) -> None:
        self.make_archives(ism=[("../../escape.png", "Hot-Spot", 50)])
        _, rows = self.run_prepare()
        self.assertEqual(len(rows), 1)
        output = (self.root / "output").resolve()
        image = (output / rows[0]["path"]).resolve()
        self.assertTrue(image.is_relative_to(output))
        self.assertTrue(image.is_file())
        self.assertNotIn("..", Path(rows[0]["path"]).parts)
        self.assertFalse((self.root / "escape.png").exists())

    def test_unexpected_pvf_layout_is_rejected(self) -> None:
        self.make_archives(pvf=[("../../escape.png", 30)])
        with self.assertRaisesRegex(ValueError, "Unexpected PVF image layout"):
            self.run_prepare()
        self.assertFalse((self.root / "escape.png").exists())

    def test_repeated_preparation_has_identical_manifest(self) -> None:
        self.make_archives()
        _, first = self.run_prepare()
        _, second = self.run_prepare()
        self.assertEqual(first, second)
        for row in first:
            self.assertTrue((self.root / "output" / row["path"]).is_file())
        train_groups = {row["group"] for row in first if row["split"] == "train"}
        val_groups = {row["group"] for row in first if row["split"] == "val"}
        self.assertFalse(train_groups & val_groups)


if __name__ == "__main__":
    unittest.main(verbosity=2)
