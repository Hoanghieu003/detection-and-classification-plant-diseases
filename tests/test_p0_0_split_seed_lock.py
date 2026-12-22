"""CPU unit tests for `P0-0` Split-Seed Leakage prevention & `RUN-0012` split-drift parity guards.

Verifies:
1. `DATASET_SPLIT_SEED == 42` is locked across `src/config.py`, `src/dataset.py`, `src/multi_seed.py`,
   `src/stage2_ablation.py`, and `src/c2_hier_probe.py`.
2. `build_standardized_benchmark` stamps `"split_seed"` and `"split_fingerprints"` (SHA-256 per split)
   into `dataset_summary.json`, and `load_cached_dataset_stats` immediately blocks `split_seed != 42`,
   missing `split_seed`, or tampered image lists.
3. `prepare_plantdoc`, `prepare_tomato_village`, and `prepare_all_benchmarks` raise `RuntimeError`
   when `strict=True` on contaminated `split_seed != 42` caches and automatically `force_rebuild=True`
   back to `split_seed = 42` when `strict=False`.
4. `run_multi_seed_suite(seeds=[123])` (and `seeds=[2026]`) strictly calls
   `prepare_all_benchmarks(..., seed=42)` — never `seed_list[0]` or `model_seed`.
5. `verify_seed42_val_against_run0012_reference` in `src/multi_seed.py` blocks any `> 1e-3` (0.1 pp)
   `mAP@50` drift on `{A, B, C, C2_bg}` for `seed=42` (`smoke_test=False`, `val`).
"""

import ast
import copy
import inspect
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
import pandas as pd

import src
from src.config import DATASET_SPLIT_SEED, DEFAULT_DRIVE_PROJECT_DIR, atomic_write_json
from src.dataset import (
    SplitSeedMismatchError,
    build_standardized_benchmark,
    compute_split_fingerprints,
    is_dataset_ready,
    load_cached_dataset_stats,
    prepare_all_benchmarks,
    prepare_coffeeleaf_co,
    prepare_fieldplant,
    prepare_plantdoc,
    prepare_tomato_village,
    stratified_image_split,
)
import src.multi_seed as ms_mod
from src.multi_seed import (
    run_multi_seed_experiment,
    run_multi_seed_suite,
    verify_seed42_val_against_run0012_reference,
)


class TestP00SplitSeedLock(unittest.TestCase):
    def _create_raw_dummy_images(self, folder: str, count: int = 6) -> list:
        os.makedirs(folder, exist_ok=True)
        recs = []
        for i in range(count):
            img = np.full((64, 64, 3), 30 + i * 25, dtype=np.uint8)
            img[10:50, 10:50] = (10 + i * 10, 180 - i * 10, 90)
            p = os.path.join(folder, f"raw_{i:02d}.jpg")
            cv2.imwrite(p, img)
            recs.append({"img_path": p, "boxes": [(i % 2, 10.0, 10.0, 50.0, 50.0)]})
        return recs

    def test_dataset_split_seed_constant_and_default_signatures(self) -> None:
        self.assertEqual(DATASET_SPLIT_SEED, 42)
        self.assertEqual(src.DATASET_SPLIT_SEED, 42)

        for fn, param_name in (
            (stratified_image_split, "seed"),
            (build_standardized_benchmark, "split_seed"),
            (load_cached_dataset_stats, "expected_split_seed"),
            (prepare_plantdoc, "seed"),
            (prepare_tomato_village, "seed"),
            (prepare_coffeeleaf_co, "seed"),
            (prepare_fieldplant, "seed"),
            (prepare_all_benchmarks, "seed"),
        ):
            sig = inspect.signature(fn)
            self.assertEqual(
                sig.parameters[param_name].default,
                42,
                f"Expected {fn.__name__}({param_name}=42), got {sig.parameters[param_name].default!r}",
            )

    def test_split_fingerprints_and_load_cached_dataset_stats_blocking(self) -> None:
        tmp = tempfile.mkdtemp(prefix="p0_0_fp_")
        try:
            raw_recs = self._create_raw_dummy_images(os.path.join(tmp, "_raw_imgs"), count=6)
            ds_dir = os.path.join(tmp, "datasets")
            stats = build_standardized_benchmark(
                ds_dir,
                "MiniPlant",
                ["cls_a", "cls_b"],
                {
                    "train": raw_recs[:3],
                    "val": raw_recs[3:5],
                    "test": raw_recs[5:],
                },
                split_seed=DATASET_SPLIT_SEED,
            )
            self.assertTrue(is_dataset_ready(ds_dir, "MiniPlant"))
            self.assertEqual(stats["split_seed"], 42)
            self.assertIn("split_fingerprints", stats)
            for sp in ("train", "val", "test"):
                self.assertEqual(len(stats["split_fingerprints"][sp]), 64)

            # 1. Valid split_seed == 42 loads cleanly
            loaded_ok = load_cached_dataset_stats(ds_dir, "MiniPlant")
            self.assertEqual(loaded_ok["split_seed"], 42)
            self.assertEqual(loaded_ok["split_fingerprints"], stats["split_fingerprints"])

            # 2. Requesting expected_split_seed != 42 MUST be blocked immediately
            with self.assertRaises(RuntimeError):
                load_cached_dataset_stats(ds_dir, "MiniPlant", expected_split_seed=123)

            # 3. Cached split_seed == 123 MUST be blocked immediately
            summary_p = os.path.join(ds_dir, "MiniPlant", "dataset_summary.json")
            bad_123 = dict(stats, split_seed=123)
            atomic_write_json(summary_p, bad_123)
            with self.assertRaises(SplitSeedMismatchError):
                load_cached_dataset_stats(ds_dir, "MiniPlant")

            # 4. Legacy dataset_summary.json missing 'split_seed' MUST be blocked immediately
            legacy_no_seed = {k: v for k, v in stats.items() if k != "split_seed"}
            atomic_write_json(summary_p, legacy_no_seed)
            with self.assertRaises(RuntimeError):
                load_cached_dataset_stats(ds_dir, "MiniPlant")

            # 5. Tampered image bytes in val split MUST be caught by split_fingerprints SHA-256
            atomic_write_json(summary_p, stats)
            val_img_0 = os.path.join(ds_dir, "MiniPlant", "multiclass", "images", "val", "MiniPlant_val_00000.jpg")
            cv2.imwrite(val_img_0, np.zeros((64, 64, 3), dtype=np.uint8))
            self.assertNotEqual(
                compute_split_fingerprints(os.path.join(ds_dir, "MiniPlant", "multiclass"))["val"],
                stats["split_fingerprints"]["val"],
            )
            with self.assertRaises(SplitSeedMismatchError):
                load_cached_dataset_stats(ds_dir, "MiniPlant")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_prepare_plantdoc_auto_rebuilds_or_strict_raises_on_seed123_cache(self) -> None:
        tmp = tempfile.mkdtemp(prefix="p0_0_rebuild_")
        try:
            ds_dir = os.path.join(tmp, "datasets")
            raw_dir = os.path.join(tmp, "_raw")
            repo_dir = os.path.join(raw_dir, "PlantDoc-Object-Detection-Dataset")
            os.makedirs(os.path.join(repo_dir, "TRAIN"), exist_ok=True)
            os.makedirs(os.path.join(repo_dir, "TEST"), exist_ok=True)

            train_rows = []
            for idx in range(12):
                fname = f"tr_{idx:02d}.jpg"
                cname = "Apple leaf" if idx < 6 else "Tomato leaf"
                img = np.full((80, 80, 3), 20 + idx * 15, dtype=np.uint8)
                cv2.imwrite(os.path.join(repo_dir, "TRAIN", fname), img)
                train_rows.append(
                    {"filename": fname, "class": cname, "xmin": 8, "ymin": 8, "xmax": 64, "ymax": 64}
                )
            test_rows = []
            for idx, cname in enumerate(("Apple leaf", "Tomato leaf")):
                fname = f"te_{idx:02d}.jpg"
                img = np.full((80, 80, 3), 200 - idx * 30, dtype=np.uint8)
                cv2.imwrite(os.path.join(repo_dir, "TEST", fname), img)
                test_rows.append(
                    {"filename": fname, "class": cname, "xmin": 8, "ymin": 8, "xmax": 64, "ymax": 64}
                )
            pd.DataFrame(train_rows).to_csv(os.path.join(repo_dir, "train_labels.csv"), index=False)
            pd.DataFrame(test_rows).to_csv(os.path.join(repo_dir, "test_labels.csv"), index=False)

            # Simulate contaminated SSD state left behind by seed=123
            contaminated = prepare_plantdoc(ds_dir, raw_dir, seed=123, resume=False, force_rebuild=True)
            self.assertEqual(contaminated["split_seed"], 123)
            fp_123_val = contaminated["split_fingerprints"]["val"]

            # 1. strict=True MUST raise RuntimeError instead of reusing split_seed=123
            with self.assertRaises(RuntimeError):
                prepare_plantdoc(ds_dir, raw_dir, resume=True, strict=True)
            with self.assertRaises(RuntimeError):
                prepare_all_benchmarks(ds_dir, raw_dir, resume=True, strict=True)

            # 2. strict=False (default) MUST warn & auto-force_rebuild to split_seed=42!
            rebuilt_42 = prepare_plantdoc(ds_dir, raw_dir, resume=True, strict=False)
            self.assertEqual(rebuilt_42["split_seed"], 42)
            self.assertNotEqual(rebuilt_42["split_fingerprints"]["val"], fp_123_val)

            summary_disk = json.load(
                open(os.path.join(ds_dir, "PlantDoc", "dataset_summary.json"), "r", encoding="utf-8")
            )
            self.assertEqual(summary_disk["split_seed"], 42)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_run_multi_seed_suite_with_seed_123_calls_prepare_all_benchmarks_with_seed_42(self) -> None:
        tmp = tempfile.mkdtemp(prefix="p0_0_suite_")
        try:
            with mock.patch.object(ms_mod, "prepare_all_benchmarks") as mock_prep, \
                 mock.patch.object(ms_mod, "run_multi_seed_experiment", return_value={"official_deltas_map50": {}}) as mock_exp, \
                 mock.patch.object(ms_mod, "compute_cross_dataset_holm_summary", return_value={}):
                run_multi_seed_suite(
                    datasets=("PlantDoc", "TomatoVillage", "CoffeeLeafCO"),
                    seeds=[123],
                    smoke_test=True,
                    eval_test=False,
                    resume=True,
                    use_google_drive=False,
                    drive_project_dir=tmp,
                    local_work_dir=tmp,
                )
                mock_prep.assert_called_once()
                _, kwargs = mock_prep.call_args
                self.assertEqual(kwargs.get("seed"), 42)
                self.assertEqual(mock_exp.call_count, 3)

                mock_prep.reset_mock()
                run_multi_seed_suite(
                    datasets=("PlantDoc",),
                    seeds=[2026, 123],
                    smoke_test=False,
                    eval_test=False,
                    resume=False,
                    use_google_drive=False,
                    drive_project_dir=tmp,
                    local_work_dir=tmp,
                )
                mock_prep.assert_called_once()
                _, kwargs2 = mock_prep.call_args
                self.assertEqual(kwargs2.get("seed"), 42)
                self.assertFalse(kwargs2.get("resume"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

        # AST check: every prepare_all_benchmarks(...) call across src/ must pass seed=DATASET_SPLIT_SEED
        for rel_py in ("src/multi_seed.py", "src/c2_hier_probe.py", "src/stage2_ablation.py"):
            full_py = os.path.join(DEFAULT_DRIVE_PROJECT_DIR, rel_py)
            with open(full_py, "r", encoding="utf-8") as f:
                tree = ast.parse(f.read(), filename=rel_py)
            call_count = 0
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn_name = (
                        node.func.id
                        if isinstance(node.func, ast.Name)
                        else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
                    )
                    if fn_name == "prepare_all_benchmarks":
                        call_count += 1
                        seed_kws = [kw for kw in node.keywords if kw.arg == "seed"]
                        self.assertEqual(
                            len(seed_kws),
                            1,
                            f"Missing explicit seed=DATASET_SPLIT_SEED in {rel_py}:{node.lineno}",
                        )
                        val_node = seed_kws[0].value
                        self.assertTrue(
                            isinstance(val_node, ast.Name) and val_node.id == "DATASET_SPLIT_SEED",
                            f"Forbidden non-constant split seed in {rel_py}:{node.lineno}: {ast.dump(val_node)}",
                        )
            self.assertGreaterEqual(call_count, 1, f"Expected prepare_all_benchmarks call in {rel_py}")

    def test_seed42_val_run0012_parity_guard_blocks_split_drift(self) -> None:
        prod_rep_dir = os.path.join(DEFAULT_DRIVE_PROJECT_DIR, "full_run", "reports")
        ref_pd_path = os.path.join(prod_rep_dir, "PlantDoc_stage2_ablation_val.json")
        self.assertTrue(os.path.isfile(ref_pd_path))
        with open(ref_pd_path, "r", encoding="utf-8") as f:
            ref_pd = json.load(f)

        # 1. Exact / sub-0.1pp parity passes
        tiny_jitter = copy.deepcopy(ref_pd)
        for r in tiny_jitter["detection_results"]:
            if r["key"] in ("A", "B", "C", "C2_bg"):
                r["mAP50"] = float(r["mAP50"]) + 0.0004
        checked = verify_seed42_val_against_run0012_reference("PlantDoc", tiny_jitter, prod_rep_dir)
        self.assertEqual(set(checked.keys()), {"A", "B", "C", "C2_bg"})

        # 2. Contaminated Phiên 1A PlantDoc C2_bg = 89.74% (vs 49.22% RUN-0012) MUST raise RuntimeError!
        drifted = copy.deepcopy(ref_pd)
        for r in drifted["detection_results"]:
            if r["key"] == "C2_bg":
                r["mAP50"] = 0.8974
        with self.assertRaises(RuntimeError):
            verify_seed42_val_against_run0012_reference("PlantDoc", drifted, prod_rep_dir)

        # 3. Even a subtle +0.15 pp (+0.0015 > 1e-3) drift on model A MUST raise RuntimeError
        subtle_drift = copy.deepcopy(ref_pd)
        for r in subtle_drift["detection_results"]:
            if r["key"] == "A":
                r["mAP50"] = float(r["mAP50"]) + 0.0015
        with self.assertRaises(RuntimeError):
            verify_seed42_val_against_run0012_reference("PlantDoc", subtle_drift, prod_rep_dir)

        # 4. Integration check inside run_multi_seed_experiment(seeds=[42], smoke_test=False)
        tmp = tempfile.mkdtemp(prefix="p0_0_ms_guard_")
        try:
            rep_root = os.path.join(tmp, "full_run", "reports")
            os.makedirs(rep_root, exist_ok=True)
            shutil.copy2(ref_pd_path, os.path.join(rep_root, "PlantDoc_stage2_ablation_val.json"))

            with mock.patch.object(ms_mod, "prepare_seed_paths_with_root_reuse", side_effect=lambda **kw: kw["seed_paths"]), \
                 mock.patch.object(ms_mod, "_try_reuse_root_report_json"), \
                 mock.patch.object(ms_mod, "run_full_benchmark_experiment", return_value={"image_level_cls_ablation": None}), \
                 mock.patch.object(ms_mod, "run_stage2_ablation_for_dataset", return_value=drifted):
                with self.assertRaises(RuntimeError):
                    run_multi_seed_experiment(
                        ds_name="PlantDoc",
                        seeds=[42],
                        smoke_test=False,
                        eval_test=False,
                        resume=True,
                        use_google_drive=False,
                        drive_project_dir=tmp,
                        local_work_dir=tmp,
                    )
            self.assertFalse(
                os.path.exists(os.path.join(rep_root, "PlantDoc_multiseed_val.json")),
                "Contaminated multiseed report must NEVER be written when RUN-0012 parity guard fails!",
            )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
