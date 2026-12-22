"""Comprehensive CPU unit tests for Priority-3 multi-seed hardening (`P0-1..P0-4` & `P1-5..P1-8`).

Strictly read-only with respect to production `full_run/` checkpoints and keeps `EVAL_TEST = False`
on all production datasets.
"""

import ast
import inspect
import json
import os
import shutil
import sys
import tempfile
import types
from typing import Optional
import unittest
from unittest import mock

import cv2
import numpy as np
import torch
import torch.nn as nn

from src.config import SCHEMA_VERSION, WorkspacePaths, atomic_write_json, build_default_cfg
from src.dataset import compute_sha256
from src.multi_seed import (
    LOCKED_DETECTION_KEYS,
    _has_completed_seed_checkpoints,
    acquire_one_shot_test_unlock_guard,
    aggregate_seed_results,
    compute_cross_dataset_holm_summary,
    holm_bonferroni_adjust,
    verify_seed_checkpoints_sha256,
)
import src.stage2_ablation as s2_mod
from src.stage2_ablation import (
    _load_strict_baseline_alpha_val,
    _pack_ablation_detection_bundle,
    build_or_load_c2_bg_manifests,
    check_best_thr_grid_boundary,
    evaluate_stage2_locked_test_for_dataset,
    extract_locked_seed_cfg_from_val_json,
    train_fair_stage2_classifier,
)
from src.train import train_classifier, train_or_resume_yolo


class _FakeBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: Optional[np.ndarray] = None):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        if cls is None:
            cls = np.zeros(len(conf), dtype=np.float32)
        self.cls = torch.tensor(cls, dtype=torch.float32)

    def __len__(self) -> int:
        return int(len(self.conf))


class _FakeResult:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls=None):
        self.boxes = _FakeBoxes(xyxy, conf, cls)


class _FakeStage1YOLO:
    """Lightweight deterministic mock Stage-1 detector for CPU proposal-mining & test-path unit tests."""

    def __init__(self, ckpt_path: str):
        self.ckpt_path = ckpt_path
        self.model = nn.Conv2d(3, 4, kernel_size=1)

    def predict(self, img, imgsz=640, conf=0.05, iou=0.60, max_det=100, verbose=False):
        xyxy = np.array(
            [
                [10.0, 10.0, 70.0, 70.0],   # IoU=1.0 with GT on pos image -> positive
                [90.0, 90.0, 145.0, 145.0], # IoU=0.0 with GT -> hard-negative BG
            ],
            dtype=np.float32,
        )
        scores = np.array([0.88, 0.42], dtype=np.float32)
        keep = scores >= float(conf)
        return [_FakeResult(xyxy[keep], scores[keep], np.zeros(int(np.sum(keep)), dtype=np.float32))]


class TestPriority3MultiSeedAndTestGuard(unittest.TestCase):
    def _create_tiny_yolo_dataset(self, root_dir: str, ds_name: str = "TinyPlant") -> str:
        ds_root = os.path.join(root_dir, ds_name)
        mc_root = os.path.join(ds_root, "multiclass")
        s2_orig = os.path.join(ds_root, "stage2_crops")
        os.makedirs(s2_orig, exist_ok=True)
        atomic_write_json(
            os.path.join(ds_root, "dataset_summary.json"),
            {"dataset": ds_name, "class_names": ["blight", "rust"]},
        )

        for sp in ("train", "val", "test"):
            img_d = os.path.join(mc_root, "images", sp)
            lbl_d = os.path.join(mc_root, "labels", sp)
            crop_d = os.path.join(s2_orig, sp)
            os.makedirs(img_d, exist_ok=True)
            os.makedirs(lbl_d, exist_ok=True)
            os.makedirs(crop_d, exist_ok=True)

            # Image 1: positive leaf with 1 GT box [10, 10, 70, 70] in 160x160 image
            pos_img = np.full((160, 160, 3), 120, dtype=np.uint8)
            pos_img[10:70, 10:70] = (30, 180, 40)
            p1 = os.path.join(img_d, f"{sp}_pos01.jpg")
            cv2.imwrite(p1, pos_img)
            # YOLO normalized: cx=40/160=0.25, cy=0.25, w=60/160=0.375, h=0.375
            with open(os.path.join(lbl_d, f"{sp}_pos01.txt"), "w", encoding="utf-8") as f:
                f.write("0 0.25 0.25 0.375 0.375\n")

            c1 = os.path.join(crop_d, f"{sp}_pos01_gt0.jpg")
            cv2.imwrite(c1, pos_img[10:70, 10:70])
            atomic_write_json(
                os.path.join(s2_orig, f"{sp}_manifest.json"),
                [{"path": c1, "label": 0, "source_image": p1}],
            )

            # Image 2: negative healthy background leaf (0 GT boxes)
            neg_img = np.full((160, 160, 3), 90, dtype=np.uint8)
            if sp == "test":
                # Distinct pixel value for duplicate-filter test when needed
                neg_img[0, 0] = (1, 2, 3)
            p2 = os.path.join(img_d, f"{sp}_neg01.jpg")
            cv2.imwrite(p2, neg_img)
            with open(os.path.join(lbl_d, f"{sp}_neg01.txt"), "w", encoding="utf-8") as f:
                f.write("")

        return ds_root

    def test_p0_2_seed_isolated_proposal_cache_and_sha256_enforcement(self):
        tmp = tempfile.mkdtemp(prefix="p0_2_cache_")
        try:
            ds_root = self._create_tiny_yolo_dataset(tmp, "TinyPlant")
            rep_dir = os.path.join(tmp, "reports")
            s1_pt_123 = os.path.join(tmp, "s1_seed123.pt")
            s1_pt_2026 = os.path.join(tmp, "s1_seed2026.pt")
            with open(s1_pt_123, "wb") as f:
                f.write(b"stage1-weights-seed-123")
            with open(s1_pt_2026, "wb") as f:
                f.write(b"stage1-weights-seed-2026-different")

            fake_s1_123 = _FakeStage1YOLO(s1_pt_123)
            fake_s1_2026 = _FakeStage1YOLO(s1_pt_2026)

            # 1. Forbidden 'test' split must raise RuntimeError immediately
            with self.assertRaises(RuntimeError):
                build_or_load_c2_bg_manifests(
                    ds_root,
                    fake_s1_123,
                    num_fg_classes=2,
                    splits=("test",),
                    seed=123,
                    stage1_ckpt_path=s1_pt_123,
                )

            # 2. Seed 123 and Seed 2026 caches must live in separate directories & crop filenames carry seed
            m123 = build_or_load_c2_bg_manifests(
                ds_root,
                fake_s1_123,
                num_fg_classes=2,
                pad_ratio=0.25,
                splits=("train", "val"),
                resume=True,
                smoke_test=False,
                seed=123,
                stage1_ckpt_path=s1_pt_123,
                audit_report_dir=rep_dir,
                dataset_name="TinyPlant",
            )
            m2026 = build_or_load_c2_bg_manifests(
                ds_root,
                fake_s1_2026,
                num_fg_classes=2,
                pad_ratio=0.25,
                splits=("train", "val"),
                resume=True,
                smoke_test=False,
                seed=2026,
                stage1_ckpt_path=s1_pt_2026,
                audit_report_dir=rep_dir,
                dataset_name="TinyPlant",
            )
            self.assertIn("stage2_c2_bg_pad025_seed123", m123["train"])
            self.assertIn("stage2_c2_bg_pad025_seed2026", m2026["train"])
            self.assertNotEqual(os.path.dirname(m123["train"]), os.path.dirname(m2026["train"]))

            items_123 = json.load(open(m123["train"], "r", encoding="utf-8"))
            s1_items_123 = [it for it in items_123 if it["origin"] != "gt"]
            self.assertGreater(len(s1_items_123), 0)
            for it in s1_items_123:
                self.assertIn("_seed123_", os.path.basename(it["path"]))
                self.assertEqual(it["seed"], 123)
                self.assertEqual(it["stage1_best_pt_sha256"], compute_sha256(s1_pt_123))

            # P2-11: Audit report persisted to Drive reports_dir
            audit_p = os.path.join(rep_dir, "TinyPlant_c2_bg_manifest_audit_seed123.json")
            self.assertTrue(os.path.isfile(audit_p))
            audit_obj = json.load(open(audit_p, "r", encoding="utf-8"))
            self.assertEqual(audit_obj["stage1_best_pt_sha256"], compute_sha256(s1_pt_123))
            self.assertEqual(audit_obj["splits"]["train"]["counts"]["total"], len(items_123))

            # 3. Resume with matching Stage-1 SHA-256 succeeds
            m123_resumed = build_or_load_c2_bg_manifests(
                ds_root,
                fake_s1_123,
                num_fg_classes=2,
                pad_ratio=0.25,
                splits=("train", "val"),
                resume=True,
                smoke_test=False,
                seed=123,
                stage1_ckpt_path=s1_pt_123,
            )
            self.assertEqual(m123_resumed, m123)

            # 4. Resume with mismatched Stage-1 SHA-256 MUST raise RuntimeError (forbidden cross-use!)
            with self.assertRaises(RuntimeError):
                build_or_load_c2_bg_manifests(
                    ds_root,
                    fake_s1_2026,
                    num_fg_classes=2,
                    pad_ratio=0.25,
                    splits=("train", "val"),
                    resume=True,
                    smoke_test=False,
                    seed=123,
                    stage1_ckpt_path=s1_pt_2026,
                )
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_p0_4_and_p1_5_forbid_training_seed_mismatch_and_seed42_sha256(self):
        # 1. Verify production seed=42 SHA-256 snapshot on Google Drive (all 49 files intact)
        prod_runs = "/content/drive/MyDrive/two_stage_benchmark/full_run/runs"
        prod_sha_json = "/content/drive/MyDrive/two_stage_benchmark/full_run/reports/seed42_checkpoints_sha256.json"
        if os.path.isfile(prod_sha_json) and os.path.isdir(prod_runs):
            ver = verify_seed_checkpoints_sha256(prod_runs, prod_sha_json)
            self.assertEqual(ver["verified_files"], 49)

        tmp = tempfile.mkdtemp(prefix="p0_4_guard_")
        try:
            # 2. Missing baseline VAL report must raise FileNotFoundError (no silent alpha=0.5 fallback)
            with self.assertRaises(FileNotFoundError):
                _load_strict_baseline_alpha_val(os.path.join(tmp, "missing_val.json"), expected_seed=42)

            # Seed mismatch in baseline VAL report must raise RuntimeError
            bad_base = os.path.join(tmp, "bad_base_val.json")
            atomic_write_json(
                bad_base,
                {"eval_split": "val", "eval_test": False, "seed": 42, "best_alpha_val": 0.4},
            )
            with self.assertRaises(RuntimeError):
                _load_strict_baseline_alpha_val(bad_base, expected_seed=123)

            # 3. forbid_training=True blocks YOLO, baseline classifier, and fair Stage-2 training
            cfg = build_default_cfg(smoke_test=True, seed=42)
            with self.assertRaises(RuntimeError):
                train_or_resume_yolo(
                    "yolo12n.pt",
                    os.path.join(tmp, "data.yaml"),
                    tmp,
                    "1stage_yolo12n",
                    cfg,
                    resume=True,
                    seed=42,
                    forbid_training=True,
                )
            with self.assertRaises(RuntimeError):
                train_classifier(
                    os.path.join(tmp, "tr.json"),
                    os.path.join(tmp, "va.json"),
                    num_classes=3,
                    save_path=os.path.join(tmp, "stage2_cls_best.pt"),
                    epochs=1,
                    seed=42,
                    forbid_training=True,
                )
            with self.assertRaises(RuntimeError):
                train_fair_stage2_classifier(
                    os.path.join(tmp, "tr.json"),
                    os.path.join(tmp, "va.json"),
                    num_fg_classes=3,
                    has_background_class=True,
                    save_path=os.path.join(tmp, "stage2_c2_bg_best.pt"),
                    variant_tag="C2_bg",
                    epochs=1,
                    seed=42,
                    forbid_training=True,
                )

            # 4. P1-5: Classifier resume must detect seed mismatch and corrupt checkpoint files
            best_p = os.path.join(tmp, "stage2_c2_bg_best.pt")
            last_p = os.path.join(tmp, "stage2_c2_bg_last.pt")
            torch.save(
                {"completed": True, "target_epochs": 25, "variant_tag": "C2_bg", "seed": 42},
                last_p,
            )
            torch.save({"state_dict": {}, "variant_tag": "C2_bg", "seed": 42}, best_p)
            with self.assertRaises(RuntimeError):
                train_fair_stage2_classifier(
                    os.path.join(tmp, "tr.json"),
                    os.path.join(tmp, "va.json"),
                    num_fg_classes=3,
                    has_background_class=True,
                    save_path=best_p,
                    variant_tag="C2_bg",
                    epochs=25,
                    seed=123,  # Mismatched seed!
                    resume=True,
                )

            # Corrupt checkpoint file must raise RuntimeError instead of silently retraining
            with open(last_p, "wb") as f:
                f.write(b"corrupt-bytes-not-a-zip")
            with self.assertRaises(RuntimeError):
                train_fair_stage2_classifier(
                    os.path.join(tmp, "tr.json"),
                    os.path.join(tmp, "va.json"),
                    num_fg_classes=3,
                    has_background_class=True,
                    save_path=best_p,
                    variant_tag="C2_bg",
                    epochs=25,
                    seed=42,
                    resume=True,
                )

            # Corrupt .done.json in _has_completed_seed_checkpoints must raise RuntimeError
            ds_runs = os.path.join(tmp, "runs_corrupt", "PlantDoc")
            os.makedirs(os.path.join(ds_runs, "1stage_yolo12n", "weights"), exist_ok=True)
            with open(os.path.join(ds_runs, "1stage_yolo12n", "weights", "best.pt"), "wb") as f:
                f.write(b"dummy")
            with open(os.path.join(ds_runs, "1stage_yolo12n", ".done.json"), "w", encoding="utf-8") as f:
                f.write("{invalid-json")
            with self.assertRaises(RuntimeError):
                _has_completed_seed_checkpoints(ds_runs, cfg, seed=42)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_p0_3_and_p1_8_test_path_no_retuning_and_one_shot_lock(self):
        # 1. Checklist B2 AST verification: locked test functions NEVER call proposal mining or threshold sweep
        for fn in (evaluate_stage2_locked_test_for_dataset, _pack_ablation_detection_bundle):
            tree = ast.parse(inspect.getsource(fn))
            called_names = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        called_names.add(node.func.id)
                    elif isinstance(node.func, ast.Attribute):
                        called_names.add(node.func.attr)
            self.assertNotIn("build_or_load_c2_bg_manifests", called_names)
            self.assertNotIn("find_best_operating_threshold", called_names)

        # 2. Verify STOP TRIGGER #6 boundary detection (0.05 / 0.70)
        self.assertIsNotNone(check_best_thr_grid_boundary("TomatoVillage", 123, "C2_bg", 0.05))
        self.assertIsNotNone(check_best_thr_grid_boundary("CoffeeLeafCO", 123, "B", 0.70))
        self.assertIsNone(check_best_thr_grid_boundary("TomatoVillage", 42, "C2_bg", 0.075))

        tmp = tempfile.mkdtemp(prefix="p0_3_lock_")
        try:
            # STOP #6 blocks extract_locked_seed_cfg_from_val_json when BestThr == 0.05
            val_boundary_json = os.path.join(tmp, "boundary_stage2_ablation_val.json")
            atomic_write_json(
                val_boundary_json,
                {
                    "eval_split": "val",
                    "eval_test": False,
                    "smoke_test": False,
                    "dataset": "TomatoVillage",
                    "seed": 123,
                    "detection_results": [
                        {"key": "A", "best_op_thr_val": 0.20, "fusion_info": {"mode": "1stage_native"}},
                        {"key": "B", "best_op_thr_val": 0.20, "fusion_info": {"mode": "1stage_native"}},
                        {"key": "C", "best_op_thr_val": 0.15, "fusion_info": {"best_alpha_val": 0.4}},
                        {"key": "C2_bg", "best_op_thr_val": 0.05, "fusion_info": {"selected_mode": "joint", "best_alpha_val": 0.5}},
                    ],
                },
            )
            with self.assertRaises(RuntimeError):
                extract_locked_seed_cfg_from_val_json(val_boundary_json)

            # 3. Verify extract_locked_seed_cfg_from_val_json on real RUN-0012 TomatoVillage VAL JSON
            real_tv_val = "/content/drive/MyDrive/two_stage_benchmark/full_run/reports/TomatoVillage_stage2_ablation_val.json"
            if os.path.isfile(real_tv_val):
                locked_tv = extract_locked_seed_cfg_from_val_json(real_tv_val)
                self.assertEqual(locked_tv["c_naive_alpha_val"], 0.4)
                self.assertEqual(locked_tv["c2_bg_fusion_mode_val"], "joint")
                self.assertAlmostEqual(locked_tv["best_op_thrs_val"]["C2_bg"], 0.075, places=4)

            # 4. P1-8: One-shot TEST_UNLOCK.lock blocks 2nd run unless allow_test_rerun=True
            locked_cfg_p = os.path.join(tmp, "reports", "locked_config_test.json")
            atomic_write_json(
                locked_cfg_p,
                {
                    "by_dataset": {
                        "PlantDoc": {"42": {}, "123": {}, "2026": {}},
                    }
                },
            )
            lock1 = acquire_one_shot_test_unlock_guard(
                persist_exp_dir=tmp,
                locked_config_path=locked_cfg_p,
                datasets=("PlantDoc",),
                seeds=(42, 123, 2026),
                allow_test_rerun=False,
            )
            self.assertEqual(lock1["rerun_count"], 0)
            self.assertEqual(lock1["locked_config_sha256"], compute_sha256(locked_cfg_p))
            self.assertTrue(os.path.isfile(os.path.join(tmp, "TEST_UNLOCK.lock")))

            # Second attempt MUST fail with RuntimeError!
            with self.assertRaises(RuntimeError):
                acquire_one_shot_test_unlock_guard(
                    persist_exp_dir=tmp,
                    locked_config_path=locked_cfg_p,
                    datasets=("PlantDoc",),
                    seeds=(42, 123, 2026),
                    allow_test_rerun=False,
                )

            # Explicit user override increments rerun_count & preserves previous_lock audit
            lock2 = acquire_one_shot_test_unlock_guard(
                persist_exp_dir=tmp,
                locked_config_path=locked_cfg_p,
                datasets=("PlantDoc",),
                seeds=(42, 123, 2026),
                allow_test_rerun=True,
            )
            self.assertEqual(lock2["rerun_count"], 1)
            self.assertIsNotNone(lock2["previous_lock"])

            # 5. Execute evaluate_stage2_locked_test_for_dataset in dry_run_val=True AND synthetic test mode
            #    while asserting find_best_operating_threshold is NEVER called!
            self._create_tiny_yolo_dataset(os.path.join(tmp, "datasets"), "TinyPlant")
            runs_d = os.path.join(tmp, "runs", "TinyPlant")
            for sub in ("1stage_yolo12n", "1stage_yolo12s", "stage1_1class_yolo12n"):
                os.makedirs(os.path.join(runs_d, sub, "weights"), exist_ok=True)
                with open(os.path.join(runs_d, sub, "weights", "best.pt"), "wb") as f:
                    f.write(f"weights-{sub}".encode("utf-8"))

            tiny_cls_base = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 2))
            tiny_cls_c2 = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 3))
            with open(os.path.join(runs_d, "stage2_cls_best.pt"), "wb") as f:
                f.write(b"cls-base")
            with open(os.path.join(runs_d, "stage2_c2_bg_best.pt"), "wb") as f:
                f.write(b"cls-c2")

            dup_csv = os.path.join(tmp, "duplicates_train_test.csv")
            with open(dup_csv, "w", encoding="utf-8") as f:
                f.write("dataset,train_path,test_path,sha256\n")
                f.write("TinyPlant,images/train/train_neg01.jpg,images/test/test_neg01.jpg,deadbeef\n")

            t_paths = WorkspacePaths(
                base_dir=tmp,
                datasets_dir=os.path.join(tmp, "datasets"),
                raw_dir=os.path.join(tmp, "datasets", "_raw"),
                persist_dir=tmp,
                runs_dir=os.path.join(tmp, "runs"),
                reports_dir=os.path.join(tmp, "reports"),
                drive_project_dir=tmp,
                duplicates_csv=dup_csv,
                drive_mounted=False,
            )
            cfg_t = build_default_cfg(smoke_test=True, seed=42)
            cfg_t["bootstrap_n"] = 20
            locked_seed = {
                "dataset": "TinyPlant",
                "seed": 42,
                "c_naive_alpha_val": 0.4,
                "c2_bg_fusion_mode_val": "alpha",
                "c2_bg_alpha_val": 0.6,
                "best_op_thrs_val": {"A": 0.25, "B": 0.30, "C": 0.20, "C2_bg": 0.125},
            }

            def _fake_load_cls(path, device=None):
                if "c2_bg" in path:
                    return tiny_cls_c2, {"n_params": 12, "seed": 42, "variant_tag": "C2_bg"}
                return tiny_cls_base, {"n_params": 8, "seed": 42}

            fake_ultralytics = types.SimpleNamespace(YOLO=lambda p: _FakeStage1YOLO(p))
            with mock.patch.dict(sys.modules, {"ultralytics": fake_ultralytics}), \
                 mock.patch.object(s2_mod, "load_classifier", side_effect=_fake_load_cls), \
                 mock.patch.object(s2_mod, "measure_model_gflops", return_value=1.0), \
                 mock.patch.object(s2_mod, "find_best_operating_threshold", side_effect=AssertionError("FORBIDDEN threshold sweep!")):
                dry_out = evaluate_stage2_locked_test_for_dataset(
                    ds_name="TinyPlant",
                    locked_seed_cfg=locked_seed,
                    smoke_test=True,
                    eval_test=False,
                    dry_run_val=True,
                    seed=42,
                    paths=t_paths,
                    cfg=cfg_t,
                    device="cpu",
                )
                self.assertEqual(dry_out["eval_split"], "val")
                self.assertFalse(dry_out["eval_test"])
                by_k = {r["key"]: r for r in dry_out["detection_results"]}
                self.assertEqual(list(by_k.keys()), ["A", "B", "C", "C2_bg"])
                self.assertAlmostEqual(by_k["C2_bg"]["best_op_thr_val"], 0.125, places=4)
                self.assertIn("s1_loc_recall@50", by_k["C2_bg"])
                self.assertIn("s1_matched_macro_f1", by_k["C2_bg"])

                # Synthetic test evaluation reports BOTH Official and Clean Test (-1 duplicate)
                test_out = evaluate_stage2_locked_test_for_dataset(
                    ds_name="TinyPlant",
                    locked_seed_cfg=locked_seed,
                    smoke_test=True,
                    eval_test=True,
                    dry_run_val=False,
                    seed=42,
                    paths=t_paths,
                    cfg=cfg_t,
                    device="cpu",
                )
                self.assertEqual(test_out["eval_split"], "test")
                self.assertIn("clean_test_evaluation", test_out)
                self.assertEqual(test_out["clean_test_evaluation"]["excluded_count"], 1)
                self.assertEqual(test_out["clean_test_evaluation"]["num_clean_images"], 1)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_p0_1_p1_6_p1_7_explicit_key_aggregation_and_holm_correction(self):
        def _make_seed_summary(ds: str, seed: int, delta_c2_b: float, p_val: float, include_c_ctx: bool = False):
            base_b = 0.55
            c2_map = base_b + delta_c2_b
            rows = [
                {
                    "key": "A",
                    "model": "A: 1-Stage YOLO12n",
                    "mAP50": 0.53,
                    "box_weighted_mAP50": 0.54,
                    "mAP50_95": 0.37,
                    "agnostic_AP50": 0.69,
                    "s1_loc_recall@50": 0.72,
                    "loc_recall@50": 0.72,
                    "matched_top1_acc": 0.78,
                    "s1_matched_macro_f1": 0.73,
                    "matched_macro_f1": 0.73,
                    "e2e_gt_correct_rate": 0.56,
                    "e2e_f1": 0.52,
                    "best_op_thr_val": 0.275,
                    "e2e_f1_best_thr": 0.54,
                    "neg_fp_per_img": 0.07,
                    "neg_false_alarm_rate": 0.038,
                    "neg_fp_per_img_best_thr": 0.025,
                    "neg_false_alarm_rate_best_thr": 0.025,
                },
                {
                    "key": "B",
                    "model": "B: 1-Stage YOLO12s",
                    "mAP50": base_b,
                    "box_weighted_mAP50": 0.56,
                    "mAP50_95": 0.39,
                    "agnostic_AP50": 0.70,
                    "s1_loc_recall@50": 0.71,
                    "loc_recall@50": 0.71,
                    "matched_top1_acc": 0.80,
                    "s1_matched_macro_f1": 0.75,
                    "matched_macro_f1": 0.75,
                    "e2e_gt_correct_rate": 0.57,
                    "e2e_f1": 0.54,
                    "best_op_thr_val": 0.400,
                    "e2e_f1_best_thr": 0.55,
                    "neg_fp_per_img": 0.019,
                    "neg_false_alarm_rate": 0.019,
                    "neg_fp_per_img_best_thr": 0.0,
                    "neg_false_alarm_rate_best_thr": 0.0,
                },
                {
                    "key": "C",
                    "model": "C: 2-Stage Naive (pad=0.08, Resize)",
                    "mAP50": 0.48,
                    "box_weighted_mAP50": 0.48,
                    "mAP50_95": 0.34,
                    "agnostic_AP50": 0.75,
                    "s1_loc_recall@50": 0.78,
                    "loc_recall@50": 0.66,
                    "matched_top1_acc": 0.77,
                    "s1_matched_macro_f1": 0.70,
                    "matched_macro_f1": 0.73,
                    "e2e_gt_correct_rate": 0.51,
                    "e2e_f1": 0.52,
                    "best_op_thr_val": 0.200,
                    "e2e_f1_best_thr": 0.52,
                    "neg_fp_per_img": 0.197,
                    "neg_false_alarm_rate": 0.127,
                    "neg_fp_per_img_best_thr": 0.038,
                    "neg_false_alarm_rate_best_thr": 0.038,
                    "oracle_gt_crop_cls": {"top1_acc": 0.70, "macro_f1": 0.66},
                },
            ]
            if include_c_ctx:
                rows.append(
                    {
                        "key": "C_ctx",
                        "model": "C_ctx: 2-Stage Fair (Letterbox, pad=0.25, CB+LA, EMA)",
                        "mAP50": 0.49,
                    }
                )
            rows.append(
                {
                    "key": "C2_bg",
                    "model": "C2_bg: 2-Stage Fair + S1 Proposals + (C+1) Background",
                    "mAP50": c2_map,
                    "box_weighted_mAP50": 0.49,
                    "mAP50_95": 0.35,
                    "agnostic_AP50": 0.75,
                    "s1_loc_recall@50": 0.78,
                    "loc_recall@50": 0.59,
                    "matched_top1_acc": 0.79,
                    "s1_matched_macro_f1": 0.72,
                    "matched_macro_f1": 0.75,
                    "e2e_gt_correct_rate": 0.53,
                    "e2e_f1": 0.53,
                    "best_op_thr_val": 0.075 if seed == 42 else (0.100 if seed == 123 else 0.075),
                    "e2e_f1_best_thr": 0.56,
                    "neg_fp_per_img": 0.038,
                    "neg_false_alarm_rate": 0.038,
                    "neg_fp_per_img_best_thr": 0.038,
                    "neg_false_alarm_rate_best_thr": 0.038,
                    "oracle_gt_crop_cls": {"top1_acc": 0.71, "macro_f1": 0.67},
                }
            )
            rng = np.random.default_rng(seed)
            rep_b = rng.normal(base_b, 0.008, size=400)
            rep_c2 = rep_b + delta_c2_b + rng.normal(0.0, 0.006, size=400)
            rep_a = rng.normal(0.53, 0.008, size=400)
            rep_c = rng.normal(0.48, 0.008, size=400)
            return {
                "dataset": ds,
                "eval_split": "val",
                "seed": seed,
                "detection_results": rows,
                "boot_replicates_map50": {"A": rep_a, "B": rep_b, "C": rep_c, "C2_bg": rep_c2},
                "paired_bootstrap_map50": {
                    "pairwise": {
                        "C2_bg_vs_B": {
                            "description": "C2_bg (H4b) vs B (1-Stage YOLO12s)",
                            "delta_obs": delta_c2_b,
                            "ci95_low": delta_c2_b - 0.02,
                            "ci95_high": delta_c2_b + 0.02,
                            "boot_std": 0.01,
                            "p_value": p_val,
                            "prob_b_better": 1.0 if delta_c2_b > 0 else 0.0,
                        }
                    }
                },
            }

        s42 = _make_seed_summary("PlantDoc", 42, -0.0667, 0.001, include_c_ctx=True)
        s123 = _make_seed_summary("PlantDoc", 123, -0.0610, 0.002, include_c_ctx=False)
        s2026 = _make_seed_summary("PlantDoc", 2026, -0.0643, 0.001, include_c_ctx=False)

        # 1. Without filter_to_expected_keys=True, mismatched key list (C_ctx in seed 42 only) MUST fail assert
        with self.assertRaises(AssertionError):
            aggregate_seed_results([s42, s123, s2026])

        # 2. Transposed model order MUST fail assert (no positional merging!)
        s123_swapped = dict(s123)
        s123_swapped["detection_results"] = [
            s123["detection_results"][1],  # B first
            s123["detection_results"][0],  # A second
            s123["detection_results"][2],
            s123["detection_results"][3],
        ]
        with self.assertRaises(AssertionError):
            aggregate_seed_results(
                [s42, s123_swapped, s2026],
                expected_keys=LOCKED_DETECTION_KEYS,
                filter_to_expected_keys=True,
            )

        # 3. Valid locked `{A, B, C, C2_bg}` aggregation succeeds & formats P1-6 fields properly
        agg_pd = aggregate_seed_results(
            [s42, s123, s2026],
            expected_keys=LOCKED_DETECTION_KEYS,
            filter_to_expected_keys=True,
        )
        self.assertEqual(agg_pd["locked_models"], ["A", "B", "C", "C2_bg"])
        c2_row = [r for r in agg_pd["official_aggregated"] if r["key"] == "C2_bg"][0]
        # BestThr must NOT be multiplied by 100 (mean of [0.075, 0.100, 0.075] = 0.083)
        self.assertTrue(c2_row["best_op_thr_val_pct"].startswith("0.083 ± 0.014"))
        self.assertEqual(c2_row["s1_loc_recall@50_pct"], "78.00 ± 0.00")
        self.assertEqual(c2_row["s1_matched_macro_f1_pct"], "72.00 ± 0.00")
        self.assertEqual(c2_row["e2e_f1_best_thr_pct"], "56.00 ± 0.00")
        self.assertEqual(c2_row["neg_false_alarm_rate_best_thr_pct"], "3.80 ± 0.00")

        d_pd = agg_pd["official_deltas_map50"]["C2_bg_vs_B"]
        self.assertEqual(d_pd["sign_consistency"]["same_sign_ratio"], "3/3")
        self.assertTrue(d_pd["sign_consistency"]["all_seeds_same_sign"])
        self.assertEqual(
            d_pd["stratified_seed_image_bootstrap"]["replicate_source"],
            "exact_image_replicates",
        )
        self.assertLess(d_pd["stratified_seed_image_bootstrap"]["ci95_high_pp"], 0.0)

        # 4. Exact Holm-Bonferroni step-down verification (including monotonicity enforcement)
        h1 = holm_bonferroni_adjust(
            {"PlantDoc": 0.001, "TomatoVillage": 0.040, "CoffeeLeafCO": 0.780}, alpha=0.05
        )
        self.assertAlmostEqual(h1["PlantDoc"]["holm_adjusted_p_value"], 0.003, places=6)
        self.assertTrue(h1["PlantDoc"]["significant_holm"])
        self.assertAlmostEqual(h1["TomatoVillage"]["holm_adjusted_p_value"], 0.080, places=6)
        self.assertFalse(h1["TomatoVillage"]["significant_holm"])
        self.assertAlmostEqual(h1["CoffeeLeafCO"]["holm_adjusted_p_value"], 0.780, places=6)
        self.assertFalse(h1["CoffeeLeafCO"]["significant_holm"])

        # Step-down monotonicity test: 2*0.024 = 0.048 > 1*0.025 -> 3rd adjusted p must be clamped to 0.048!
        h2 = holm_bonferroni_adjust(
            {"PlantDoc": 0.001, "TomatoVillage": 0.024, "CoffeeLeafCO": 0.025}, alpha=0.05
        )
        self.assertAlmostEqual(h2["PlantDoc"]["holm_adjusted_p_value"], 0.003, places=6)
        self.assertAlmostEqual(h2["TomatoVillage"]["holm_adjusted_p_value"], 0.048, places=6)
        self.assertAlmostEqual(h2["CoffeeLeafCO"]["holm_adjusted_p_value"], 0.048, places=6)

        # 5. Cross-dataset Holm summary & H5 decision criterion
        agg_tv = aggregate_seed_results(
            [
                _make_seed_summary("TomatoVillage", 42, 0.0023, 0.92),
                _make_seed_summary("TomatoVillage", 123, 0.0050, 0.80),
                _make_seed_summary("TomatoVillage", 2026, -0.0040, 0.85),
            ]
        )
        agg_cl = aggregate_seed_results(
            [
                _make_seed_summary("CoffeeLeafCO", 42, -0.0009, 0.78),
                _make_seed_summary("CoffeeLeafCO", 123, 0.0012, 0.75),
                _make_seed_summary("CoffeeLeafCO", 2026, -0.0005, 0.88),
            ]
        )
        holm_cross = compute_cross_dataset_holm_summary(
            {"PlantDoc": agg_pd, "TomatoVillage": agg_tv, "CoffeeLeafCO": agg_cl},
            alpha=0.05,
        )
        self.assertIn("C2_bg_vs_B", holm_cross["comparisons"])
        self.assertFalse(holm_cross["h5_decision_criterion"]["has_positive_contribution"])
        self.assertEqual(
            holm_cross["h5_decision_criterion"]["datasets_significantly_worse"], ["PlantDoc"]
        )


if __name__ == "__main__":
    unittest.main()
