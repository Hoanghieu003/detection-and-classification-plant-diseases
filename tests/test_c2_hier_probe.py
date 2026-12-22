"""CPU unit tests for standalone `H6: C2_hier` Go/No-Go Probe (`src/c2_hier_probe.py`).

Verifies:
1. 100% deterministic coverage of `27 PlantDoc classes -> 13 plant species` (`0` orphans) and isolated
   `datasets/PlantDoc_species/` builder (`1:1` parity, no 3x duplication, `EVAL_TEST = False` lock).
2. Soft Species Gating (`gamma in {0.25, 0.5, 1.0, 1.5}`) & Hard Species Masking (`top-1 S1 species`)
   mathematically suppress cross-species misclassifications (`Potato <-> Tomato`) without touching Stage-2 weights.
3. End-to-end probe runner isolation on a synthetic workspace + cryptographic verification that all 49
   production `seed = 42` checkpoint SHA-256 hashes in `full_run/` remain 100% untouched.
"""

import os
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
import yaml

from src.c2_hier_probe import (
    EXPLICIT_PLANTDOC_27_TO_SPECIES,
    RUN0012_PLANTDOC_C2_BG_VAL_MAP50,
    SOFT_GAMMA_GRID,
    build_plantdoc_species_mapping,
    build_plantdoc_species_yolo_dataset,
    compute_species_gated_scores,
    decode_species_gated_predictions,
    evaluate_c2_hier_go_no_go_decision,
    load_plantdoc_27_class_names,
    normalize_species_probabilities,
    run_c2_hier_go_no_go_probe,
    summarize_e2e_cross_species_errors,
    verify_c2_bg_val_parity_with_run0012,
)
from src.config import DATASET_SPLIT_SEED, DEFAULT_DRIVE_PROJECT_DIR, atomic_write_json
from src.multi_seed import snapshot_seed_checkpoints_sha256, verify_seed_checkpoints_sha256


class _MockBoxes:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls_ids: np.ndarray):
        self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
        self.conf = torch.tensor(conf, dtype=torch.float32)
        self.cls = torch.tensor(cls_ids, dtype=torch.float32)

    def __len__(self) -> int:
        return int(len(self.conf))


class _MockResult:
    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls_ids: np.ndarray):
        self.boxes = _MockBoxes(xyxy, conf, cls_ids)


class _MockYOLO:
    """CPU-only mock YOLO wrapper supporting both `.predict` and `.predict_with_species_probs`."""

    def __init__(self, weights_path: str):
        self.weights_path = str(weights_path)
        self.model = nn.Conv2d(3, 8, kernel_size=1)

    def train(self, **kwargs):
        project = kwargs["project"]
        name = kwargs["name"]
        wdir = os.path.join(project, name, "weights")
        os.makedirs(wdir, exist_ok=True)
        for fn in ("best.pt", "last.pt"):
            with open(os.path.join(wdir, fn), "wb") as f:
                f.write(b"MOCK_SPECIES_YOLO12N_WEIGHTS")

    def predict(self, img, imgsz=640, conf=0.001, iou=0.60, max_det=100, verbose=False, **kwargs):
        xyxy = np.array([[12.0, 12.0, 84.0, 84.0]], dtype=np.float32)
        scores = np.array([0.86], dtype=np.float32)
        if "stage1_species" in self.weights_path:
            # Species index 12 = tomato
            cls_ids = np.array([12.0], dtype=np.float32)
        elif "stage1_1class" in self.weights_path:
            cls_ids = np.array([0.0], dtype=np.float32)
        else:
            # Disease index 21 = Tomato_leaf_late_blight
            cls_ids = np.array([21.0], dtype=np.float32)
        keep = scores >= float(conf)
        return [_MockResult(xyxy[keep], scores[keep], cls_ids[keep])]

    def predict_with_species_probs(self, img_bgr, imgsz=640, conf_thr=0.001, iou_thr=0.60, max_det=100):
        if 0.86 < float(conf_thr):
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 13), dtype=np.float32),
            )
        boxes = np.array([[12.0, 12.0, 84.0, 84.0]], dtype=np.float32)
        s_det = np.array([0.86], dtype=np.float32)
        q_sp = np.full((1, 13), 0.01, dtype=np.float32)
        q_sp[0, 12] = 0.86  # strong tomato species signal from 640x640 global view
        return boxes, s_det, q_sp


class _Tiny28DimLinearNet(nn.Module):
    """Minimal base classifier (`27` disease classes + `1` background, 0 CBAM) for isolated probe tests."""

    def __init__(self, num_outputs: int = 28):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(3, num_outputs)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.bias.fill_(-2.0)
            # Bias Stage 2 slightly toward wrong-species Potato_leaf_late_blight (12) over Tomato_leaf_late_blight (21)
            self.fc.bias[12] = 2.4
            self.fc.bias[21] = 2.1
            self.fc.bias[27] = -1.5  # low p_bg

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(x).flatten(1))


class TestC2HierProbe(unittest.TestCase):
    def test_plantdoc_27_to_13_species_mapping_and_dataset_builder(self) -> None:
        class_names = load_plantdoc_27_class_names()
        self.assertEqual(len(class_names), 27)

        mapping = build_plantdoc_species_mapping(class_names, verbose=False)
        self.assertEqual(mapping["num_disease_classes"], 27)
        self.assertEqual(mapping["num_species"], 13)
        self.assertEqual(len(mapping["class_to_species_idx"]), 27)

        expected_counts = {
            "apple": 3,
            "bell_pepper": 2,
            "blueberry": 1,
            "cherry": 1,
            "corn": 3,
            "grape": 2,
            "peach": 1,
            "potato": 2,
            "raspberry": 1,
            "soyabean": 1,
            "squash": 1,
            "strawberry": 1,
            "tomato": 8,
        }
        actual_counts = {sp: len(cids) for sp, cids in mapping["species_to_class_indices"].items()}
        self.assertEqual(actual_counts, expected_counts)
        self.assertEqual(sum(actual_counts.values()), 27)

        # Orphan / missing class assertions must fail loudly
        with self.assertRaises(AssertionError):
            build_plantdoc_species_mapping(class_names[:26], verbose=False)
        with self.assertRaises(AssertionError):
            build_plantdoc_species_mapping(class_names[:26] + ["Unknown_Mystery_Leaf"], verbose=False)

        # Test isolated datasets/PlantDoc_species builder (1:1 image parity, no test split access)
        with tempfile.TemporaryDirectory() as tmpdir:
            mc_root = os.path.join(tmpdir, "PlantDoc", "multiclass")
            for sp, n_imgs in (("train", 4), ("val", 2), ("test", 3)):
                img_d = os.path.join(mc_root, "images", sp)
                lbl_d = os.path.join(mc_root, "labels", sp)
                os.makedirs(img_d, exist_ok=True)
                os.makedirs(lbl_d, exist_ok=True)
                for idx in range(n_imgs):
                    img_p = os.path.join(img_d, f"{sp}_{idx:02d}.jpg")
                    cv2.imwrite(img_p, np.full((96, 96, 3), 100 + idx, dtype=np.uint8))
                    # Exercise all 27 disease IDs across boxes
                    c1 = (idx * 7) % 27
                    c2 = (idx * 7 + 12) % 27
                    with open(os.path.join(lbl_d, f"{sp}_{idx:02d}.txt"), "w", encoding="utf-8") as lf:
                        lf.write(f"{c1} 0.50 0.50 0.40 0.40\n{c2} 0.25 0.25 0.20 0.20\n")

            summary = build_plantdoc_species_yolo_dataset(tmpdir, mapping=mapping, resume=False)
            self.assertTrue(summary["eval_test_locked"])
            self.assertTrue(summary["no_offline_duplication"])
            self.assertEqual(summary["splits"]["train"]["images"], 4)
            self.assertEqual(summary["splits"]["val"]["images"], 2)
            self.assertEqual(summary["splits"]["train"]["boxes"], 8)
            self.assertEqual(summary["splits"]["val"]["boxes"], 4)

            sp_root = os.path.join(tmpdir, "PlantDoc_species")
            # `test` directory must NEVER be created under PlantDoc_species
            self.assertFalse(os.path.exists(os.path.join(sp_root, "images", "test")))
            self.assertFalse(os.path.exists(os.path.join(sp_root, "labels", "test")))

            with open(os.path.join(sp_root, "data.yaml"), "r", encoding="utf-8") as yf:
                dy = yaml.safe_load(yf)
            self.assertEqual(dy["nc"], 13)
            self.assertEqual(dy["test"], "images/val")

            # Verify exact disease_cid -> species_sid label remapping
            cls_to_sp = mapping["class_to_species_idx"]
            with open(os.path.join(sp_root, "labels", "train", "train_01.txt"), "r", encoding="utf-8") as lf:
                lines = [ln.strip().split() for ln in lf if ln.strip()]
            self.assertEqual(int(lines[0][0]), int(cls_to_sp[7]))
            self.assertEqual(int(lines[1][0]), int(cls_to_sp[19]))

            # Verify resume cache hit
            summary_cached = build_plantdoc_species_yolo_dataset(tmpdir, mapping=mapping, resume=True)
            self.assertEqual(summary_cached["splits"], summary["splits"])

    def test_soft_gating_and_hard_masking_suppress_cross_species_errors(self) -> None:
        class_names = load_plantdoc_27_class_names()
        mapping = build_plantdoc_species_mapping(class_names, verbose=False)
        cls_to_sp = mapping["class_to_species_idx"]
        sp_to_idx = mapping["species_to_idx"]

        potato_lb_cid = class_names.index("Potato_leaf_late_blight")
        tomato_lb_cid = class_names.index("Tomato_leaf_late_blight")
        tomato_eb_cid = class_names.index("Tomato_Early_blight_leaf")
        tomato_sp_id = sp_to_idx["tomato"]
        potato_sp_id = sp_to_idx["potato"]

        # Stage 1 (640x640 global context) strongly sees Tomato (0.80) over Potato (0.04)
        s_det = np.array([0.85], dtype=np.float32)
        raw_s1_sp = np.full((1, 13), 0.16 / 11.0, dtype=np.float32)
        raw_s1_sp[0, tomato_sp_id] = 0.80
        raw_s1_sp[0, potato_sp_id] = 0.04
        p_s1 = normalize_species_probabilities(raw_s1_sp)
        np.testing.assert_allclose(np.sum(p_s1, axis=1), np.ones(1, dtype=np.float32), atol=1e-6)

        # Stage 2 (isolated 224x224 crop) confuses Potato_leaf_late_blight (0.48) > Tomato_leaf_late_blight (0.36)
        s2_probs = np.full((1, 28), 0.11 / 25.0, dtype=np.float32)
        s2_probs[0, potato_lb_cid] = 0.48
        s2_probs[0, tomato_lb_cid] = 0.36
        s2_probs[0, tomato_eb_cid] = 0.06
        s2_probs[0, 27] = 0.05  # p_bg = 0.05 -> (1 - p_bg) = 0.95

        # 1. Ungated (gamma = 0) commits a cross-species error (predicts Potato on a Tomato GT box)
        ung = compute_species_gated_scores(
            s_det, p_s1, s2_probs, cls_to_sp, num_fg_classes=27, gating_mode="ungated"
        )
        self.assertEqual(int(ung["top1_labels"][0]), potato_lb_cid)

        # 2. Soft Species Gating across gamma in {0.25, 0.5, 1.0, 1.5}
        prev_ratio = 0.0
        for gamma in SOFT_GAMMA_GRID:
            soft = compute_species_gated_scores(
                s_det, p_s1, s2_probs, cls_to_sp, num_fg_classes=27, gating_mode="soft", gamma=gamma
            )
            expected_scores = (
                0.85 * (p_s1[0, cls_to_sp] ** float(gamma)) * (1.0 - 0.05) * s2_probs[0, :27]
            )
            np.testing.assert_allclose(soft["score_matrix"][0], expected_scores, rtol=1e-5, atol=1e-6)

            ratio_tom_to_pot = float(
                soft["score_matrix"][0, tomato_lb_cid] / soft["score_matrix"][0, potato_lb_cid]
            )
            self.assertGreater(ratio_tom_to_pot, prev_ratio)
            prev_ratio = ratio_tom_to_pot
            if gamma >= 0.5:
                self.assertEqual(int(soft["top1_labels"][0]), tomato_lb_cid)

        # 3. Hard Species Masking zeroes ALL non-tomato classes & preserves intra-tomato ranking
        hard = compute_species_gated_scores(
            s_det, p_s1, s2_probs, cls_to_sp, num_fg_classes=27, gating_mode="hard"
        )
        self.assertEqual(int(hard["top1_labels"][0]), tomato_lb_cid)
        non_tomato_mask = cls_to_sp != tomato_sp_id
        tomato_mask = cls_to_sp == tomato_sp_id
        self.assertTrue(np.all(hard["score_matrix"][0, non_tomato_mask] == 0.0))
        self.assertTrue(np.all(hard["score_matrix"][0, tomato_mask] > 0.0))
        self.assertGreater(
            float(hard["score_matrix"][0, tomato_lb_cid]),
            float(hard["score_matrix"][0, tomato_eb_cid]),
        )

        # Edge-case underflow test: even if all Tomato probabilities underflowed to 0.0, Hard Mask never picks Potato
        s2_underflow = np.zeros((1, 28), dtype=np.float32)
        s2_underflow[0, potato_lb_cid] = 1.0
        hard_uf = compute_species_gated_scores(
            s_det, p_s1, s2_underflow, cls_to_sp, num_fg_classes=27, gating_mode="hard"
        )
        self.assertEqual(float(hard_uf["score_matrix"][0, potato_lb_cid]), 0.0)
        self.assertEqual(int(cls_to_sp[int(hard_uf["top1_labels"][0])]), tomato_sp_id)

        # 4. Verify End-to-End cross-species error summary drops from 1.0 -> 0.0
        gt_records = [
            {
                "image_id": 1,
                "img_path": "dummy.jpg",
                "height": 100,
                "width": 100,
                "boxes": np.array([[10.0, 10.0, 80.0, 80.0]], dtype=np.float32),
                "labels": np.array([tomato_lb_cid], dtype=np.int64),
            }
        ]
        cache = [
            {
                "image_id": 1,
                "boxes": np.array([[10.0, 10.0, 80.0, 80.0]], dtype=np.float32),
                "s_det": s_det,
                "s1_species_probs": p_s1,
                "s2_probs": s2_probs,
            }
        ]
        _, top1_ung = decode_species_gated_predictions(cache, cls_to_sp, gating_mode="ungated")
        _, top1_soft = decode_species_gated_predictions(cache, cls_to_sp, gating_mode="soft", gamma=1.0)
        _, top1_hard = decode_species_gated_predictions(cache, cls_to_sp, gating_mode="hard")

        err_ung = summarize_e2e_cross_species_errors(gt_records, top1_ung, class_names)
        err_soft = summarize_e2e_cross_species_errors(gt_records, top1_soft, class_names)
        err_hard = summarize_e2e_cross_species_errors(gt_records, top1_hard, class_names)

        self.assertEqual(err_ung["at_fixed_020"]["cross_species_error_rate"], 1.0)
        self.assertEqual(err_soft["at_fixed_020"]["cross_species_error_rate"], 0.0)
        self.assertEqual(err_hard["at_fixed_020"]["cross_species_error_rate"], 0.0)

    def test_end_to_end_probe_runner_isolation_on_mock_workspace(self) -> None:
        # `eval_test=True` must ALWAYS be rejected
        with self.assertRaises(AssertionError):
            run_c2_hier_go_no_go_probe(eval_test=True)

        class_names = load_plantdoc_27_class_names()
        with tempfile.TemporaryDirectory() as tmpdir:
            local_dir = os.path.join(tmpdir, "local")
            persist_dir = local_dir
            ds_root = os.path.join(local_dir, "datasets", "PlantDoc")
            mc_root = os.path.join(ds_root, "multiclass")
            os.makedirs(mc_root, exist_ok=True)
            atomic_write_json(
                os.path.join(ds_root, "dataset_summary.json"),
                {
                    "dataset": "PlantDoc",
                    "split_seed": DATASET_SPLIT_SEED,
                    "class_names": class_names,
                },
            )

            for sp in ("train", "val"):
                img_d = os.path.join(mc_root, "images", sp)
                lbl_d = os.path.join(mc_root, "labels", sp)
                os.makedirs(img_d, exist_ok=True)
                os.makedirs(lbl_d, exist_ok=True)
                for idx in range(2):
                    img = np.full((120, 120, 3), 110, dtype=np.uint8)
                    img[12:84, 12:84] = (40, 160, 50)
                    cv2.imwrite(os.path.join(img_d, f"{sp}_{idx}.jpg"), img)
                    # Class 21 = Tomato_leaf_late_blight, box [12, 12, 84, 84] in 120x120 -> cx=0.4, cy=0.4, w=0.6, h=0.6
                    with open(os.path.join(lbl_d, f"{sp}_{idx}.txt"), "w", encoding="utf-8") as lf:
                        lf.write("21 0.40 0.40 0.60 0.60\n")

            runs_dir = os.path.join(persist_dir, "full_run", "runs")
            reports_dir = os.path.join(persist_dir, "full_run", "reports")
            pdoc_runs = os.path.join(runs_dir, "PlantDoc")
            os.makedirs(pdoc_runs, exist_ok=True)
            os.makedirs(reports_dir, exist_ok=True)
            atomic_write_json(
                os.path.join(reports_dir, "PlantDoc_results_val.json"),
                {"dataset": "PlantDoc", "class_names": class_names, "seed": 42, "eval_split": "val"},
            )

            for sub in ("1stage_yolo12n", "1stage_yolo12s", "stage1_1class_yolo12n"):
                w_d = os.path.join(pdoc_runs, sub, "weights")
                os.makedirs(w_d, exist_ok=True)
                atomic_write_json(
                    os.path.join(pdoc_runs, sub, ".done.json"),
                    {"completed": True, "epochs": 1, "fraction": 0.12, "seed": 42},
                )
                for fn in ("best.pt", "last.pt"):
                    with open(os.path.join(w_d, fn), "wb") as f:
                        f.write(f"LOCKED_{sub}_{fn}".encode("utf-8"))

            tiny_s2 = _Tiny28DimLinearNet(num_outputs=28)
            ckpt_payload = {
                "state_dict": tiny_s2.state_dict(),
                "backbone": "tiny_mock",
                "num_classes": 28,
                "num_fg_classes": 27,
                "n_params": sum(p.numel() for p in tiny_s2.parameters()),
                "seed": 42,
                "variant_tag": "C2_bg",
                "completed": True,
                "target_epochs": 1,
            }
            for cls_name in (
                "stage2_cls_best.pt",
                "stage2_cls_last.pt",
                "whole_image_cls_best.pt",
                "whole_image_cls_last.pt",
                "stage2_c2_bg_best.pt",
                "stage2_c2_bg_last.pt",
            ):
                torch.save(ckpt_payload, os.path.join(pdoc_runs, cls_name))

            sha_manifest_p = os.path.join(reports_dir, "seed42_checkpoints_sha256.json")
            snapshot_seed_checkpoints_sha256(
                runs_dir, datasets=("PlantDoc",), seed=42, out_json=sha_manifest_p
            )

            # Copy baseline runs into smoke_test/runs/PlantDoc for 1-epoch smoke probe execution
            smoke_pdoc_runs = os.path.join(persist_dir, "smoke_test", "runs", "PlantDoc")
            os.makedirs(os.path.dirname(smoke_pdoc_runs), exist_ok=True)
            import shutil
            shutil.copytree(pdoc_runs, smoke_pdoc_runs)

            fake_ultralytics = types.ModuleType("ultralytics")
            fake_ultralytics.YOLO = _MockYOLO

            def _mock_load_classifier(ckpt_path: str, device: Optional[str] = None):
                ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                net = _Tiny28DimLinearNet(num_outputs=int(ck["num_classes"]))
                net.load_state_dict(ck["state_dict"])
                net.eval()
                return net, ck

            with mock.patch.dict(sys.modules, {"ultralytics": fake_ultralytics}), mock.patch(
                "src.c2_hier_probe.load_classifier", side_effect=_mock_load_classifier
            ):
                res = run_c2_hier_go_no_go_probe(
                    seed=42,
                    smoke_test=True,
                    eval_test=False,
                    resume=True,
                    use_google_drive=False,
                    drive_project_dir=persist_dir,
                    local_work_dir=local_dir,
                    device="cpu",
                )

            self.assertEqual(res["eval_split"], "val")
            self.assertFalse(res["eval_test"])
            self.assertTrue(res["base_models_only_no_cbam"])
            self.assertTrue(res["zero_stage2_retraining"])
            self.assertIn(
                res["go_no_go_decision"]["verdict"],
                ("GO_FOR_PAPER_2", "NO_GO_FOLD_INTO_PAPER_1_ABLATION"),
            )
            # Soft species gating flipped Stage 2's wrong Potato prediction to Tomato -> cross-species error drops!
            self.assertGreater(
                res["go_no_go_decision"]["oracle_cross_species_share_before_%"],
                res["go_no_go_decision"]["oracle_cross_species_share_after_%"],
            )
            ver_after = verify_seed_checkpoints_sha256(runs_dir, sha_manifest_p)
            self.assertEqual(ver_after["verified_files"], 15)

    def test_c2_bg_run0012_parity_guard_and_tightened_go_no_go_rule(self) -> None:
        # 1. RUN-0012 PlantDoc VAL C2_bg parity guard (49.22% ± 0.1 pp)
        ok_info = verify_c2_bg_val_parity_with_run0012(RUN0012_PLANTDOC_C2_BG_VAL_MAP50 + 0.0004)
        self.assertLessEqual(ok_info["abs_diff"], 1e-3)

        # Contaminated Phiên 1A C2_bg = 88.55% (or any > 0.1 pp drift) MUST raise RuntimeError
        with self.assertRaises(RuntimeError):
            verify_c2_bg_val_parity_with_run0012(0.8855)
        with self.assertRaises(RuntimeError):
            verify_c2_bg_val_parity_with_run0012(RUN0012_PLANTDOC_C2_BG_VAL_MAP50 + 0.0015)

        # 2. Tightened GO_FOR_PAPER_2 decision conjunction:
        #    Requires mAP50 >= 54.0% AND delta_vs_C2_bg > 0 (p < 0.05) AND cross-species reduction >= 25%
        hier_keys = [f"C2_hier_soft_g{g:.2f}" for g in SOFT_GAMMA_GRID] + ["C2_hier_hard_mask"]

        def _eval_rule(best_map50: float, c2_bg_map50: float, delta_c2: float, p_c2: float, cs_after: float):
            by_key = {
                "C2_bg": {"mAP50": c2_bg_map50, "cross_species_err_rate_at_sdet_020": 0.40},
            }
            pw = {}
            orc = {
                "oracle_c2_bg_before_gating": {"cross_species_share_of_errors": 0.50},
            }
            for hk in hier_keys:
                is_best = hk == "C2_hier_soft_g0.50"
                m_val = best_map50 if is_best else (best_map50 - 0.02)
                by_key[hk] = {"mAP50": m_val, "cross_species_err_rate_at_sdet_020": cs_after}
                pw[f"{hk}_vs_A"] = {"delta_obs": m_val - 0.5308, "p_value": 0.02}
                pw[f"{hk}_vs_B"] = {"delta_obs": m_val - 0.5588, "p_value": 0.20}
                pw[f"{hk}_vs_C2_bg"] = {"delta_obs": delta_c2 if is_best else 0.0, "p_value": p_c2}
            for g in SOFT_GAMMA_GRID:
                orc[f"oracle_c2_hier_soft_g{g:.2f}"] = {"cross_species_share_of_errors": cs_after}
            orc["oracle_c2_hier_hard_mask"] = {"cross_species_share_of_errors": cs_after}
            return evaluate_c2_hier_go_no_go_decision(
                by_key_row=by_key,
                hier_variant_keys=hier_keys,
                pairwise_boot=pw,
                oracle_cross_species=orc,
                c2_bg_parity_info=ok_info,
            )

        # Case A (Phiên 1A false-positive bug): mAP50=85.34% >= 54%, CS drops >25%, BUT delta_vs_C2_bg = -3.21 pp < 0 -> NO_GO!
        dec_false_pos = _eval_rule(0.8534, 0.8855, -0.0321, 0.01, 0.25)
        self.assertFalse(dec_false_pos["meets_delta_vs_c2_bg_pos_sig"])
        self.assertEqual(dec_false_pos["verdict"], "NO_GO_FOLD_INTO_PAPER_1_ABLATION")

        # Case B: mAP50 >= 54%, delta_vs_C2_bg > 0, CS drops >= 25%, BUT p_value = 0.07 >= 0.05 -> NO_GO!
        dec_insig = _eval_rule(0.545, 0.4922, 0.0528, 0.07, 0.25)
        self.assertFalse(dec_insig["meets_delta_vs_c2_bg_pos_sig"])
        self.assertEqual(dec_insig["verdict"], "NO_GO_FOLD_INTO_PAPER_1_ABLATION")

        # Case C: mAP50 >= 54%, delta_vs_C2_bg > 0 (p < 0.05), BUT CS reduction only 10% (< 25%) -> NO_GO!
        dec_low_cs = _eval_rule(0.548, 0.4922, 0.0558, 0.01, 0.38)
        self.assertFalse(dec_low_cs["meets_cross_species_reduction"])
        self.assertEqual(dec_low_cs["verdict"], "NO_GO_FOLD_INTO_PAPER_1_ABLATION")

        # Case D: delta_vs_C2_bg > 0 (p < 0.05) and CS reduction >= 25%, BUT mAP50 = 53.5% < 54.0% -> NO_GO!
        dec_low_map = _eval_rule(0.535, 0.4922, 0.0428, 0.01, 0.25)
        self.assertFalse(dec_low_map["meets_map50_ge_54pct"])
        self.assertEqual(dec_low_map["verdict"], "NO_GO_FOLD_INTO_PAPER_1_ABLATION")

        # Case E: ALL 3 criteria satisfied -> GO_FOR_PAPER_2!
        dec_go = _eval_rule(0.546, 0.4922, 0.0538, 0.008, 0.25)
        self.assertTrue(dec_go["meets_map50_ge_54pct"])
        self.assertTrue(dec_go["meets_delta_vs_c2_bg_pos_sig"])
        self.assertTrue(dec_go["meets_cross_species_reduction"])
        self.assertEqual(dec_go["verdict"], "GO_FOR_PAPER_2")

    def test_seed42_all_49_production_checkpoints_sha256_untouched(self) -> None:
        runs_dir = os.path.join(DEFAULT_DRIVE_PROJECT_DIR, "full_run", "runs")
        manifest_p = os.path.join(
            DEFAULT_DRIVE_PROJECT_DIR, "full_run", "reports", "seed42_checkpoints_sha256.json"
        )
        self.assertTrue(os.path.isfile(manifest_p), f"Missing {manifest_p}")
        ver = verify_seed_checkpoints_sha256(runs_dir, manifest_p)
        self.assertEqual(ver["verified_files"], 49)

        # Also assert zero CBAM modules exist in src/model.py or src/c2_hier_probe.py
        for rel_py in ("src/model.py", "src/c2_hier_probe.py"):
            with open(os.path.join(DEFAULT_DRIVE_PROJECT_DIR, rel_py), "r", encoding="utf-8") as f:
                src_txt = f.read()
            self.assertNotIn("class CBAM", src_txt)
            self.assertNotIn("ChannelAttention", src_txt)
            self.assertNotIn("SpatialAttention", src_txt)


if __name__ == "__main__":
    unittest.main()
