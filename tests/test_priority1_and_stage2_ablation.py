"""CPU unit & smoke tests for Priority 1 (fair reporting & seed=42 reuse) and Priority 2 (C_ctx & C2_bg).

Strictly read-only with respect to production `full_run/` artifacts and never touches `test` (`EVAL_TEST=False`).
"""

import json
import math
import os
import shutil
import tempfile
import unittest

import numpy as np
from PIL import Image as PILImage
import torch
import torch.nn as nn
from torchvision import transforms

from src.config import SCHEMA_VERSION, build_default_cfg, build_workspace_paths
from src.eval import (
    compute_coco_map,
    compute_macro_f1_on_gt_classes,
    evaluate_error_decomposition,
    format_eval_device_label,
    generate_multi_benchmark_reports,
)
from src.multi_seed import _has_completed_seed_checkpoints, prepare_seed_paths_with_root_reuse
from src.stage2_ablation import (
    LETTERBOX_FILL_RGB,
    ClassBalancedLogitAdjustedLoss,
    LetterboxSquare,
    ModelEMA,
    build_cb_logit_adjustment_tensors,
    classify_proposals_by_gt_iou,
    compute_bg_suppressed_scores,
    compute_letterbox_geometry,
    decode_fair_two_stage_predictions,
    extract_padded_crop_coords,
    get_fair_stage2_transforms,
)


class TestPriority1AndStage2Ablation(unittest.TestCase):
    def test_letterbox_and_pad_ratio_025_preserve_aspect_ratio(self):
        # 1. pad_ratio = 0.25 expands box by +25% on each side (+50% total W and H -> exact aspect preserved)
        cx1, cy1, cx2, cy2 = extract_padded_crop_coords(
            [100.0, 200.0, 300.0, 250.0], img_w=1000, img_h=1000, pad_ratio=0.25
        )
        self.assertEqual((cx1, cy1, cx2, cy2), (50, 188, 350, 262))
        orig_ar = 200.0 / 50.0
        padded_ar = (cx2 - cx1) / float(cy2 - cy1)
        self.assertAlmostEqual(padded_ar, orig_ar, delta=0.1)

        # 2. LetterboxSquare(224) on wide 200x50 red crop -> inner 224x56 (exact 4.0 aspect ratio!)
        lb = LetterboxSquare(imgsz=224, fill=LETTERBOX_FILL_RGB)
        wide_img = PILImage.new("RGB", (200, 50), (240, 20, 30))
        out_wide = lb(wide_img)
        self.assertEqual(out_wide.size, (224, 224))
        nw, nh, pad_l, pad_t = compute_letterbox_geometry(200, 50, 224)
        self.assertEqual((nw, nh, pad_l, pad_t), (224, 56, 0, 84))
        self.assertAlmostEqual(nw / float(nh), 200.0 / 50.0, places=6)

        arr = np.asarray(out_wide)
        # Top and bottom padding strips must equal exact neutral gray fill (114, 114, 114)
        self.assertTrue(np.all(arr[:pad_t, :, :] == 114))
        self.assertTrue(np.all(arr[pad_t + nh :, :, :] == 114))
        # Center active strip must preserve the red foreground content
        self.assertTrue(np.all(arr[pad_t + 2 : pad_t + nh - 2, :, 0] > 200))

        # 3. Disease-safe transforms must have zero hue jitter (`hue` is None)
        train_tf, _ = get_fair_stage2_transforms(224)
        cj_list = [t for t in train_tf.transforms if isinstance(t, transforms.ColorJitter)]
        self.assertEqual(len(cj_list), 1)
        self.assertIsNone(cj_list[0].hue)

    def test_cb_logit_adjusted_loss_and_model_ema_one_step(self):
        # Realistic TomatoVillage-like extreme imbalance + (C+1) background class (id=6)
        counts = {0: 363, 1: 9841, 2: 1409, 3: 155, 4: 112, 5: 2791, 6: 3500}
        cb_w, la_off = build_cb_logit_adjustment_tensors(
            counts, total_classes=7, num_fg_classes=6, cb_beta=0.999, la_tau=0.35
        )
        self.assertEqual(cb_w.shape, (7,))
        self.assertEqual(la_off.shape, (7,))
        # Rare class 4 (112 crops) must receive ~9.4x higher CB weight than majority class 1 (9841 crops)
        ratio_rare_to_maj = float(cb_w[4] / cb_w[1])
        self.assertGreater(ratio_rare_to_maj, 8.5)
        # Background class (index 6) logit offset must remain strictly 0.0
        self.assertAlmostEqual(float(la_off[6]), 0.0, places=7)

        torch.manual_seed(42)
        tiny_net = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(8, 7),
        )
        ema = ModelEMA(tiny_net, decay=0.999, tau=200.0)
        init_ema_w = ema.ema[3].weight.detach().clone()

        criterion = ClassBalancedLogitAdjustedLoss(cb_w, la_off, label_smoothing=0.03)
        opt = torch.optim.AdamW(tiny_net.parameters(), lr=1e-2)

        xb = torch.randn(8, 3, 32, 32)
        yb = torch.tensor([0, 1, 2, 3, 4, 5, 6, 4], dtype=torch.long)
        opt.zero_grad()
        logits = tiny_net(xb)
        loss = criterion(logits, yb)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(tiny_net[3].weight.grad)
        self.assertGreater(float(tiny_net[3].weight.grad.norm()), 0.0)
        opt.step()
        ema.update(tiny_net)

        self.assertEqual(ema.updates, 1)
        expected_d = 0.999 * (1.0 - math.exp(-1.0 / 200.0))
        expected_w = init_ema_w * expected_d + tiny_net[3].weight.detach() * (1.0 - expected_d)
        self.assertTrue(torch.allclose(ema.ema[3].weight, expected_w, atol=1e-6))

    def test_proposal_mining_iou_thresholds_and_bg_suppressed_fusion(self):
        gt_boxes = np.array([[0.0, 0.0, 100.0, 100.0]], dtype=np.float32)
        gt_labels = np.array([2], dtype=np.int64)
        pred_boxes = np.array(
            [
                [0.0, 0.0, 100.0, 100.0],     # IoU = 1.00 >= 0.50 -> positive (label=2)
                [10.0, 10.0, 100.0, 100.0],   # IoU = 0.81 >= 0.50 -> positive (label=2)
                [45.0, 45.0, 100.0, 100.0],   # IoU = 0.3025 in [0.20, 0.50) -> ignored
                [200.0, 200.0, 280.0, 280.0], # IoU = 0.00 < 0.20 -> hard-negative BG (label=3)
            ],
            dtype=np.float32,
        )
        pred_scores = np.array([0.92, 0.75, 0.60, 0.45], dtype=np.float32)
        part = classify_proposals_by_gt_iou(
            pred_boxes, pred_scores, gt_boxes, gt_labels, num_fg_classes=3, pos_iou_thr=0.50, bg_iou_thr=0.20
        )
        self.assertEqual(len(part["positives"]), 2)
        self.assertTrue(all(p["label"] == 2 for p in part["positives"]))
        self.assertEqual(part["ignored_count"], 1)
        self.assertEqual(len(part["backgrounds"]), 1)
        self.assertEqual(part["backgrounds"][0]["label"], 3)

        # Negative healthy leaf (0 GT boxes) -> 100% proposals assigned to background class C=3
        part_neg = classify_proposals_by_gt_iou(
            pred_boxes[:2], pred_scores[:2], np.zeros((0, 4)), np.zeros((0,)), num_fg_classes=3
        )
        self.assertEqual(len(part_neg["positives"]), 0)
        self.assertEqual(len(part_neg["backgrounds"]), 2)
        self.assertTrue(all(b["label"] == 3 for b in part_neg["backgrounds"]))

        # Background-suppressed score fusion: `s_det * (1 - p_bg) * p_c`
        s_det = np.array([0.80, 0.50], dtype=np.float32)
        probs = np.array(
            [
                [0.85, 0.05, 0.05, 0.05],  # true lesion: p_bg=0.05 -> 0.80 * 0.95 * 0.85 = 0.6460
                [0.18, 0.05, 0.02, 0.75],  # healthy leaf FP: p_bg=0.75 -> 0.50 * 0.25 * 0.18 = 0.0225 (< 0.20!)
            ],
            dtype=np.float32,
        )
        sc = compute_bg_suppressed_scores(s_det, probs, num_fg_classes=3, fusion_mode="joint")
        self.assertEqual(sc["top1_labels"].tolist(), [0, 0])
        self.assertAlmostEqual(float(sc["top1_joint_scores"][0]), 0.80 * 0.95 * 0.85, places=6)
        self.assertAlmostEqual(float(sc["top1_joint_scores"][1]), 0.50 * 0.25 * 0.18, places=6)
        self.assertLess(float(sc["top1_joint_scores"][1]), 0.05)

        sc_alpha = compute_bg_suppressed_scores(
            s_det, probs, num_fg_classes=3, fusion_mode="alpha", alpha=0.4
        )
        expected_a = (0.80 ** 0.4) * ((0.95 * 0.85) ** 0.6)
        self.assertAlmostEqual(float(sc_alpha["top1_coco_scores"][0]), expected_a, places=5)

        cache = [{"image_id": 1, "boxes": pred_boxes[:2], "s_det": s_det, "probs": probs}]
        p_coco, p_top1 = decode_fair_two_stage_predictions(cache, num_fg_classes=3, fusion_mode="joint")
        self.assertEqual(len(p_coco), 1)
        self.assertEqual(len(p_top1[0]["boxes"]), 2)

    def test_priority1_reporting_guards_and_seed42_reuse(self):
        self.assertEqual(format_eval_device_label("cuda", "Tesla T4"), "CUDA:Tesla T4")
        self.assertEqual(format_eval_device_label("cpu", "CPU"), "CPU")

        # Macro-F1 must ignore spurious predictions in classes absent from ground truth
        y_true = [0, 0, 1, 1]
        y_pred = [0, 2, 1, 1]  # class 2 is absent from y_true
        f1_gt = compute_macro_f1_on_gt_classes(y_true, y_pred)
        # Class 0: TP=1, FN=1, FP=0 -> F1=2/3; Class 1: TP=2, FN=0, FP=0 -> F1=1.0 -> Mean = 5/6
        self.assertAlmostEqual(f1_gt, (2.0 / 3.0 + 1.0) / 2.0, places=6)

        # Negative background FP metrics & Box-Weighted mAP@50
        gt_recs = [
            {
                "image_id": 1,
                "width": 100,
                "height": 100,
                "boxes": np.array([[10, 10, 50, 50], [55, 55, 90, 90]], dtype=np.float32),
                "labels": np.array([0, 0], dtype=np.int64),
            },
            {
                "image_id": 2,
                "width": 100,
                "height": 100,
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
            },
        ]
        preds = [
            {
                "image_id": 1,
                "boxes": np.array([[10, 10, 50, 50], [55, 55, 90, 90]], dtype=np.float32),
                "scores": np.array([0.9, 0.85], dtype=np.float32),
                "labels": np.array([0, 0], dtype=np.int64),
            },
            {
                "image_id": 2,
                "boxes": np.array([[5, 5, 30, 30], [40, 40, 70, 70]], dtype=np.float32),
                "scores": np.array([0.35, 0.10], dtype=np.float32),
                "labels": np.array([0, 1], dtype=np.int64),
            },
        ]
        err = evaluate_error_decomposition(gt_recs, preds, num_classes=2, conf_thr=0.20)
        self.assertEqual(err["num_neg_images"], 1)
        self.assertAlmostEqual(err["neg_fp_per_img"], 1.0, places=6)
        self.assertAlmostEqual(err["neg_false_alarm_rate"], 1.0, places=6)
        cm = compute_coco_map(gt_recs, preds, num_classes=2)
        self.assertIn("box_weighted_mAP50", cm)

        # Verify mixed-hardware guard on existing 3 JSON reports copied to temp dir
        proj_rep = "/content/drive/MyDrive/two_stage_benchmark/full_run/reports"
        if os.path.isdir(proj_rep):
            tmp_dir = tempfile.mkdtemp(prefix="r2_test_rep_")
            try:
                for fn in ("CoffeeLeafCO_results_val.json", "PlantDoc_results_val.json", "TomatoVillage_results_val.json"):
                    src_f = os.path.join(proj_rep, fn)
                    if os.path.exists(src_f):
                        shutil.copy2(src_f, os.path.join(tmp_dir, fn))
                res_rep = generate_multi_benchmark_reports(
                    reports_dir=tmp_dir, eval_split="val", schema_version=SCHEMA_VERSION, show_plots=False
                )
                df_det = res_rep["df_det_all"]
                self.assertIn("eval_device", df_det.columns)
                self.assertEqual(set(df_det["eval_device"].unique()), {"CUDA:Tesla T4"})

                # Also verify mixed-hardware warning path when one copied report is marked CPU
                pd_tmp = os.path.join(tmp_dir, "PlantDoc_results_val.json")
                with open(pd_tmp, "r", encoding="utf-8") as f:
                    pd_obj = json.load(f)
                pd_obj["eval_device"] = "cpu"
                pd_obj["eval_gpu_name"] = "CPU"
                pd_obj["eval_device_label"] = "CPU"
                for r in pd_obj["detection_results"]:
                    r["eval_device"] = "CPU"
                with open(pd_tmp, "w", encoding="utf-8") as f:
                    json.dump(pd_obj, f)
                res_mixed = generate_multi_benchmark_reports(
                    reports_dir=tmp_dir, eval_split="val", schema_version=SCHEMA_VERSION, show_plots=False
                )
                self.assertEqual(
                    set(res_mixed["df_det_all"]["eval_device"].unique()), {"CUDA:Tesla T4", "CPU"}
                )

                # Verify seed=42 reuse detects existing full_run/runs checkpoints without retraining
                cfg_full = build_default_cfg(smoke_test=False, seed=42)
                root_paths = build_workspace_paths(smoke_test=False, use_google_drive=True)
                self.assertTrue(
                    _has_completed_seed_checkpoints(
                        os.path.join(root_paths.runs_dir, "PlantDoc"), cfg_full, seed=42
                    )
                )
                tmp_local = tempfile.mkdtemp(prefix="r2_seed42_")
                try:
                    fake_seed_paths = build_workspace_paths(
                        smoke_test=False,
                        use_google_drive=False,
                        drive_project_dir=tmp_local,
                        local_work_dir=tmp_local,
                        seed_subdir="seed_42",
                    )
                    resolved = prepare_seed_paths_with_root_reuse(
                        "PlantDoc", 42, cfg_full, root_paths, fake_seed_paths, resume=True
                    )
                    self.assertTrue(
                        _has_completed_seed_checkpoints(
                            os.path.join(resolved.runs_dir, "PlantDoc"), cfg_full, seed=42
                        )
                    )
                finally:
                    shutil.rmtree(tmp_local, ignore_errors=True)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
