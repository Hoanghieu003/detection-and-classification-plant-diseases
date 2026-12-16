"""Systematic error analysis: Top-K worst failures, confusion pairs & cross-species diagnostics."""

import argparse
from collections import Counter
import json
import os
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

from .config import atomic_write_json


def _extract_species_prefix(class_name: str) -> str:
    """Infer plant species token from class name (e.g. `Tomato_Early_blight` -> `tomato`)."""
    cleaned = class_name.strip().replace("-", "_")
    if not cleaned:
        return ""
    tok = cleaned.split("_")[0].lower()
    if tok == "bell":
        return "bell_pepper"
    return tok


def _greedy_match_by_iou(
    gt_boxes: torch.Tensor,
    pred_boxes: torch.Tensor,
    iou_thr: float = 0.50,
) -> List[tuple]:
    """Deterministic one-to-one greedy matching sorted by descending IoU."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    ious = box_iou(gt_boxes, pred_boxes).numpy()
    g_idxs, p_idxs = np.where(ious >= iou_thr)
    pairs = [
        (float(ious[g_i, p_i]), int(g_i), int(p_i))
        for g_i, p_i in zip(g_idxs.tolist(), p_idxs.tolist())
    ]
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_g, used_p = set(), set()
    matches = []
    for iou_val, g_i, p_i in pairs:
        if g_i in used_g or p_i in used_p:
            continue
        used_g.add(g_i)
        used_p.add(p_i)
        matches.append((g_i, p_i, iou_val))
    return matches


def collect_error_cases(
    gt_records: List[Dict[str, Any]],
    preds_top1: List[Dict[str, Any]],
    class_names: Sequence[str],
    conf_thr: float = 0.20,
    iou_thr: float = 0.50,
    score_mode: str = "joint",
) -> Dict[str, Any]:
    """Collect structured error cases using descending-IoU 1-to-1 matching on fair operating scores.

    Args:
        score_mode: `"joint"` uses `joint_scores = s_det * p_cls` (fair parity with 1-Stage);
            `"s_det"` uses raw Stage 1 confidence `s_det`.
    """
    misclassifications: List[Dict[str, Any]] = []
    false_negatives: List[Dict[str, Any]] = []
    false_positives: List[Dict[str, Any]] = []
    confusion_counter: Counter = Counter()
    species_confusion_counter: Counter = Counter()

    total_gt = 0
    matched_correct = 0
    cross_species_errors = 0
    intra_species_errors = 0
    fp_background = 0
    fp_mislocalized = 0
    fp_duplicate = 0

    for rec, pr in zip(gt_records, preds_top1):
        gt_boxes = torch.tensor(rec["boxes"], dtype=torch.float32)
        gt_labels = rec["labels"]
        total_gt += len(gt_boxes)
        img_area = float(max(1, rec["width"] * rec["height"]))

        det_scores = pr.get("s_det", pr["scores"])
        joint_scores = pr.get("joint_scores", pr["scores"])
        cls_probs = pr.get("p_cls", pr["scores"])
        filter_scores = det_scores if score_mode == "s_det" else joint_scores
        keep = filter_scores >= conf_thr

        p_boxes = torch.tensor(pr["boxes"][keep], dtype=torch.float32)
        p_labels = pr["labels"][keep]
        p_scores = joint_scores[keep]
        p_fused = pr["scores"][keep]
        p_sdet = det_scores[keep]
        p_pcls = cls_probs[keep]

        ious = (
            box_iou(gt_boxes, p_boxes).numpy()
            if len(gt_boxes) > 0 and len(p_boxes) > 0
            else np.zeros((len(gt_boxes), len(p_boxes)), dtype=np.float32)
        )
        matches = _greedy_match_by_iou(gt_boxes, p_boxes, iou_thr=iou_thr)
        matched_gt_map = {g_i: (p_i, iou_v) for g_i, p_i, iou_v in matches}
        used_pred = {p_i for _, p_i, _ in matches}

        for g_i in range(len(gt_boxes)):
            g_lbl = int(gt_labels[g_i])
            gx1, gy1, gx2, gy2 = map(float, rec["boxes"][g_i])
            gt_area_ratio = ((gx2 - gx1) * (gy2 - gy1)) / img_area
            t_name = class_names[g_lbl] if 0 <= g_lbl < len(class_names) else str(g_lbl)

            if g_i in matched_gt_map:
                best_p, best_iou = matched_gt_map[g_i]
                p_lbl = int(p_labels[best_p])
                if p_lbl == g_lbl:
                    matched_correct += 1
                else:
                    p_name = class_names[p_lbl] if 0 <= p_lbl < len(class_names) else str(p_lbl)
                    t_sp = _extract_species_prefix(t_name)
                    p_sp = _extract_species_prefix(p_name)
                    is_cross = t_sp != p_sp
                    if is_cross:
                        cross_species_errors += 1
                    else:
                        intra_species_errors += 1
                    confusion_counter[(t_name, p_name)] += 1
                    species_confusion_counter[(t_sp, p_sp)] += 1
                    misclassifications.append(
                        {
                            "error_type": "misclassification",
                            "severity": float(p_scores[best_p]),
                            "image_id": rec["image_id"],
                            "img_path": rec["img_path"],
                            "gt_class": t_name,
                            "pred_class": p_name,
                            "gt_species": t_sp,
                            "pred_species": p_sp,
                            "cross_species": bool(is_cross),
                            "iou": round(best_iou, 4),
                            "score": round(float(p_scores[best_p]), 4),
                            "fused_score": round(float(p_fused[best_p]), 4),
                            "s_det": round(float(p_sdet[best_p]), 4),
                            "p_cls": round(float(p_pcls[best_p]), 4),
                            "gt_area_ratio": round(gt_area_ratio, 5),
                            "gt_box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                            "pred_box": [round(float(v), 1) for v in p_boxes[best_p].tolist()],
                        }
                    )
            else:
                best_iou = float(np.max(ious[g_i])) if len(p_boxes) > 0 else 0.0
                false_negatives.append(
                    {
                        "error_type": "false_negative_loc",
                        "severity": round(gt_area_ratio, 5),
                        "image_id": rec["image_id"],
                        "img_path": rec["img_path"],
                        "gt_class": t_name,
                        "pred_class": "MISSED",
                        "gt_species": _extract_species_prefix(t_name),
                        "pred_species": "",
                        "cross_species": False,
                        "iou": round(best_iou, 4),
                        "score": 0.0,
                        "fused_score": 0.0,
                        "s_det": 0.0,
                        "p_cls": 0.0,
                        "gt_area_ratio": round(gt_area_ratio, 5),
                        "gt_box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                        "pred_box": [],
                    }
                )

        # Unmatched operating-threshold predictions -> False Positives (background / misloc / dup)
        for p_i in range(len(p_boxes)):
            if p_i in used_pred:
                continue
            p_lbl = int(p_labels[p_i])
            p_name = class_names[p_lbl] if 0 <= p_lbl < len(class_names) else str(p_lbl)
            px1, py1, px2, py2 = map(float, p_boxes[p_i].tolist())
            max_iou = float(np.max(ious[:, p_i])) if len(gt_boxes) > 0 else 0.0
            if max_iou < 0.10:
                fp_subtype = "fp_background"
                fp_background += 1
            elif max_iou < iou_thr:
                fp_subtype = "fp_mislocalized"
                fp_mislocalized += 1
            else:
                fp_subtype = "fp_duplicate"
                fp_duplicate += 1
            false_positives.append(
                {
                    "error_type": fp_subtype,
                    "severity": float(p_scores[p_i]),
                    "image_id": rec["image_id"],
                    "img_path": rec["img_path"],
                    "gt_class": "BACKGROUND" if fp_subtype == "fp_background" else "UNMATCHED_GT",
                    "pred_class": p_name,
                    "gt_species": "",
                    "pred_species": _extract_species_prefix(p_name),
                    "cross_species": False,
                    "iou": round(max_iou, 4),
                    "score": round(float(p_scores[p_i]), 4),
                    "fused_score": round(float(p_fused[p_i]), 4),
                    "s_det": round(float(p_sdet[p_i]), 4),
                    "p_cls": round(float(p_pcls[p_i]), 4),
                    "gt_area_ratio": 0.0,
                    "gt_box": [],
                    "pred_box": [round(px1, 1), round(py1, 1), round(px2, 1), round(py2, 1)],
                }
            )

    misclassifications.sort(key=lambda x: -x["severity"])
    false_negatives.sort(key=lambda x: -x["severity"])
    false_positives.sort(key=lambda x: -x["severity"])

    n_mis = len(misclassifications)
    summary = {
        "score_mode": score_mode,
        "conf_thr": float(conf_thr),
        "iou_thr": float(iou_thr),
        "total_gt_boxes": int(total_gt),
        "matched_correct": int(matched_correct),
        "num_misclassifications": int(n_mis),
        "num_cross_species_misclassifications": int(cross_species_errors),
        "num_intra_species_misclassifications": int(intra_species_errors),
        "cross_species_error_rate": round(cross_species_errors / max(1, n_mis), 4),
        "intra_species_error_rate": round(intra_species_errors / max(1, n_mis), 4),
        "num_false_negatives": int(len(false_negatives)),
        "num_false_positives": int(len(false_positives)),
        "num_fp_background": int(fp_background),
        "num_fp_mislocalized": int(fp_mislocalized),
        "num_fp_duplicate": int(fp_duplicate),
    }
    confusion_pairs = [
        {"true_class": t, "pred_class": p, "count": int(cnt)}
        for (t, p), cnt in confusion_counter.most_common()
    ]
    species_confusion_pairs = [
        {
            "true_species": t,
            "pred_species": p,
            "cross_species": bool(t != p),
            "count": int(cnt),
        }
        for (t, p), cnt in species_confusion_counter.most_common()
    ]
    return {
        "summary": summary,
        "misclassifications": misclassifications,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "confusion_pairs": confusion_pairs,
        "species_confusion_pairs": species_confusion_pairs,
    }


def export_top_k_errors(
    gt_records: List[Dict[str, Any]],
    preds_top1: List[Dict[str, Any]],
    class_names: Sequence[str],
    out_dir: str,
    model_tag: str,
    top_k: int = 20,
    conf_thr: float = 0.20,
    iou_thr: float = 0.50,
    score_mode: str = "joint",
    save_grid: bool = True,
) -> Dict[str, Any]:
    """Export Top-K worst error cases, confusion pairs & optional visual contact sheet."""
    os.makedirs(out_dir, exist_ok=True)
    analysis = collect_error_cases(
        gt_records,
        preds_top1,
        class_names,
        conf_thr=conf_thr,
        iou_thr=iou_thr,
        score_mode=score_mode,
    )

    # Combine top errors prioritizing high-confidence misclassifications, FPs, then large FNs
    ranked = (
        analysis["misclassifications"][:top_k]
        + analysis["false_positives"][: max(0, top_k // 2)]
        + analysis["false_negatives"][: max(0, top_k // 2)]
    )
    ranked.sort(key=lambda x: (0 if x["error_type"] == "misclassification" else 1, -x["severity"]))
    top_errors = ranked[:top_k]

    df_top = pd.DataFrame(top_errors)
    top_csv = os.path.join(out_dir, f"top{top_k}_errors_{model_tag}.csv")
    df_top.to_csv(top_csv, index=False)

    df_conf = pd.DataFrame(analysis["confusion_pairs"])
    conf_csv = os.path.join(out_dir, f"confusion_pairs_{model_tag}.csv")
    df_conf.to_csv(conf_csv, index=False)

    df_sp_conf = pd.DataFrame(analysis["species_confusion_pairs"])
    sp_conf_csv = os.path.join(out_dir, f"species_confusion_{model_tag}.csv")
    df_sp_conf.to_csv(sp_conf_csv, index=False)

    summary_json = os.path.join(out_dir, f"error_summary_{model_tag}.json")
    atomic_write_json(
        summary_json,
        {
            "model_tag": model_tag,
            "summary": analysis["summary"],
            "top_confusion_pairs": analysis["confusion_pairs"][:20],
            "top_species_confusion_pairs": analysis["species_confusion_pairs"][:20],
            "top_errors_csv": top_csv,
            "confusion_pairs_csv": conf_csv,
            "species_confusion_csv": sp_conf_csv,
        },
    )

    grid_path: Optional[str] = None
    if save_grid and len(top_errors) > 0:
        import matplotlib.pyplot as plt

        n_show = min(len(top_errors), top_k)
        cols = 4
        rows = int(np.ceil(n_show / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.8 * rows))
        axes_flat = np.atleast_1d(axes).ravel()
        for ax in axes_flat[n_show:]:
            ax.axis("off")

        for ax, err in zip(axes_flat, top_errors[:n_show]):
            img = cv2.imread(err["img_path"])
            if img is None:
                ax.axis("off")
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if err["gt_box"]:
                x1, y1, x2, y2 = map(int, err["gt_box"])
                cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (16, 185, 129), 2)
            if err["pred_box"]:
                x1, y1, x2, y2 = map(int, err["pred_box"])
                cv2.rectangle(img_rgb, (x1, y1), (x2, y2), (239, 68, 68), 2)
            ax.imshow(img_rgb)
            ax.set_title(
                f"{err['error_type']} (s={err['score']:.2f})\nGT:{err['gt_class']}\nP:{err['pred_class']}",
                fontsize=7.5,
            )
            ax.axis("off")

        plt.tight_layout()
        grid_path = os.path.join(out_dir, f"top{top_k}_errors_{model_tag}.png")
        plt.savefig(grid_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    return {
        "summary": analysis["summary"],
        "top_errors_csv": top_csv,
        "confusion_pairs_csv": conf_csv,
        "species_confusion_csv": sp_conf_csv,
        "summary_json": summary_json,
        "grid_png": grid_path,
    }


def analyze_oracle_gt_crop_errors(
    s2_root: str,
    eval_split: str,
    stage2_cls: torch.nn.Module,
    class_names: Sequence[str],
    eval_gt: List[Dict[str, Any]],
    cls_imgsz: int = 224,
    cls_batch: int = 64,
    workers: int = 2,
    device: Optional[str] = None,
    restrict_to_eval_gt: bool = False,
) -> Dict[str, Any]:
    """Analyze pure Stage 2 classification errors on Oracle GT crops (cross-species vs intra-species)."""
    from torch.utils.data import DataLoader
    from .config import get_device
    from .dataset import ManifestImageDataset, get_cls_transforms

    dev = device or get_device()
    _, eval_tf = get_cls_transforms(cls_imgsz)
    allowed_sources = {r["img_path"] for r in eval_gt} if restrict_to_eval_gt else None
    crop_ds = ManifestImageDataset(
        os.path.join(s2_root, f"{eval_split}_manifest.json"),
        transform=eval_tf,
        allowed_sources=allowed_sources,
    )
    if len(crop_ds) == 0:
        return {"summary": {"num_crops": 0}, "top_confusion_pairs": [], "top_species_confusion_pairs": []}

    crop_loader = DataLoader(crop_ds, batch_size=cls_batch, shuffle=False, num_workers=workers)
    stage2_cls.eval()
    preds_all: List[int] = []
    tgts_all: List[int] = []
    with torch.no_grad():
        for xb, yb in crop_loader:
            xb = xb.to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                logits = stage2_cls(xb)
            preds_all.extend(logits.argmax(dim=1).cpu().tolist())
            tgts_all.extend(yb.tolist())

    conf_counter: Counter = Counter()
    sp_counter: Counter = Counter()
    correct = 0
    cross_sp = 0
    intra_sp = 0
    for t_lbl, p_lbl in zip(tgts_all, preds_all):
        if t_lbl == p_lbl:
            correct += 1
            continue
        t_name = class_names[t_lbl] if 0 <= t_lbl < len(class_names) else str(t_lbl)
        p_name = class_names[p_lbl] if 0 <= p_lbl < len(class_names) else str(p_lbl)
        t_sp = _extract_species_prefix(t_name)
        p_sp = _extract_species_prefix(p_name)
        if t_sp != p_sp:
            cross_sp += 1
        else:
            intra_sp += 1
        conf_counter[(t_name, p_name)] += 1
        sp_counter[(t_sp, p_sp)] += 1

    n_total = len(tgts_all)
    n_err = n_total - correct
    return {
        "summary": {
            "num_crops": int(n_total),
            "correct": int(correct),
            "top1_acc": round(correct / max(1, n_total), 4),
            "num_misclassifications": int(n_err),
            "num_cross_species_misclassifications": int(cross_sp),
            "num_intra_species_misclassifications": int(intra_sp),
            "cross_species_error_rate": round(cross_sp / max(1, n_err), 4),
            "intra_species_error_rate": round(intra_sp / max(1, n_err), 4),
        },
        "top_confusion_pairs": [
            {"true_class": t, "pred_class": p, "count": int(cnt)}
            for (t, p), cnt in conf_counter.most_common(20)
        ],
        "top_species_confusion_pairs": [
            {
                "true_species": t,
                "pred_species": p,
                "cross_species": bool(t != p),
                "count": int(cnt),
            }
            for (t, p), cnt in sp_counter.most_common(20)
        ],
    }


def run_error_analysis_for_dataset(
    ds_name: str,
    cfg: Optional[Dict[str, Any]] = None,
    paths: Optional[Any] = None,
    eval_test: bool = False,
    smoke_test: bool = False,
    seed: int = 42,
    top_k: int = 20,
    save_grid: bool = True,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Run eval-only diagnostic error analysis on saved checkpoints for A, B, C & Oracle GT.

    Never retrains any model and strictly respects `eval_test=False` (VAL ONLY by default).
    """
    from ultralytics import YOLO
    from .config import build_default_cfg, build_workspace_paths, get_device
    from .dataset import load_gt_records
    from .eval import (
        decode_two_stage_predictions,
        infer_one_stage,
        infer_two_stage_raw_cache,
    )
    from .model import load_classifier

    dev = device or get_device()
    cfg = cfg or build_default_cfg(smoke_test=smoke_test, seed=seed)
    paths = paths or build_workspace_paths(smoke_test=smoke_test)
    eval_split = "test" if eval_test else "val"

    ds_root = os.path.join(paths.datasets_dir, ds_name)
    mc_root = os.path.join(ds_root, "multiclass")
    s2_root = os.path.join(ds_root, "stage2_crops")
    exp_dir = os.path.join(paths.runs_dir, ds_name)
    out_dir = os.path.join(paths.reports_dir, "error_analysis", f"{ds_name}_{eval_split}")
    os.makedirs(out_dir, exist_ok=True)

    with open(os.path.join(ds_root, "dataset_summary.json"), "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    class_names = ds_summary["class_names"]
    num_classes = len(class_names)

    eval_gt = load_gt_records(
        mc_root, eval_split, max_imgs=cfg["smoke_max_eval_imgs"], seed=seed
    )

    # Read best_alpha_val and best_op_thrs from existing eval JSON if available
    best_alpha = 0.5
    best_op_thrs: Dict[str, float] = {}
    res_json = os.path.join(paths.reports_dir, f"{ds_name}_results_{eval_split}.json")
    if os.path.exists(res_json):
        try:
            with open(res_json, "r", encoding="utf-8") as f:
                res_obj = json.load(f)
            best_alpha = float(res_obj.get("best_alpha_val", 0.5))
            best_op_thrs = dict(res_obj.get("eval_protocol", {}).get("best_op_thrs_val", {}))
        except Exception:
            pass

    w_1n = os.path.join(exp_dir, "1stage_yolo12n", "weights", "best.pt")
    w_1s = os.path.join(exp_dir, "1stage_yolo12s", "weights", "best.pt")
    w_s1 = os.path.join(exp_dir, "stage1_1class_yolo12n", "weights", "best.pt")
    w_s2 = os.path.join(exp_dir, "stage2_cls_best.pt")
    for p in (w_1n, w_1s, w_s1, w_s2):
        assert os.path.exists(p), f"Không tìm thấy checkpoint bắt buộc cho error analysis: {p}"

    print(
        f"🔍 Chạy Error Analysis (eval-only, device={dev}) trên {ds_name} [{eval_split.upper()}, "
        f"N={len(eval_gt)} ảnh, alpha={best_alpha}]..."
    )
    m_1n = YOLO(w_1n)
    m_1s = YOLO(w_1s)
    m_s1 = YOLO(w_s1)
    stage2_cls, _ = load_classifier(w_s2, device=dev)

    op_thr = float(cfg["op_conf_thr"])
    b_thr_2s = best_op_thrs.get("2stage")
    # Boxes with score < min_ea_conf can never pass `s_det >= thr` or `s_det * p_cls >= thr`,
    # and greedy NMS is strictly descending by score so pre-filtering at min_ea_conf is exact.
    min_ea_conf = min(op_thr, float(b_thr_2s)) if b_thr_2s is not None else op_thr

    _, p1n_top1, _ = infer_one_stage(
        m_1n,
        eval_gt,
        imgsz=cfg["det_imgsz"],
        conf_thr=op_thr,
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    _, p1s_top1, _ = infer_one_stage(
        m_1s,
        eval_gt,
        imgsz=cfg["det_imgsz"],
        conf_thr=op_thr,
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    s2_cache, _ = infer_two_stage_raw_cache(
        m_s1,
        stage2_cls,
        eval_gt,
        num_classes,
        det_imgsz=cfg["det_imgsz"],
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=cfg["pad_ratio"],
        s1_conf=min_ea_conf,
        s1_iou=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"],
        alpha=best_alpha,
        include_decode_in_timing=False,
        device=dev,
    )
    _, p2s_top1 = decode_two_stage_predictions(
        s2_cache,
        alpha=best_alpha,
        topk_per_box=cfg["topk_per_box"],
        score_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
    )

    results_map: Dict[str, Any] = {}
    configs = [
        ("1stage_yolo12n_op020", p1n_top1, op_thr, "joint"),
        ("1stage_yolo12s_op020", p1s_top1, op_thr, "joint"),
        ("2stage_joint_op020", p2s_top1, op_thr, "joint"),
        ("2stage_sdet_op020", p2s_top1, op_thr, "s_det"),
    ]
    if b_thr_2s is not None and abs(float(b_thr_2s) - op_thr) > 1e-6:
        configs.append((f"2stage_joint_best{b_thr_2s:.3f}", p2s_top1, float(b_thr_2s), "joint"))

    for tag, preds_t1, thr, smode in configs:
        results_map[tag] = export_top_k_errors(
            eval_gt,
            preds_t1,
            class_names,
            out_dir=out_dir,
            model_tag=tag,
            top_k=top_k,
            conf_thr=thr,
            iou_thr=0.50,
            score_mode=smode,
            save_grid=save_grid,
        )

    oracle_diag = analyze_oracle_gt_crop_errors(
        s2_root=s2_root,
        eval_split=eval_split,
        stage2_cls=stage2_cls,
        class_names=class_names,
        eval_gt=eval_gt,
        cls_imgsz=cfg["cls_imgsz"],
        cls_batch=cfg["cls_batch"],
        workers=cfg["workers"],
        device=dev,
        restrict_to_eval_gt=smoke_test,
    )

    consolidated = {
        "dataset": ds_name,
        "eval_split": eval_split,
        "eval_device": dev,
        "num_eval_images": len(eval_gt),
        "best_alpha_val": best_alpha,
        "op_conf_thr": op_thr,
        "best_op_thrs_val": best_op_thrs,
        "models": {k: v["summary"] for k, v in results_map.items()},
        "oracle_gt_crop_diagnostics": oracle_diag,
        "artifacts": {
            k: {ak: av for ak, av in v.items() if ak != "summary"} for k, v in results_map.items()
        },
    }
    comp_json = os.path.join(out_dir, f"error_analysis_comparison_{ds_name}_{eval_split}.json")
    atomic_write_json(comp_json, consolidated)

    rows = []
    for tag, info in results_map.items():
        s = info["summary"]
        rows.append(
            {
                "Model / Mode": tag,
                "Thr": s["conf_thr"],
                "Correct": s["matched_correct"],
                "Miscls": s["num_misclassifications"],
                "Cross-Sp": f"{s['num_cross_species_misclassifications']} ({s['cross_species_error_rate']*100:.1f}%)",
                "Intra-Sp": f"{s['num_intra_species_misclassifications']} ({s['intra_species_error_rate']*100:.1f}%)",
                "FN (Miss)": s["num_false_negatives"],
                "FP Total": s["num_false_positives"],
                "FP Bg": s["num_fp_background"],
                "FP Misloc": s["num_fp_mislocalized"],
                "FP Dup": s["num_fp_duplicate"],
            }
        )
    print("\n📊 TỔNG HỢP PHÂN TÍCH LỖI (ERROR ANALYSIS SUMMARY):")
    print(pd.DataFrame(rows).to_string(index=False))
    os_sum = oracle_diag["summary"]
    print(
        f"\n🔬 Oracle GT Crops (Stage 2 thuần túy, n={os_sum.get('num_crops', 0)}): "
        f"Acc={os_sum.get('top1_acc', 0.0)*100:.2f}% | "
        f"Miscls={os_sum.get('num_misclassifications', 0)} | "
        f"Cross-Species={os_sum.get('num_cross_species_misclassifications', 0)} "
        f"({os_sum.get('cross_species_error_rate', 0.0)*100:.1f}%) | "
        f"Intra-Species={os_sum.get('num_intra_species_misclassifications', 0)} "
        f"({os_sum.get('intra_species_error_rate', 0.0)*100:.1f}%)"
    )
    print(f"💾 Đã lưu toàn bộ báo cáo phân tích lỗi tại: {out_dir}")
    return consolidated


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run eval-only error analysis on saved checkpoints (VAL ONLY by default)."
    )
    parser.add_argument("--dataset", type=str, default="PlantDoc")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eval-test", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-grid", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_error_analysis_for_dataset(
        ds_name=args.dataset,
        eval_test=args.eval_test,
        smoke_test=args.smoke_test,
        seed=args.seed,
        top_k=args.top_k,
        save_grid=not args.no_grid,
        device=args.device,
    )
