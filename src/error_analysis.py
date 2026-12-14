"""Systematic error analysis: Top-K worst failures, confusion pairs & cross-species diagnostics."""

from collections import Counter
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
    return cleaned.split("_")[0].lower() if cleaned else ""


def collect_error_cases(
    gt_records: List[Dict[str, Any]],
    preds_top1: List[Dict[str, Any]],
    class_names: Sequence[str],
    conf_thr: float = 0.20,
    iou_thr: float = 0.50,
) -> Dict[str, Any]:
    """Collect structured error cases: misclassifications, false negatives (missed GT) & false positives."""
    misclassifications: List[Dict[str, Any]] = []
    false_negatives: List[Dict[str, Any]] = []
    false_positives: List[Dict[str, Any]] = []
    confusion_counter: Counter = Counter()

    total_gt = 0
    matched_correct = 0
    cross_species_errors = 0

    for rec, pr in zip(gt_records, preds_top1):
        gt_boxes = torch.tensor(rec["boxes"], dtype=torch.float32)
        gt_labels = rec["labels"]
        total_gt += len(gt_boxes)
        img_area = float(max(1, rec["width"] * rec["height"]))

        det_scores = pr.get("s_det", pr["scores"])
        keep = det_scores >= conf_thr
        p_boxes = torch.tensor(pr["boxes"][keep], dtype=torch.float32)
        p_labels = pr["labels"][keep]
        p_scores = pr["scores"][keep]
        p_sdet = det_scores[keep]

        used_pred = set()
        if len(gt_boxes) > 0 and len(p_boxes) > 0:
            ious = box_iou(gt_boxes, p_boxes).numpy()
            for g_i in range(len(gt_boxes)):
                best_p = int(np.argmax(ious[g_i]))
                best_iou = float(ious[g_i, best_p])
                g_lbl = int(gt_labels[g_i])
                gx1, gy1, gx2, gy2 = map(float, rec["boxes"][g_i])
                gt_area_ratio = ((gx2 - gx1) * (gy2 - gy1)) / img_area

                if best_iou >= iou_thr and best_p not in used_pred:
                    used_pred.add(best_p)
                    p_lbl = int(p_labels[best_p])
                    if p_lbl == g_lbl:
                        matched_correct += 1
                    else:
                        t_name = class_names[g_lbl] if 0 <= g_lbl < len(class_names) else str(g_lbl)
                        p_name = class_names[p_lbl] if 0 <= p_lbl < len(class_names) else str(p_lbl)
                        is_cross = _extract_species_prefix(t_name) != _extract_species_prefix(p_name)
                        if is_cross:
                            cross_species_errors += 1
                        confusion_counter[(t_name, p_name)] += 1
                        misclassifications.append(
                            {
                                "error_type": "misclassification",
                                "severity": float(p_scores[best_p]),
                                "image_id": rec["image_id"],
                                "img_path": rec["img_path"],
                                "gt_class": t_name,
                                "pred_class": p_name,
                                "cross_species": bool(is_cross),
                                "iou": round(best_iou, 4),
                                "score": round(float(p_scores[best_p]), 4),
                                "s_det": round(float(p_sdet[best_p]), 4),
                                "gt_area_ratio": round(gt_area_ratio, 5),
                                "gt_box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                                "pred_box": [round(float(v), 1) for v in p_boxes[best_p].tolist()],
                            }
                        )
                else:
                    t_name = class_names[g_lbl] if 0 <= g_lbl < len(class_names) else str(g_lbl)
                    false_negatives.append(
                        {
                            "error_type": "false_negative_loc",
                            "severity": round(gt_area_ratio, 5),
                            "image_id": rec["image_id"],
                            "img_path": rec["img_path"],
                            "gt_class": t_name,
                            "pred_class": "MISSED",
                            "cross_species": False,
                            "iou": round(best_iou, 4),
                            "score": 0.0,
                            "s_det": 0.0,
                            "gt_area_ratio": round(gt_area_ratio, 5),
                            "gt_box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                            "pred_box": [],
                        }
                    )
        else:
            for g_i in range(len(gt_boxes)):
                g_lbl = int(gt_labels[g_i])
                gx1, gy1, gx2, gy2 = map(float, rec["boxes"][g_i])
                gt_area_ratio = ((gx2 - gx1) * (gy2 - gy1)) / img_area
                t_name = class_names[g_lbl] if 0 <= g_lbl < len(class_names) else str(g_lbl)
                false_negatives.append(
                    {
                        "error_type": "false_negative_loc",
                        "severity": round(gt_area_ratio, 5),
                        "image_id": rec["image_id"],
                        "img_path": rec["img_path"],
                        "gt_class": t_name,
                        "pred_class": "MISSED",
                        "cross_species": False,
                        "iou": 0.0,
                        "score": 0.0,
                        "s_det": 0.0,
                        "gt_area_ratio": round(gt_area_ratio, 5),
                        "gt_box": [round(gx1, 1), round(gy1, 1), round(gx2, 1), round(gy2, 1)],
                        "pred_box": [],
                    }
                )

        # Unmatched high-confidence predictions -> False Positives
        for p_i in range(len(p_boxes)):
            if p_i in used_pred:
                continue
            p_lbl = int(p_labels[p_i])
            p_name = class_names[p_lbl] if 0 <= p_lbl < len(class_names) else str(p_lbl)
            px1, py1, px2, py2 = map(float, p_boxes[p_i].tolist())
            false_positives.append(
                {
                    "error_type": "false_positive",
                    "severity": float(p_scores[p_i]),
                    "image_id": rec["image_id"],
                    "img_path": rec["img_path"],
                    "gt_class": "BACKGROUND",
                    "pred_class": p_name,
                    "cross_species": False,
                    "iou": 0.0,
                    "score": round(float(p_scores[p_i]), 4),
                    "s_det": round(float(p_sdet[p_i]), 4),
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
        "total_gt_boxes": int(total_gt),
        "matched_correct": int(matched_correct),
        "num_misclassifications": int(n_mis),
        "num_cross_species_misclassifications": int(cross_species_errors),
        "cross_species_error_rate": round(cross_species_errors / max(1, n_mis), 4),
        "num_false_negatives": int(len(false_negatives)),
        "num_false_positives": int(len(false_positives)),
    }
    confusion_pairs = [
        {"true_class": t, "pred_class": p, "count": int(cnt)}
        for (t, p), cnt in confusion_counter.most_common()
    ]
    return {
        "summary": summary,
        "misclassifications": misclassifications,
        "false_negatives": false_negatives,
        "false_positives": false_positives,
        "confusion_pairs": confusion_pairs,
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
    save_grid: bool = True,
) -> Dict[str, Any]:
    """Export Top-K worst error cases, confusion pairs & optional visual contact sheet."""
    os.makedirs(out_dir, exist_ok=True)
    analysis = collect_error_cases(
        gt_records, preds_top1, class_names, conf_thr=conf_thr, iou_thr=iou_thr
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

    summary_json = os.path.join(out_dir, f"error_summary_{model_tag}.json")
    atomic_write_json(
        summary_json,
        {
            "model_tag": model_tag,
            "summary": analysis["summary"],
            "top_confusion_pairs": analysis["confusion_pairs"][:20],
            "top_errors_csv": top_csv,
            "confusion_pairs_csv": conf_csv,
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
        "summary_json": summary_json,
        "grid_png": grid_path,
    }
