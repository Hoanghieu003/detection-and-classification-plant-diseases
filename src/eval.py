"""Unified fair evaluation protocol, Paired Image Bootstrap mAP@50 & Official/Clean Test reporting.

Key scientific guarantees:
1. Fair COCO mAP parity: `topk_per_box = 1`, `conf = 0.001`, `iou = 0.60`, `max_det = 100`.
2. Fair latency timing: `cv2.imread` excluded for both 1-Stage and 2-Stage; full warmup on both stages.
3. Paired Image-Level Bootstrap on COCO mAP@50 (verified against pycocotools `COCOeval` < 1e-5).
4. Dual Test Reporting (Official Test + Clean Test): When evaluating the `test` split, automatically
   reads `duplicates_train_test.csv` and reports BOTH:
     (a) Official Test (full original test split — comparable with prior literature), and
     (b) Clean Test (excluding exact SHA-256 train-duplicate images, e.g. 10 images on PlantDoc).
"""

import contextlib
import glob
import io
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms as tv_nms

from .config import SCHEMA_VERSION, WorkspacePaths, atomic_write_json, get_device
from .dataset import (
    ManifestImageDataset,
    compute_sha256,
    get_cls_transforms,
    load_duplicate_test_exclusions,
    load_gt_records,
)
from .model import build_gflops_profile, count_parameters, measure_model_gflops
from .train import train_classifier, train_or_resume_yolo

_COCO_REC_THRS = np.linspace(0.0, 1.0, 101, endpoint=True)


def format_eval_device_label(eval_device: Optional[str], eval_gpu_name: Optional[str] = None) -> str:
    """Return canonical hardware device label (e.g. 'CUDA:Tesla T4' or 'CPU') for fair latency tables."""
    dev_str = str(eval_device or "").strip().lower()
    if dev_str.startswith("cuda"):
        gpu = str(eval_gpu_name or "").strip()
        if gpu and gpu.upper() != "CPU":
            return f"CUDA:{gpu}"
        if torch.cuda.is_available():
            return f"CUDA:{torch.cuda.get_device_name(0)}"
        return "CUDA"
    return "CPU"


def compute_macro_f1_on_gt_classes(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    gt_class_labels: Optional[Sequence[int]] = None,
) -> float:
    """Compute Macro-F1 strictly over ground-truth classes present (unified across train.py & eval.py)."""
    if len(y_true) == 0:
        return 0.0
    labels = (
        sorted(set(int(c) for c in gt_class_labels))
        if gt_class_labels is not None
        else sorted(set(int(y) for y in y_true))
    )
    if not labels:
        return 0.0
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


# ------------------------------------------------------------------------------
# 1. INFERENCE & FAIR LATENCY BENCHMARKING (1-STAGE & 2-STAGE)
# ------------------------------------------------------------------------------
def infer_one_stage(
    yolo_model,
    gt_records: List[Dict[str, Any]],
    imgsz: int = 640,
    conf_thr: float = 0.001,
    iou_thr: float = 0.60,
    max_det: int = 100,
    device: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], float]:
    """Run 1-Stage YOLO inference excluding disk I/O (`cv2.imread`) from timing."""
    dev = device or get_device()
    preds_coco: List[Dict[str, Any]] = []
    preds_top1: List[Dict[str, Any]] = []
    latencies: List[float] = []

    if len(gt_records) > 0:
        w_img = cv2.imread(gt_records[0]["img_path"])
        for _ in range(3):
            _ = yolo_model.predict(
                w_img, imgsz=imgsz, conf=conf_thr, iou=iou_thr, max_det=max_det, verbose=False
            )

    for rec in gt_records:
        img_bgr = cv2.imread(rec["img_path"])

        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        res = yolo_model.predict(
            img_bgr, imgsz=imgsz, conf=conf_thr, iou=iou_thr, max_det=max_det, verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            labels = res.boxes.cls.cpu().numpy().astype(np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
            labels = np.zeros((0,), dtype=np.int64)

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        entry = {"image_id": rec["image_id"], "boxes": boxes, "scores": scores, "labels": labels}
        preds_coco.append(entry)
        preds_top1.append(entry)

    return preds_coco, preds_top1, float(np.mean(latencies)) if latencies else 0.0


def _classify_crops_batched(
    stage2_cls: torch.nn.Module,
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    eval_tf,
    pad_ratio: float = 0.08,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> np.ndarray:
    """Crop predicted boxes, convert BGR->RGB, and batch-classify with Stage 2."""
    dev = device or get_device()
    h, w = img_bgr.shape[:2]
    crop_tensors = []
    for (x1, y1, x2, y2) in boxes:
        bw, bh = x2 - x1, y2 - y1
        px, py = bw * pad_ratio, bh * pad_ratio
        cx1, cy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
        cx2, cy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
        if cx2 <= cx1 + 1 or cy2 <= cy1 + 1:
            cx1, cy1, cx2, cy2 = 0, 0, w, h
        crop_rgb = cv2.cvtColor(img_bgr[cy1:cy2, cx1:cx2], cv2.COLOR_BGR2RGB)
        crop_tensors.append(eval_tf(PILImage.fromarray(crop_rgb)))

    probs_chunks = []
    pin_mem = dev == "cuda"
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
        for start in range(0, len(crop_tensors), cls_batch):
            bt = torch.stack(crop_tensors[start : start + cls_batch], dim=0).to(
                dev, non_blocking=pin_mem
            )
            logits = stage2_cls(bt)
            probs_chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    return np.concatenate(probs_chunks, axis=0)


def infer_two_stage_raw_cache(
    stage1_yolo,
    stage2_cls: torch.nn.Module,
    gt_records: List[Dict[str, Any]],
    num_classes: int,
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.08,
    s1_conf: float = 0.001,
    s1_iou: float = 0.60,
    max_det: int = 100,
    cls_batch: int = 64,
    alpha: float = 0.5,
    include_decode_in_timing: bool = True,
    device: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Run Stage 1 (same `conf=0.001` as 1-Stage) -> crop -> Stage 2 (+ fusion/NMS), excluding disk I/O."""
    dev = device or get_device()
    _, eval_tf = get_cls_transforms(cls_imgsz)
    cache: List[Dict[str, Any]] = []
    latencies: List[float] = []

    stage2_cls.eval()
    if len(gt_records) > 0:
        w_img = cv2.imread(gt_records[0]["img_path"])
        dummy_s2 = torch.zeros((4, 3, cls_imgsz, cls_imgsz), device=dev)
        for _ in range(3):
            _ = stage1_yolo.predict(
                w_img, imgsz=det_imgsz, conf=s1_conf, iou=s1_iou, max_det=max_det, verbose=False
            )
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                _ = stage2_cls(dummy_s2)

    for rec in gt_records:
        img_bgr = cv2.imread(rec["img_path"])

        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        res = stage1_yolo.predict(
            img_bgr, imgsz=det_imgsz, conf=s1_conf, iou=s1_iou, max_det=max_det, verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            s_det = res.boxes.conf.cpu().numpy()
            probs = _classify_crops_batched(
                stage2_cls,
                img_bgr,
                boxes,
                eval_tf,
                pad_ratio=pad_ratio,
                cls_batch=cls_batch,
                device=dev,
            )
            if include_decode_in_timing:
                top1_cls = probs.argmax(axis=1)
                top1_p = probs[np.arange(len(boxes)), top1_cls]
                fused = (np.clip(s_det, 1e-6, 1.0) ** alpha) * (
                    np.clip(top1_p, 1e-6, 1.0) ** (1.0 - alpha)
                )
                keep_thr = fused >= s1_conf
                if np.any(keep_thr):
                    cb = torch.from_numpy(boxes[keep_thr].astype(np.float32))
                    cs = torch.from_numpy(fused[keep_thr].astype(np.float32))
                    cl = torch.from_numpy(top1_cls[keep_thr].astype(np.int64))
                    max_coord = cb.max() + 1.0
                    _ = tv_nms(cb + cl.float()[:, None] * max_coord, cs, s1_iou)[:max_det]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            s_det = np.zeros((0,), dtype=np.float32)
            probs = np.zeros((0, num_classes), dtype=np.float32)

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        cache.append({"image_id": rec["image_id"], "boxes": boxes, "s_det": s_det, "probs": probs})

    return cache, float(np.mean(latencies)) if latencies else 0.0


def benchmark_operating_latency_1stage(
    yolo_model,
    gt_records: List[Dict[str, Any]],
    imgsz: int = 640,
    op_conf: float = 0.20,
    iou_thr: float = 0.60,
    max_det: int = 100,
    device: Optional[str] = None,
) -> float:
    """Measure operating latency (conf=0.20) for 1-Stage excluding disk I/O."""
    _, _, lat_ms = infer_one_stage(
        yolo_model,
        gt_records,
        imgsz=imgsz,
        conf_thr=op_conf,
        iou_thr=iou_thr,
        max_det=max_det,
        device=device,
    )
    return lat_ms


def benchmark_operating_latency_2stage(
    stage1_yolo,
    stage2_cls: torch.nn.Module,
    gt_records: List[Dict[str, Any]],
    num_classes: int,
    alpha: float = 0.5,
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.08,
    op_conf: float = 0.20,
    iou_thr: float = 0.60,
    max_det: int = 100,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> float:
    """Measure operating latency (conf=0.20) for 2-Stage End-to-End excluding disk I/O."""
    dev = device or get_device()
    _, eval_tf = get_cls_transforms(cls_imgsz)
    stage2_cls.eval()
    latencies: List[float] = []

    if len(gt_records) > 0:
        w_img = cv2.imread(gt_records[0]["img_path"])
        dummy_s2 = torch.zeros((4, 3, cls_imgsz, cls_imgsz), device=dev)
        for _ in range(3):
            _ = stage1_yolo.predict(
                w_img, imgsz=det_imgsz, conf=op_conf, iou=iou_thr, max_det=max_det, verbose=False
            )
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                _ = stage2_cls(dummy_s2)

    for rec in gt_records:
        img_bgr = cv2.imread(rec["img_path"])

        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        res = stage1_yolo.predict(
            img_bgr, imgsz=det_imgsz, conf=op_conf, iou=iou_thr, max_det=max_det, verbose=False
        )[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            s_det = res.boxes.conf.cpu().numpy()
            probs = _classify_crops_batched(
                stage2_cls,
                img_bgr,
                boxes,
                eval_tf,
                pad_ratio=pad_ratio,
                cls_batch=cls_batch,
                device=dev,
            )
            top1_cls = probs.argmax(axis=1)
            top1_p = probs[np.arange(len(boxes)), top1_cls]
            fused = (np.clip(s_det, 1e-6, 1.0) ** alpha) * (
                np.clip(top1_p, 1e-6, 1.0) ** (1.0 - alpha)
            )
            cb = torch.from_numpy(boxes.astype(np.float32))
            cs = torch.from_numpy(fused.astype(np.float32))
            cl = torch.from_numpy(top1_cls.astype(np.int64))
            max_coord = cb.max() + 1.0
            _ = tv_nms(cb + cl.float()[:, None] * max_coord, cs, iou_thr)[:max_det]

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    return float(np.mean(latencies)) if latencies else 0.0


def decode_two_stage_predictions(
    cache: List[Dict[str, Any]],
    alpha: float = 0.5,
    topk_per_box: int = 1,
    score_thr: float = 0.001,
    iou_thr: float = 0.60,
    max_det: int = 100,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fuse Stage 1 detection confidence & Stage 2 class probabilities via geometric mean + NMS."""
    preds_coco: List[Dict[str, Any]] = []
    preds_top1: List[Dict[str, Any]] = []

    for item in cache:
        boxes = item["boxes"]
        s_det = item["s_det"]
        probs = item["probs"]
        img_id = item["image_id"]

        if len(boxes) == 0:
            empty = {
                "image_id": img_id,
                "boxes": np.zeros((0, 4), dtype=np.float32),
                "scores": np.zeros((0,), dtype=np.float32),
                "joint_scores": np.zeros((0,), dtype=np.float32),
                "p_cls": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
                "s_det": np.zeros((0,), dtype=np.float32),
            }
            preds_coco.append(empty)
            preds_top1.append(empty)
            continue

        top1_cls = probs.argmax(axis=1)
        top1_p = probs[np.arange(len(boxes)), top1_cls]
        top1_score = (np.clip(s_det, 1e-6, 1.0) ** alpha) * (
            np.clip(top1_p, 1e-6, 1.0) ** (1.0 - alpha)
        )
        joint_score = np.clip(s_det, 1e-6, 1.0) * np.clip(top1_p, 1e-6, 1.0)
        order1 = np.argsort(-top1_score)
        preds_top1.append(
            {
                "image_id": img_id,
                "boxes": boxes[order1],
                "scores": top1_score[order1].astype(np.float32),
                "joint_scores": joint_score[order1].astype(np.float32),
                "p_cls": top1_p[order1].astype(np.float32),
                "labels": top1_cls[order1].astype(np.int64),
                "s_det": s_det[order1].astype(np.float32),
                "probs": probs[order1].astype(np.float32),
            }
        )

        k = min(topk_per_box, probs.shape[1])
        cand_boxes, cand_scores, cand_labels = [], [], []
        topk_idx = np.argsort(-probs, axis=1)[:, :k]
        for i in range(len(boxes)):
            for c in topk_idx[i]:
                sc = float(
                    (max(s_det[i], 1e-6) ** alpha) * (max(probs[i, c], 1e-6) ** (1.0 - alpha))
                )
                if sc >= score_thr:
                    cand_boxes.append(boxes[i])
                    cand_scores.append(sc)
                    cand_labels.append(int(c))

        if len(cand_boxes) == 0:
            preds_coco.append(
                {
                    "image_id": img_id,
                    "boxes": np.zeros((0, 4), dtype=np.float32),
                    "scores": np.zeros((0,), dtype=np.float32),
                    "labels": np.zeros((0,), dtype=np.int64),
                }
            )
            continue

        cb = torch.tensor(np.array(cand_boxes), dtype=torch.float32)
        cs = torch.tensor(np.array(cand_scores), dtype=torch.float32)
        cl = torch.tensor(np.array(cand_labels), dtype=torch.int64)

        max_coord = cb.max() + 1.0
        offsets = cl.float() * max_coord
        keep = tv_nms(cb + offsets[:, None], cs, iou_thr)[:max_det]
        preds_coco.append(
            {
                "image_id": img_id,
                "boxes": cb[keep].numpy(),
                "scores": cs[keep].numpy(),
                "labels": cl[keep].numpy(),
            }
        )
    return preds_coco, preds_top1


# ------------------------------------------------------------------------------
# 2. COCO mAP EVALUATION & PAIRED IMAGE-LEVEL BOOTSTRAP ON mAP@50
# ------------------------------------------------------------------------------
def _run_coco_eval(
    gt_records: List[Dict[str, Any]],
    preds_coco: List[Dict[str, Any]],
    num_classes: int,
    class_agnostic: bool = False,
):
    images, annotations = [], []
    ann_id = 1
    for rec in gt_records:
        images.append({"id": rec["image_id"], "width": rec["width"], "height": rec["height"]})
        for box, lbl in zip(rec["boxes"], rec["labels"]):
            x1, y1, x2, y2 = map(float, box)
            bw, bh = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": rec["image_id"],
                    "category_id": 0 if class_agnostic else int(lbl),
                    "bbox": [x1, y1, bw, bh],
                    "area": bw * bh,
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    cat_ids = [0] if class_agnostic else list(range(num_classes))
    gt_dict = {
        "info": {},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [{"id": c, "name": str(c)} for c in cat_ids],
    }

    dets = []
    for pr in preds_coco:
        for box, sc, lbl in zip(pr["boxes"], pr["scores"], pr["labels"]):
            x1, y1, x2, y2 = map(float, box)
            dets.append(
                {
                    "image_id": pr["image_id"],
                    "category_id": 0 if class_agnostic else int(lbl),
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": float(sc),
                }
            )

    if len(annotations) == 0 or len(dets) == 0:
        return None, cat_ids

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt_dict
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    return ev, cat_ids


def compute_coco_map(
    gt_records: List[Dict[str, Any]],
    preds_coco: List[Dict[str, Any]],
    num_classes: int,
    class_agnostic: bool = False,
) -> Dict[str, Any]:
    """Compute COCO mAP@50, mAP@50:95, Box-Weighted mAP@50 & per-class AP@50 using pycocotools."""
    ev, cat_ids = _run_coco_eval(
        gt_records, preds_coco, num_classes, class_agnostic=class_agnostic
    )
    if ev is None:
        return {
            "mAP50": 0.0,
            "mAP50_95": 0.0,
            "box_weighted_mAP50": 0.0,
            "per_class_AP50": {},
            "per_class_gt_boxes": {},
        }

    map50_95 = float(ev.stats[0])
    map50 = float(ev.stats[1])

    per_class: Dict[int, float] = {}
    per_class_gt_boxes: Dict[int, int] = {}
    box_weighted_map50 = map50
    if not class_agnostic:
        prec = ev.eval["precision"][0, :, :, 0, 2]
        for k_idx, cid in enumerate(cat_ids):
            vals = prec[:, k_idx]
            valid = vals[vals > -1]
            if len(valid) > 0:
                per_class[cid] = float(np.mean(valid))
        for cid in cat_ids:
            per_class_gt_boxes[cid] = 0
        for rec in gt_records:
            for lbl in rec["labels"]:
                c_int = int(lbl)
                if c_int in per_class_gt_boxes:
                    per_class_gt_boxes[c_int] += 1
        tot_gt = sum(cnt for cid, cnt in per_class_gt_boxes.items() if cid in per_class and cnt > 0)
        if tot_gt > 0:
            box_weighted_map50 = float(
                sum(
                    per_class_gt_boxes[cid] * per_class[cid]
                    for cid in per_class
                    if per_class_gt_boxes.get(cid, 0) > 0
                )
                / tot_gt
            )

    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        "box_weighted_mAP50": box_weighted_map50,
        "per_class_AP50": per_class,
        "per_class_gt_boxes": per_class_gt_boxes,
    }


def _build_per_image_coco_cache(
    gt_records: List[Dict[str, Any]],
    preds_coco: List[Dict[str, Any]],
    num_classes: int,
):
    n_imgs = len(gt_records)
    img_id_to_pos = {r["image_id"]: i for i, r in enumerate(gt_records)}

    n_gt_per_img = np.zeros((num_classes, n_imgs), dtype=np.int64)
    for pos, rec in enumerate(gt_records):
        for lbl in rec["labels"]:
            if 0 <= int(lbl) < num_classes:
                n_gt_per_img[int(lbl), pos] += 1

    ev, cat_ids = _run_coco_eval(gt_records, preds_coco, num_classes, class_agnostic=False)
    per_cls_dets = []
    if ev is None:
        for _ in range(num_classes):
            per_cls_dets.append(
                (
                    np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                )
            )
        return n_gt_per_img, per_cls_dets, 0.0

    n_areas = len(ev.params.areaRng)
    n_ev_imgs = len(ev.params.imgIds)
    max_det = ev.params.maxDets[2]

    for k_idx in range(len(cat_ids)):
        scores_l, imgpos_l, tp_l, fp_l = [], [], [], []
        base_offset = k_idx * n_areas * n_ev_imgs
        for i_idx, img_id in enumerate(ev.params.imgIds):
            e = ev.evalImgs[base_offset + i_idx]
            if e is None:
                continue
            dt_scores = np.asarray(e["dtScores"][:max_det], dtype=np.float64)
            if len(dt_scores) == 0:
                continue
            dt_m = np.asarray(e["dtMatches"][0, :max_det], dtype=np.int64)
            dt_ign = np.asarray(e["dtIgnore"][0, :max_det], dtype=bool)
            valid = ~dt_ign
            if not np.any(valid):
                continue
            dt_scores = dt_scores[valid]
            tp = (dt_m[valid] > 0).astype(np.float64)
            fp = (dt_m[valid] == 0).astype(np.float64)
            pos = img_id_to_pos[img_id]
            scores_l.append(dt_scores)
            imgpos_l.append(np.full(len(dt_scores), pos, dtype=np.int64))
            tp_l.append(tp)
            fp_l.append(fp)

        if scores_l:
            all_scores = np.concatenate(scores_l)
            all_imgpos = np.concatenate(imgpos_l)
            all_tp = np.concatenate(tp_l)
            all_fp = np.concatenate(fp_l)
            order = np.argsort(-all_scores, kind="mergesort")
            per_cls_dets.append((all_imgpos[order], all_tp[order], all_fp[order]))
        else:
            per_cls_dets.append(
                (
                    np.zeros(0, dtype=np.int64),
                    np.zeros(0, dtype=np.float64),
                    np.zeros(0, dtype=np.float64),
                )
            )

    return n_gt_per_img, per_cls_dets, float(ev.stats[1])


def _fast_map50_from_image_weights(n_gt_per_img, per_cls_dets, img_weights) -> float:
    aps = []
    gt_totals = n_gt_per_img @ img_weights
    for c, npig in enumerate(gt_totals):
        if npig <= 0:
            continue
        det_imgpos, det_tp, det_fp = per_cls_dets[c]
        if len(det_imgpos) == 0:
            aps.append(0.0)
            continue
        w = img_weights[det_imgpos]
        mask = w > 0
        if not np.any(mask):
            aps.append(0.0)
            continue
        wm = w[mask]
        tp_sum = np.cumsum(wm * det_tp[mask])
        fp_sum = np.cumsum(wm * det_fp[mask])
        rc = tp_sum / float(npig)
        pr = tp_sum / (tp_sum + fp_sum + np.spacing(1))
        pr_env = np.maximum.accumulate(pr[::-1])[::-1]
        inds = np.searchsorted(rc, _COCO_REC_THRS, side="left")
        q = np.zeros(101, dtype=np.float64)
        valid = inds < len(pr_env)
        q[valid] = pr_env[inds[valid]]
        aps.append(float(np.mean(q)))
    return float(np.mean(aps)) if aps else 0.0


def paired_image_bootstrap_map50(
    gt_records: List[Dict[str, Any]],
    model_preds_dict: Dict[str, List[Dict[str, Any]]],
    num_classes: int,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], Callable[[str, str], Dict[str, Any]]]:
    """Paired image-level bootstrap on COCO mAP@50 respecting within-image correlation & FPs."""
    n_imgs = len(gt_records)
    caches = {}
    for name, preds_coco in model_preds_dict.items():
        n_gt_mat, dets_c, ref_map50 = _build_per_image_coco_cache(
            gt_records, preds_coco, num_classes
        )
        check_map50 = _fast_map50_from_image_weights(
            n_gt_mat, dets_c, np.ones(n_imgs, dtype=np.int64)
        )
        assert abs(check_map50 - ref_map50) < 1e-5, (
            f"Sai lệch bootstrap mAP@50 ({name}): fast={check_map50:.6f} vs COCOeval={ref_map50:.6f}"
        )
        caches[name] = (n_gt_mat, dets_c, ref_map50)

    rng = np.random.default_rng(seed)
    boot_scores = {name: np.empty(n_boot, dtype=np.float64) for name in model_preds_dict}

    for b in range(n_boot):
        sampled_idx = rng.integers(0, n_imgs, size=n_imgs)
        img_weights = np.bincount(sampled_idx, minlength=n_imgs)
        for name, (n_gt_mat, dets_c, _) in caches.items():
            boot_scores[name][b] = _fast_map50_from_image_weights(
                n_gt_mat, dets_c, img_weights
            )

    per_model_ci = {}
    for name, arr in boot_scores.items():
        per_model_ci[name] = {
            "obs_map50": float(caches[name][2]),
            "boot_mean": float(np.mean(arr)),
            "boot_std": float(np.std(arr, ddof=1)),
            "ci95_low": float(np.percentile(arr, 2.5)),
            "ci95_high": float(np.percentile(arr, 97.5)),
        }

    def compare_pair(name_b: str, name_a: str) -> Dict[str, Any]:
        deltas = boot_scores[name_b] - boot_scores[name_a]
        obs_delta = float(caches[name_b][2] - caches[name_a][2])
        p_le0 = (1.0 + float(np.sum(deltas <= 0.0))) / (n_boot + 1.0)
        p_ge0 = (1.0 + float(np.sum(deltas >= 0.0))) / (n_boot + 1.0)
        p_two_sided = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
        return {
            "model_b": name_b,
            "model_a": name_a,
            "n_images": int(n_imgs),
            "n_boot": int(n_boot),
            "delta_obs": obs_delta,
            "boot_mean": float(np.mean(deltas)),
            "boot_std": float(np.std(deltas, ddof=1)),
            "ci95_low": float(np.percentile(deltas, 2.5)),
            "ci95_high": float(np.percentile(deltas, 97.5)),
            "p_value": p_two_sided,
            "prob_b_better": float(np.mean(deltas > 0.0)),
        }

    return per_model_ci, compare_pair


# ------------------------------------------------------------------------------
# 3. ERROR DECOMPOSITION, ORACLE GT & IMAGE-LEVEL ABLATION
# ------------------------------------------------------------------------------
def _greedy_match_by_iou(
    gt_boxes: torch.Tensor,
    pred_boxes: torch.Tensor,
    iou_thr: float = 0.50,
    gt_labels: Optional[np.ndarray] = None,
    pred_labels: Optional[np.ndarray] = None,
    require_same_class: bool = False,
) -> List[Tuple[int, int, float]]:
    """Deterministic one-to-one greedy matching sorted by descending IoU."""
    if len(gt_boxes) == 0 or len(pred_boxes) == 0:
        return []
    ious = box_iou(gt_boxes, pred_boxes).numpy()
    g_idxs, p_idxs = np.where(ious >= iou_thr)
    pairs: List[Tuple[float, int, int]] = []
    for g_i, p_i in zip(g_idxs.tolist(), p_idxs.tolist()):
        if require_same_class and gt_labels is not None and pred_labels is not None:
            if int(gt_labels[g_i]) != int(pred_labels[p_i]):
                continue
        pairs.append((float(ious[g_i, p_i]), g_i, p_i))
    pairs.sort(key=lambda x: (-x[0], x[1], x[2]))

    used_g: Set[int] = set()
    used_p: Set[int] = set()
    matches: List[Tuple[int, int, float]] = []
    for iou_val, g_i, p_i in pairs:
        if g_i in used_g or p_i in used_p:
            continue
        used_g.add(g_i)
        used_p.add(p_i)
        matches.append((g_i, p_i, iou_val))
    return matches


def evaluate_error_decomposition(
    gt_records: List[Dict[str, Any]],
    preds_top1: List[Dict[str, Any]],
    num_classes: int,
    conf_thr: float = 0.20,
    iou_thr: float = 0.50,
) -> Dict[str, Any]:
    """Decompose localization recall vs matched-box classification & fair joint-prob E2E F1.

    Uses `joint_scores = s_det * p_cls` (for 2-Stage) and `scores` (for 1-Stage) at `conf_thr`
    as the unified operating set (`keep_op`) for BOTH localization/classification matching AND
    E2E Precision/Recall/F1, matched 1-to-1 by descending IoU. Also tracks raw Stage 1 box counts
    (`s_det >= conf_thr`) for K-dependent GFLOPs and raw Stage 1 localization recall.
    """
    total_gt = 0
    localized_gt = 0
    matched_gt_labels: List[int] = []
    matched_pred_labels: List[int] = []
    e2e_gt_correct_cnt = 0
    e2e_tp, e2e_fp, e2e_fn = 0, 0, 0

    s1_localized_gt = 0
    s1_matched_gt_labels: List[int] = []
    s1_matched_pred_labels: List[int] = []
    boxes_per_img_op: List[int] = []
    boxes_per_img_e2e: List[int] = []
    neg_fp_counts_op: List[int] = []
    s1_neg_fp_counts_op: List[int] = []
    present_split_gt_classes = sorted(
        {int(c) for rec in gt_records for c in rec["labels"] if 0 <= int(c) < num_classes}
    )

    for rec, pr in zip(gt_records, preds_top1):
        gt_boxes = torch.tensor(rec["boxes"], dtype=torch.float32)
        gt_labels = rec["labels"]
        total_gt += len(gt_boxes)

        # Raw Stage 1 operating count (for GFLOPs vs K) and raw Stage 1 localization recall
        det_scores = pr.get("s_det", pr["scores"])
        keep_s1 = det_scores >= conf_thr
        boxes_per_img_op.append(int(np.sum(keep_s1)))
        if len(gt_boxes) == 0:
            s1_neg_fp_counts_op.append(int(np.sum(keep_s1)))
        s1_boxes = torch.tensor(pr["boxes"][keep_s1], dtype=torch.float32)
        s1_labels = pr["labels"][keep_s1]
        for g_i, p_i, _ in _greedy_match_by_iou(gt_boxes, s1_boxes, iou_thr=iou_thr):
            s1_localized_gt += 1
            s1_matched_gt_labels.append(int(gt_labels[g_i]))
            s1_matched_pred_labels.append(int(s1_labels[p_i]))

        # Unified fair operating set: joint probability P(obj, c) >= conf_thr
        op_scores = pr.get("joint_scores", pr["scores"])
        keep_op = op_scores >= conf_thr
        boxes_per_img_e2e.append(int(np.sum(keep_op)))
        p_boxes = torch.tensor(pr["boxes"][keep_op], dtype=torch.float32)
        p_labels = pr["labels"][keep_op]

        # Class-agnostic 1-to-1 matching (descending IoU) on unified `keep_op`
        for g_i, p_i, _ in _greedy_match_by_iou(gt_boxes, p_boxes, iou_thr=iou_thr):
            localized_gt += 1
            matched_gt_labels.append(int(gt_labels[g_i]))
            matched_pred_labels.append(int(p_labels[p_i]))
            if int(p_labels[p_i]) == int(gt_labels[g_i]):
                e2e_gt_correct_cnt += 1

        # Class-aware 1-to-1 matching (descending IoU) on the SAME unified `keep_op`
        if len(gt_boxes) == 0:
            e2e_fp += len(p_boxes)
            neg_fp_counts_op.append(int(len(p_boxes)))
        elif len(p_boxes) == 0:
            e2e_fn += len(gt_boxes)
        else:
            cls_matches = _greedy_match_by_iou(
                gt_boxes,
                p_boxes,
                iou_thr=iou_thr,
                gt_labels=gt_labels,
                pred_labels=p_labels,
                require_same_class=True,
            )
            tp_img = len(cls_matches)
            e2e_tp += tp_img
            e2e_fp += len(p_boxes) - tp_img
            e2e_fn += len(gt_boxes) - tp_img

    loc_recall = localized_gt / max(1, total_gt)
    matched_acc = (
        accuracy_score(matched_gt_labels, matched_pred_labels) if matched_gt_labels else 0.0
    )
    matched_f1 = (
        compute_macro_f1_on_gt_classes(
            matched_gt_labels,
            matched_pred_labels,
            gt_class_labels=present_split_gt_classes or None,
        )
        if matched_gt_labels
        else 0.0
    )
    s1_loc_recall = s1_localized_gt / max(1, total_gt)
    s1_matched_acc = (
        accuracy_score(s1_matched_gt_labels, s1_matched_pred_labels)
        if s1_matched_gt_labels
        else 0.0
    )
    s1_matched_f1 = (
        compute_macro_f1_on_gt_classes(
            s1_matched_gt_labels,
            s1_matched_pred_labels,
            gt_class_labels=present_split_gt_classes or None,
        )
        if s1_matched_gt_labels
        else 0.0
    )
    e2e_prec = e2e_tp / max(1, e2e_tp + e2e_fp)
    e2e_rec = e2e_tp / max(1, e2e_tp + e2e_fn)
    e2e_f1 = 2 * e2e_prec * e2e_rec / max(1e-9, e2e_prec + e2e_rec)
    e2e_gt_correct = e2e_gt_correct_cnt / max(1, total_gt)

    n_neg_imgs = len(neg_fp_counts_op)
    if n_neg_imgs > 0:
        neg_fp_arr = np.asarray(neg_fp_counts_op, dtype=np.float64)
        s1_neg_fp_arr = np.asarray(s1_neg_fp_counts_op, dtype=np.float64)
        neg_fp_per_img: Optional[float] = float(np.mean(neg_fp_arr))
        neg_false_alarm_rate: Optional[float] = float(np.mean(neg_fp_arr > 0))
        neg_total_fp: Optional[int] = int(np.sum(neg_fp_arr))
        neg_imgs_with_fp: Optional[int] = int(np.sum(neg_fp_arr > 0))
        s1_neg_fp_per_img: Optional[float] = float(np.mean(s1_neg_fp_arr))
    else:
        neg_fp_per_img = None
        neg_false_alarm_rate = None
        neg_total_fp = None
        neg_imgs_with_fp = None
        s1_neg_fp_per_img = None

    b_arr = np.asarray(boxes_per_img_op, dtype=np.float64) if boxes_per_img_op else np.zeros(1)
    b_e2e_arr = (
        np.asarray(boxes_per_img_e2e, dtype=np.float64) if boxes_per_img_e2e else np.zeros(1)
    )
    return {
        "total_gt": int(total_gt),
        "loc_recall@50": float(loc_recall),
        "matched_top1_acc": float(matched_acc),
        "matched_macro_f1": float(matched_f1),
        "s1_loc_recall@50": float(s1_loc_recall),
        "s1_matched_top1_acc": float(s1_matched_acc),
        "s1_matched_macro_f1": float(s1_matched_f1),
        "e2e_gt_correct_rate": float(e2e_gt_correct),
        "e2e_precision": float(e2e_prec),
        "e2e_recall": float(e2e_rec),
        "e2e_f1": float(e2e_f1),
        "num_neg_images": int(n_neg_imgs),
        "neg_total_fp": neg_total_fp,
        "neg_imgs_with_fp": neg_imgs_with_fp,
        "neg_fp_per_img": neg_fp_per_img,
        "neg_false_alarm_rate": neg_false_alarm_rate,
        "s1_neg_fp_per_img": s1_neg_fp_per_img,
        "avg_boxes_op": float(np.mean(b_arr)),
        "median_boxes_op": float(np.median(b_arr)),
        "p95_boxes_op": float(np.percentile(b_arr, 95)),
        "avg_boxes_e2e_op": float(np.mean(b_e2e_arr)),
    }


def find_best_operating_threshold(
    gt_records: List[Dict[str, Any]],
    preds_top1: List[Dict[str, Any]],
    num_classes: int,
    iou_thr: float = 0.50,
    thr_grid: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Sweep operating joint-score threshold strictly on VAL to maximize E2E F1."""
    grid = (
        [float(t) for t in thr_grid]
        if thr_grid is not None
        else [round(float(t), 4) for t in np.linspace(0.05, 0.70, 27)]
    )
    best = {"best_thr": 0.20, "e2e_f1": -1.0, "e2e_precision": 0.0, "e2e_recall": 0.0}
    for thr in grid:
        res = evaluate_error_decomposition(
            gt_records, preds_top1, num_classes, conf_thr=thr, iou_thr=iou_thr
        )
        if res["e2e_f1"] > best["e2e_f1"]:
            best = {
                "best_thr": float(thr),
                "e2e_f1": float(res["e2e_f1"]),
                "e2e_precision": float(res["e2e_precision"]),
                "e2e_recall": float(res["e2e_recall"]),
            }
    return best


def mcnemar_image_level(correct_a, correct_b) -> Tuple[float, int, int]:
    """Exact two-sided image-level McNemar test for single-disease image classification."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    if n01 + n10 == 0:
        return 1.0, n01, n10
    p = float(binomtest(min(n01, n10), n01 + n10, 0.5, alternative="two-sided").pvalue)
    return p, n01, n10


def evaluate_oracle_gt_crops(
    s2_root: str,
    eval_split: str,
    stage2_cls: torch.nn.Module,
    eval_gt: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    device: Optional[str] = None,
    restrict_to_eval_gt: bool = True,
) -> Dict[str, Any]:
    """Evaluate Oracle Upper Bound (GT crops -> Stage 2 classifier) on the given eval_gt subset."""
    dev = device or get_device()
    _, eval_tf = get_cls_transforms(cfg["cls_imgsz"])
    allowed_sources = {r["img_path"] for r in eval_gt} if restrict_to_eval_gt else None
    crop_ds = ManifestImageDataset(
        os.path.join(s2_root, f"{eval_split}_manifest.json"),
        transform=eval_tf,
        allowed_sources=allowed_sources,
    )
    if len(crop_ds) == 0:
        return {"top1_acc": 0.0, "macro_f1": 0.0, "num_crops": 0}

    crop_loader = DataLoader(
        crop_ds, batch_size=cfg["cls_batch"], shuffle=False, num_workers=cfg["workers"]
    )
    stage2_cls.eval()
    oracle_preds, oracle_tgts = [], []
    with torch.no_grad():
        for xb, yb in crop_loader:
            xb = xb.to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                logits = stage2_cls(xb)
            oracle_preds.extend(logits.argmax(dim=1).cpu().tolist())
            oracle_tgts.extend(yb.tolist())
    return {
        "top1_acc": float(accuracy_score(oracle_tgts, oracle_preds)),
        "macro_f1": compute_macro_f1_on_gt_classes(oracle_tgts, oracle_preds),
        "num_crops": int(len(oracle_tgts)),
    }


def _aggregate_one_stage_image_pred(
    pred_item: Optional[Dict[str, Any]],
    num_classes: int,
    op_conf_thr: float = 0.20,
) -> int:
    """Aggregate 1-Stage YOLO box detections into a single image-level class prediction."""
    if pred_item is None or len(pred_item["boxes"]) == 0:
        return -1
    scores = pred_item["scores"]
    labels = pred_item["labels"]
    keep = scores >= op_conf_thr
    if not np.any(keep):
        keep = np.zeros(len(scores), dtype=bool)
        keep[int(np.argmax(scores))] = True
    votes = np.zeros(num_classes, dtype=np.float64)
    for sc, lbl in zip(scores[keep], labels[keep]):
        c = int(lbl)
        if 0 <= c < num_classes:
            votes[c] += float(sc)
    return int(np.argmax(votes))


def evaluate_image_level_classification_ablation(
    ds_root: str,
    whole_cls: torch.nn.Module,
    stage2_cls: torch.nn.Module,
    eval_gt_records: List[Dict[str, Any]],
    s2_eval_cache: List[Dict[str, Any]],
    num_classes: int,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.08,
    eval_split: str = "val",
    device: Optional[str] = None,
    p1n_top1: Optional[List[Dict[str, Any]]] = None,
    p1s_top1: Optional[List[Dict[str, Any]]] = None,
    op_conf_thr: float = 0.20,
) -> Optional[Dict[str, Any]]:
    """Quantify Stage 1 cropping contribution vs Whole-Image and 1-Stage A/B on single-disease images."""
    dev = device or get_device()
    wi_manifest_path = os.path.join(ds_root, "whole_image_cls", f"{eval_split}_manifest.json")
    with open(wi_manifest_path, "r", encoding="utf-8") as f:
        wi_items = json.load(f)

    gt_by_path = {r["img_path"]: r for r in eval_gt_records}
    wi_items = [it for it in wi_items if it["path"] in gt_by_path]
    if len(wi_items) == 0:
        return None

    _, eval_tf = get_cls_transforms(cls_imgsz)
    cache_by_id = {c["image_id"]: c for c in s2_eval_cache}
    p1n_by_id = {p["image_id"]: p for p in p1n_top1} if p1n_top1 is not None else {}
    p1s_by_id = {p["image_id"]: p for p in p1s_top1} if p1s_top1 is not None else {}

    y_true, pred_whole, pred_2stage, pred_oracle = [], [], [], []
    pred_1n, pred_1s = [], []
    whole_cls.eval()
    stage2_cls.eval()

    for it in wi_items:
        path = it["path"]
        lbl = int(it["label"])
        rec = gt_by_path[path]
        y_true.append(lbl)

        img_bgr = cv2.imread(path)
        h, w = img_bgr.shape[:2]
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        inp_whole = eval_tf(PILImage.fromarray(img_rgb)).unsqueeze(0).to(dev)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
            p_whole = torch.softmax(whole_cls(inp_whole).float(), dim=1)[0].cpu().numpy()
        pred_whole.append(int(np.argmax(p_whole)))

        if p1n_top1 is not None:
            pred_1n.append(
                _aggregate_one_stage_image_pred(
                    p1n_by_id.get(rec["image_id"]), num_classes, op_conf_thr=op_conf_thr
                )
            )
        if p1s_top1 is not None:
            pred_1s.append(
                _aggregate_one_stage_image_pred(
                    p1s_by_id.get(rec["image_id"]), num_classes, op_conf_thr=op_conf_thr
                )
            )

        c_item = cache_by_id[rec["image_id"]]
        if len(c_item["boxes"]) > 0:
            s_det = c_item["s_det"]
            probs = c_item["probs"]
            keep = s_det >= op_conf_thr
            if not np.any(keep):
                keep = np.zeros(len(s_det), dtype=bool)
                keep[int(np.argmax(s_det))] = True
            w_votes = s_det[keep][:, None]
            agg_prob = np.sum(probs[keep] * w_votes, axis=0) / np.sum(w_votes)
            pred_2stage.append(int(np.argmax(agg_prob)))
        else:
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                p_fb = torch.softmax(stage2_cls(inp_whole).float(), dim=1)[0].cpu().numpy()
            pred_2stage.append(int(np.argmax(p_fb)))

        gt_crops = []
        for (x1, y1, x2, y2) in rec["boxes"]:
            bw, bh = x2 - x1, y2 - y1
            px, py = bw * pad_ratio, bh * pad_ratio
            cx1, cy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
            cx2, cy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
            if cx2 > cx1 + 1 and cy2 > cy1 + 1:
                gt_crops.append(eval_tf(PILImage.fromarray(img_rgb[cy1:cy2, cx1:cx2])))
        if gt_crops:
            bt = torch.stack(gt_crops, dim=0).to(dev)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                p_gt = torch.softmax(stage2_cls(bt).float(), dim=1).cpu().numpy()
            pred_oracle.append(int(np.argmax(p_gt.mean(axis=0))))
        else:
            pred_oracle.append(pred_2stage[-1])

    y_true_arr = np.array(y_true)
    pred_whole_arr = np.array(pred_whole)
    pred_2stage_arr = np.array(pred_2stage)
    pred_oracle_arr = np.array(pred_oracle)

    labels_eval = sorted(set(y_true_arr.tolist()))
    p_val, n01, n10 = mcnemar_image_level(pred_whole_arr == y_true_arr, pred_2stage_arr == y_true_arr)
    out: Dict[str, Any] = {
        "num_images": int(len(y_true_arr)),
        "op_conf_thr": float(op_conf_thr),
        "whole_image_acc": float(accuracy_score(y_true_arr, pred_whole_arr)),
        "whole_image_macro_f1": float(
            f1_score(y_true_arr, pred_whole_arr, labels=labels_eval, average="macro", zero_division=0)
        ),
        "two_stage_acc": float(accuracy_score(y_true_arr, pred_2stage_arr)),
        "two_stage_macro_f1": float(
            f1_score(y_true_arr, pred_2stage_arr, labels=labels_eval, average="macro", zero_division=0)
        ),
        "oracle_gt_acc": float(accuracy_score(y_true_arr, pred_oracle_arr)),
        "oracle_gt_macro_f1": float(
            f1_score(y_true_arr, pred_oracle_arr, labels=labels_eval, average="macro", zero_division=0)
        ),
        "mcnemar_p_whole_vs_2stage": p_val,
        "two_stage_wins": n01,
        "whole_wins": n10,
    }
    if pred_1n:
        pred_1n_arr = np.array(pred_1n)
        p_1n, w_2s_1n, w_1n = mcnemar_image_level(
            pred_1n_arr == y_true_arr, pred_2stage_arr == y_true_arr
        )
        out.update(
            {
                "one_stage_n_acc": float(accuracy_score(y_true_arr, pred_1n_arr)),
                "one_stage_n_macro_f1": float(
                    f1_score(
                        y_true_arr, pred_1n_arr, labels=labels_eval, average="macro", zero_division=0
                    )
                ),
                "mcnemar_p_1stage_n_vs_2stage": p_1n,
                "two_stage_wins_vs_1n": w_2s_1n,
                "one_stage_n_wins": w_1n,
            }
        )
    if pred_1s:
        pred_1s_arr = np.array(pred_1s)
        p_1s, w_2s_1s, w_1s = mcnemar_image_level(
            pred_1s_arr == y_true_arr, pred_2stage_arr == y_true_arr
        )
        out.update(
            {
                "one_stage_s_acc": float(accuracy_score(y_true_arr, pred_1s_arr)),
                "one_stage_s_macro_f1": float(
                    f1_score(
                        y_true_arr, pred_1s_arr, labels=labels_eval, average="macro", zero_division=0
                    )
                ),
                "mcnemar_p_1stage_s_vs_2stage": p_1s,
                "two_stage_wins_vs_1s": w_2s_1s,
                "one_stage_s_wins": w_1s,
            }
        )
    return out


# ------------------------------------------------------------------------------
# 4. OFFICIAL TEST VS CLEAN TEST (AUTOMATIC PARALLEL REPORTING FOR DUPLICATES)
# ------------------------------------------------------------------------------
def filter_clean_test_records(
    gt_records: List[Dict[str, Any]],
    duplicates_csv: Optional[str],
    dataset_name: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    """Split test `gt_records` into Clean Test (excluding SHA-256 train duplicates) & excluded list.

    Matches duplicates robustly by relative path (`images/test/...`), filename basename, OR
    exact SHA-256 content hash from `duplicates_train_test.csv`.
    """
    excl = load_duplicate_test_exclusions(duplicates_csv, dataset_name)
    if not excl["rows"]:
        return list(gt_records), [], {
            "duplicates_csv": duplicates_csv,
            "excluded_count": 0,
            "excluded_test_paths": [],
            "excluded_sha256": [],
            "num_official_images": len(gt_records),
            "num_clean_images": len(gt_records),
        }

    clean_gt: List[Dict[str, Any]] = []
    excluded_gt: List[Dict[str, Any]] = []
    excluded_paths: List[str] = []
    excluded_shas: List[str] = []

    for rec in gt_records:
        rel_path = (rec.get("rel_path") or "").replace("\\", "/")
        img_path = rec.get("img_path", "")
        basename = os.path.basename(img_path)
        sha_val = None

        is_dup = (rel_path in excl["test_paths"]) or (basename in excl["test_basenames"])
        if not is_dup and excl["sha256s"] and img_path and os.path.exists(img_path):
            sha_val = compute_sha256(img_path).lower()
            is_dup = sha_val in excl["sha256s"]

        if is_dup:
            excluded_gt.append(rec)
            excluded_paths.append(rel_path or basename)
            if sha_val is None and img_path and os.path.exists(img_path):
                sha_val = compute_sha256(img_path).lower()
            if sha_val:
                excluded_shas.append(sha_val)
        else:
            clean_gt.append(rec)

    meta = {
        "duplicates_csv": duplicates_csv,
        "excluded_count": len(excluded_gt),
        "excluded_test_paths": excluded_paths,
        "excluded_sha256": excluded_shas,
        "num_official_images": len(gt_records),
        "num_clean_images": len(clean_gt),
    }
    return clean_gt, excluded_gt, meta


def _filter_by_image_ids(items: List[Dict[str, Any]], keep_ids: Set[int]) -> List[Dict[str, Any]]:
    return [it for it in items if it["image_id"] in keep_ids]


def evaluate_detection_bundle(
    gt_records: List[Dict[str, Any]],
    p1n_coco: List[Dict[str, Any]],
    p1n_top1: List[Dict[str, Any]],
    p1s_coco: List[Dict[str, Any]],
    p1s_top1: List[Dict[str, Any]],
    s2_cache: List[Dict[str, Any]],
    p2s_coco: List[Dict[str, Any]],
    p2s_top1: List[Dict[str, Any]],
    num_classes: int,
    cfg: Dict[str, Any],
    model_specs: Dict[str, Dict[str, float]],
    seed: int = 42,
    best_op_thrs: Optional[Dict[str, float]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Compute COCO mAP, error decomposition & paired image bootstrap on a given GT subset."""
    model_preds_map = {
        "1stage_n": p1n_coco,
        "1stage_s": p1s_coco,
        "2stage": p2s_coco,
    }
    boot_ci, compare_pair = paired_image_bootstrap_map50(
        gt_records, model_preds_map, num_classes, n_boot=cfg["bootstrap_n"], seed=seed
    )
    boot_vs_1n = compare_pair("2stage", "1stage_n")
    boot_vs_1s = compare_pair("2stage", "1stage_s")
    boot_1n_vs_1s = compare_pair("1stage_n", "1stage_s")

    def _pack(name, key, p_coco, p_top1, eval_box_counts):
        spec = model_specs[key]
        coco_m = compute_coco_map(gt_records, p_coco, num_classes, class_agnostic=False)
        # Pure localization Agnostic AP@50: use Stage 1 `s_det` for 2-Stage (uncontaminated by Stage 2)
        p_agn = [
            {
                "image_id": p["image_id"],
                "boxes": p["boxes"],
                "scores": p.get("s_det", p["scores"]),
                "labels": p["labels"],
            }
            for p in p_top1
        ]
        agn_m = compute_coco_map(gt_records, p_agn, num_classes, class_agnostic=True)
        err_m = evaluate_error_decomposition(
            gt_records, p_top1, num_classes, conf_thr=cfg["op_conf_thr"], iou_thr=0.50
        )
        if best_op_thrs is not None and key in best_op_thrs:
            b_thr = float(best_op_thrs[key])
            err_best = evaluate_error_decomposition(
                gt_records, p_top1, num_classes, conf_thr=b_thr, iou_thr=0.50
            )
        else:
            b_info = find_best_operating_threshold(
                gt_records, p_top1, num_classes, iou_thr=0.50
            )
            b_thr = b_info["best_thr"]
            err_best = evaluate_error_decomposition(
                gt_records, p_top1, num_classes, conf_thr=b_thr, iou_thr=0.50
            )

        avg_b_eval = float(np.mean(eval_box_counts)) if len(eval_box_counts) > 0 else 0.0
        avg_b_op = err_m["avg_boxes_op"]
        p95_b_op = err_m["p95_boxes_op"]
        base_gf = spec["base_gflops"]
        pb_gf = spec["per_box_gflops"]
        dev_lbl = spec.get("eval_device_label")
        return {
            "model": name,
            "eval_device": dev_lbl,
            "params_M": round(spec["params"] / 1e6, 2),
            "base_gflops": round(base_gf, 2),
            "per_box_gflops": round(pb_gf, 3),
            "avg_boxes_op": round(avg_b_op, 2),
            "median_boxes_op": round(err_m["median_boxes_op"], 2),
            "p95_boxes_op": round(p95_b_op, 2),
            "avg_boxes_e2e_op": round(err_m["avg_boxes_e2e_op"], 2),
            "avg_boxes_eval": round(avg_b_eval, 2),
            "gflops_op_mean": round(base_gf + avg_b_op * pb_gf, 2),
            "gflops_op_p95": round(base_gf + p95_b_op * pb_gf, 2),
            "gflops_eval_mean": round(base_gf + avg_b_eval * pb_gf, 2),
            "latency_op_ms": round(spec["lat_op"], 1),
            "latency_eval_ms": round(spec["lat_eval"], 1),
            "latency_ms": round(spec["lat_op"], 1),
            "mAP50": coco_m["mAP50"],
            "box_weighted_mAP50": coco_m["box_weighted_mAP50"],
            "map50_ci95_low": boot_ci[key]["ci95_low"],
            "map50_ci95_high": boot_ci[key]["ci95_high"],
            "mAP50_95": coco_m["mAP50_95"],
            "agnostic_AP50": agn_m["mAP50"],
            "loc_recall@50": err_m["loc_recall@50"],
            "s1_loc_recall@50": err_m["s1_loc_recall@50"],
            "matched_top1_acc": err_m["matched_top1_acc"],
            "matched_macro_f1": err_m["matched_macro_f1"],
            "s1_matched_top1_acc": err_m["s1_matched_top1_acc"],
            "s1_matched_macro_f1": err_m["s1_matched_macro_f1"],
            "e2e_gt_correct_rate": err_m["e2e_gt_correct_rate"],
            "e2e_precision": err_m["e2e_precision"],
            "e2e_recall": err_m["e2e_recall"],
            "e2e_f1": err_m["e2e_f1"],
            "num_neg_images": err_m["num_neg_images"],
            "neg_total_fp": err_m["neg_total_fp"],
            "neg_imgs_with_fp": err_m["neg_imgs_with_fp"],
            "neg_fp_per_img": err_m["neg_fp_per_img"],
            "neg_false_alarm_rate": err_m["neg_false_alarm_rate"],
            "s1_neg_fp_per_img": err_m["s1_neg_fp_per_img"],
            "best_op_thr_val": round(b_thr, 4),
            "e2e_precision_best_thr": float(err_best["e2e_precision"]),
            "e2e_recall_best_thr": float(err_best["e2e_recall"]),
            "e2e_f1_best_thr": float(err_best["e2e_f1"]),
            "neg_fp_per_img_best_thr": err_best["neg_fp_per_img"],
            "neg_false_alarm_rate_best_thr": err_best["neg_false_alarm_rate"],
            "per_class_AP50": coco_m["per_class_AP50"],
            "per_class_gt_boxes": coco_m["per_class_gt_boxes"],
        }

    eval_boxes_1n = [len(p["boxes"]) for p in p1n_coco]
    eval_boxes_1s = [len(p["boxes"]) for p in p1s_coco]
    eval_boxes_2s = [len(c["boxes"]) for c in s2_cache]

    det_results = [
        _pack("1-Stage YOLO12n", "1stage_n", p1n_coco, p1n_top1, eval_boxes_1n),
        _pack("1-Stage YOLO12s", "1stage_s", p1s_coco, p1s_top1, eval_boxes_1s),
        _pack("2-Stage (YOLO12n + EffNet-B0)", "2stage", p2s_coco, p2s_top1, eval_boxes_2s),
    ]
    paired_boot = {
        "per_model_ci": boot_ci,
        "2stage_vs_1stage_n": boot_vs_1n,
        "2stage_vs_1stage_s": boot_vs_1s,
        "1stage_n_vs_1stage_s": boot_1n_vs_1s,
    }
    return det_results, paired_boot


def evaluate_official_and_clean_test(
    dataset_name: str,
    eval_gt: List[Dict[str, Any]],
    p1n_coco: List[Dict[str, Any]],
    p1n_top1: List[Dict[str, Any]],
    p1s_coco: List[Dict[str, Any]],
    p1s_top1: List[Dict[str, Any]],
    s2_eval_cache: List[Dict[str, Any]],
    p2s_coco: List[Dict[str, Any]],
    p2s_top1: List[Dict[str, Any]],
    num_classes: int,
    cfg: Dict[str, Any],
    model_specs: Dict[str, Dict[str, float]],
    duplicates_csv: Optional[str],
    seed: int = 42,
    best_op_thrs: Optional[Dict[str, float]] = None,
    oracle_clean_fn: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None,
    ablation_clean_fn: Optional[
        Callable[
            [
                List[Dict[str, Any]],
                List[Dict[str, Any]],
                List[Dict[str, Any]],
                List[Dict[str, Any]],
            ],
            Optional[Dict[str, Any]],
        ]
    ] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Evaluate BOTH Official Test and Clean Test (excluding SHA-256 duplicates) in parallel.

    Returns `(official_det, official_boot, clean_test_evaluation)`.
    """
    official_det, official_boot = evaluate_detection_bundle(
        eval_gt,
        p1n_coco,
        p1n_top1,
        p1s_coco,
        p1s_top1,
        s2_eval_cache,
        p2s_coco,
        p2s_top1,
        num_classes,
        cfg,
        model_specs,
        seed=seed,
        best_op_thrs=best_op_thrs,
    )

    clean_gt, excluded_gt, clean_meta = filter_clean_test_records(
        eval_gt, duplicates_csv, dataset_name
    )
    if len(excluded_gt) == 0:
        clean_report: Dict[str, Any] = {
            **clean_meta,
            "identical_to_official": True,
        }
        return official_det, official_boot, clean_report

    keep_ids = {r["image_id"] for r in clean_gt}
    c_p1n_coco = _filter_by_image_ids(p1n_coco, keep_ids)
    c_p1n_top1 = _filter_by_image_ids(p1n_top1, keep_ids)
    c_p1s_coco = _filter_by_image_ids(p1s_coco, keep_ids)
    c_p1s_top1 = _filter_by_image_ids(p1s_top1, keep_ids)
    c_s2_cache = _filter_by_image_ids(s2_eval_cache, keep_ids)
    c_p2s_coco = _filter_by_image_ids(p2s_coco, keep_ids)
    c_p2s_top1 = _filter_by_image_ids(p2s_top1, keep_ids)

    clean_det, clean_boot = evaluate_detection_bundle(
        clean_gt,
        c_p1n_coco,
        c_p1n_top1,
        c_p1s_coco,
        c_p1s_top1,
        c_s2_cache,
        c_p2s_coco,
        c_p2s_top1,
        num_classes,
        cfg,
        model_specs,
        seed=seed,
        best_op_thrs=best_op_thrs,
    )

    clean_report = {
        **clean_meta,
        "identical_to_official": False,
        "detection_results": clean_det,
        "paired_bootstrap_map50": clean_boot,
        "oracle_gt_crop_cls": oracle_clean_fn(clean_gt) if oracle_clean_fn else None,
        "image_level_cls_ablation": (
            ablation_clean_fn(clean_gt, c_s2_cache, c_p1n_top1, c_p1s_top1)
            if ablation_clean_fn
            else None
        ),
    }
    return official_det, official_boot, clean_report


# ------------------------------------------------------------------------------
# 5. SUMMARY PRINTING & FULL BENCHMARK RUNNER
# ------------------------------------------------------------------------------
def _det_results_to_df(det_results: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in det_results:
        bw_map = r.get("box_weighted_mAP50")
        neg_fp = r.get("neg_fp_per_img")
        neg_far = r.get("neg_false_alarm_rate")
        rows.append(
            {
                "Model": r["model"],
                "Device": r.get("eval_device") or "",
                "Params(M)": r["params_M"],
                "GFLOPs(Op)": r["gflops_op_mean"],
                "Boxes/Img(Op)": r["avg_boxes_op"],
                "ms/img(Op)": r["latency_op_ms"],
                "ms/img(Eval)": r["latency_eval_ms"],
                "mAP@50": round(r["mAP50"] * 100, 2),
                "Box-W mAP@50": round(bw_map * 100, 2) if bw_map is not None else None,
                "95%CI": f"[{r['map50_ci95_low']*100:.1f},{r['map50_ci95_high']*100:.1f}]",
                "mAP@50:95": round(r["mAP50_95"] * 100, 2),
                "Agn.AP@50": round(r.get("agnostic_AP50", 0.0) * 100, 2),
                "Loc.Rec@50": round(r["loc_recall@50"] * 100, 2),
                "Matched F1": round(r["matched_macro_f1"] * 100, 2),
                "E2E F1": round(r.get("e2e_f1", 0.0) * 100, 2),
                "E2E F1@Best": round(r.get("e2e_f1_best_thr", r.get("e2e_f1", 0.0)) * 100, 2),
                "Neg FP/Img": round(neg_fp, 4) if neg_fp is not None else None,
                "Neg FAR(%)": round(neg_far * 100, 2) if neg_far is not None else None,
            }
        )
    return pd.DataFrame(rows)


def print_dataset_summary(summary: Dict[str, Any]) -> None:
    ds_name = summary["dataset"]
    sp_lbl = (
        f"OFFICIAL TEST (N={summary['num_eval_images']} imgs)"
        if summary.get("eval_split") == "test"
        else f"VAL SET — TEST LOCKED (N={summary['num_eval_images']} imgs)"
    )
    print(f"\n📈 KẾT QUẢ END-TO-END — {ds_name} ({sp_lbl} | topk=1, conf=0.001 đồng nhất):")
    print(_det_results_to_df(summary["detection_results"]).to_string(index=False))

    gp = summary["gflops_profile"]
    print(
        f"   • Chi phí GFLOPs theo số khung K: 2-Stage = {gp['gflops_stage1']:.2f} + "
        f"K × {gp['gflops_stage2_per_box']:.2f} GFLOPs | "
        f"1-Stage YOLO12n = {gp['gflops_1stage_n']:.2f} | 1-Stage YOLO12s = {gp['gflops_1stage_s']:.2f} | "
        f"Điểm hòa vốn vs YOLO12s: K* = {gp['breakeven_k_vs_1stage_s']:.1f} khung/ảnh"
    )
    oc = summary["oracle_gt_crop_cls"]
    print(
        f"   • Oracle Upper Bound (GT Crops -> Stage 2): Top-1 Acc = {oc['top1_acc']*100:.2f}% | "
        f"Macro-F1 = {oc['macro_f1']*100:.2f}% (n={oc['num_crops']} crops)"
    )

    pb = summary["paired_bootstrap_map50"]
    for key, label in [
        ("2stage_vs_1stage_n", "2-Stage vs 1-Stage YOLO12n"),
        ("2stage_vs_1stage_s", "2-Stage vs 1-Stage YOLO12s"),
        ("1stage_n_vs_1stage_s", "1-Stage YOLO12n vs 1-Stage YOLO12s (A vs B)"),
    ]:
        if key not in pb:
            continue
        b = pb[key]
        lhs_tag = "A>B" if key == "1stage_n_vs_1stage_s" else "2S>1S"
        print(
            f"   • Paired Image Bootstrap mAP@50 ({label}, B={b['n_boot']}, N={b['n_images']} imgs): "
            f"Δ={b['delta_obs']*100:+.2f} pp, 95% CI=[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp, "
            f"p={b['p_value']:.4g}, P({lhs_tag})={b['prob_b_better']*100:.1f}%"
        )

    abl = summary.get("image_level_cls_ablation")
    if abl is not None:
        print(f"\n🧪 ĐÓNG GÓP STAGE 1 CHO PHÂN LOẠI ẢNH ĐƠN BỆNH — {ds_name} (n={abl['num_images']} ảnh):")
        print(
            f"   • Whole-Image (No Stage 1): Acc={abl['whole_image_acc']*100:.2f}% | "
            f"Macro-F1={abl['whole_image_macro_f1']*100:.2f}%"
        )
        if "one_stage_n_acc" in abl:
            print(
                f"   • 1-Stage YOLO12n (Vote)  : Acc={abl['one_stage_n_acc']*100:.2f}% | "
                f"Macro-F1={abl['one_stage_n_macro_f1']*100:.2f}%"
            )
        if "one_stage_s_acc" in abl:
            print(
                f"   • 1-Stage YOLO12s (Vote)  : Acc={abl['one_stage_s_acc']*100:.2f}% | "
                f"Macro-F1={abl['one_stage_s_macro_f1']*100:.2f}%"
            )
        print(
            f"   • 2-Stage (Stage 1+2)     : Acc={abl['two_stage_acc']*100:.2f}% | "
            f"Macro-F1={abl['two_stage_macro_f1']*100:.2f}%"
        )
        print(
            f"   • Oracle Upper Bound (GT) : Acc={abl['oracle_gt_acc']*100:.2f}% | "
            f"Macro-F1={abl['oracle_gt_macro_f1']*100:.2f}%"
        )
        print(
            f"   • Image-level McNemar (W vs 2S): p={abl['mcnemar_p_whole_vs_2stage']:.4g} "
            f"(2S wins={abl['two_stage_wins']}, Whole wins={abl['whole_wins']})"
        )
        if "mcnemar_p_1stage_s_vs_2stage" in abl:
            print(
                f"   • Image-level McNemar (1S-s vs 2S): p={abl['mcnemar_p_1stage_s_vs_2stage']:.4g} "
                f"(2S wins={abl['two_stage_wins_vs_1s']}, 1S-s wins={abl['one_stage_s_wins']})"
            )

    clean = summary.get("clean_test_evaluation")
    if clean and not clean.get("identical_to_official", True) and clean.get("excluded_count", 0) > 0:
        print(
            f"\n🧼 BÁO CÁO SONG SONG — CLEAN TEST ({ds_name}: loại {clean['excluded_count']} ảnh trùng SHA-256 "
            f"từ train → N={clean['num_clean_images']}/{clean['num_official_images']} ảnh):"
        )
        print(_det_results_to_df(clean["detection_results"]).to_string(index=False))
        cpb = clean["paired_bootstrap_map50"]
        for key, label in [
            ("2stage_vs_1stage_n", "2-Stage vs 1-Stage YOLO12n"),
            ("2stage_vs_1stage_s", "2-Stage vs 1-Stage YOLO12s"),
        ]:
            b = cpb[key]
            print(
                f"   • [Clean Test] Bootstrap mAP@50 ({label}, N={b['n_images']} imgs): "
                f"Δ={b['delta_obs']*100:+.2f} pp, 95% CI=[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}] pp, "
                f"p={b['p_value']:.4g}"
            )


def run_full_benchmark_experiment(
    ds_name: str,
    cfg: Dict[str, Any],
    paths: WorkspacePaths,
    seed: int = 42,
    resume: bool = True,
    eval_test: bool = False,
    smoke_test: bool = True,
    duplicates_csv: Optional[str] = None,
    device: Optional[str] = None,
    recompute_eval: bool = False,
    forbid_training: bool = False,
) -> Dict[str, Any]:
    """Run all 5 benchmark configurations (A, B, C, W, E) on 1 dataset with full RESUME support.

    When `eval_test=True`, automatically reports BOTH Official Test and Clean Test (excluding
    SHA-256 duplicates recorded in `duplicates_train_test.csv`).
    """
    dev = device or get_device()
    eval_split = "test" if eval_test else "val"
    dup_csv = duplicates_csv or paths.duplicates_csv
    out_json = os.path.join(paths.reports_dir, f"{ds_name}_results_{eval_split}.json")

    if resume and not recompute_eval and os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                cached = json.load(f)
            has_clean_if_test = (eval_split != "test") or ("clean_test_evaluation" in cached)
            if (
                cached.get("schema_version") == SCHEMA_VERSION
                and cached.get("smoke_test") == smoke_test
                and cached.get("eval_split") == eval_split
                and cached.get("seed", seed) == seed
                and cached.get("eval_protocol", {}).get("topk_per_box") == cfg["topk_per_box"]
                and cached.get("eval_protocol", {}).get("eval_conf_thr") == cfg["eval_conf_thr"]
                and has_clean_if_test
            ):
                print("=" * 85)
                print(
                    f"⏭️ [Resume] Đã có kết quả ({eval_split.upper()}, seed={seed}) cho {ds_name} "
                    f"tại {out_json} — nạp lại trực tiếp!"
                )
                print("=" * 85)
                print_dataset_summary(cached)
                return cached
        except Exception as e:
            raise RuntimeError(
                f"Corrupt cached benchmark report JSON at {out_json} (refusing silent ignore): {e}"
            ) from e

    print("=" * 85)
    lock_msg = (
        "🔓 ĐÁNH GIÁ TRÊN TEST (OFFICIAL + CLEAN SONG SONG)"
        if eval_test
        else "🔒 CHỈ ĐÁNH GIÁ TRÊN VAL (TẬP TEST ĐANG KHÓA)"
    )
    print(
        f"🚀 BẮT ĐẦU THỰC NGHIỆM ({'SMOKE_TEST' if smoke_test else 'FULL_RUN'} | "
        f"seed={seed} | {lock_msg}) — {ds_name}"
    )
    print("=" * 85)

    ds_root = os.path.join(paths.datasets_dir, ds_name)
    mc_root = os.path.join(ds_root, "multiclass")
    s1_root = os.path.join(ds_root, "stage1_1class")
    s2_root = os.path.join(ds_root, "stage2_crops")
    wi_root = os.path.join(ds_root, "whole_image_cls")
    exp_dir = os.path.join(paths.runs_dir, ds_name)
    os.makedirs(exp_dir, exist_ok=True)

    with open(os.path.join(ds_root, "dataset_summary.json"), "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    class_names = ds_summary["class_names"]
    num_classes = len(class_names)

    val_gt = load_gt_records(mc_root, "val", max_imgs=cfg["smoke_max_eval_imgs"], seed=seed)
    if eval_test:
        eval_gt = load_gt_records(
            mc_root, "test", max_imgs=cfg["smoke_max_eval_imgs"], seed=seed + 1
        )
        print(
            f"📋 {ds_name}: {num_classes} classes | Val={len(val_gt)} imgs | "
            f"Eval=TEST ({len(eval_gt)} imgs, {sum(len(r['boxes']) for r in eval_gt)} GT boxes)"
        )
    else:
        eval_gt = val_gt
        print(
            f"📋 {ds_name}: {num_classes} classes | Eval=VAL ONLY ({len(eval_gt)} imgs, "
            f"{sum(len(r['boxes']) for r in eval_gt)} GT boxes) — KHÔNG đọc tập TEST!"
        )

    # (1) 1-Stage Baseline: YOLO12n
    print(f"\n[1/5] Huấn luyện / Nạp 1-Stage Baseline (YOLO12n) trên {ds_name}...")
    best_1s_n = train_or_resume_yolo(
        "yolo12n.pt",
        os.path.join(mc_root, "data.yaml"),
        exp_dir,
        "1stage_yolo12n",
        cfg,
        resume=resume,
        seed=seed,
        forbid_training=forbid_training,
    )
    params_1s_n = count_parameters(best_1s_n.model)
    gflops_1s_n = measure_model_gflops(best_1s_n.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))

    # (2) 1-Stage Capacity Control: YOLO12s
    print(f"\n[2/5] Huấn luyện / Nạp 1-Stage Capacity Control (YOLO12s) trên {ds_name}...")
    best_1s_s = train_or_resume_yolo(
        "yolo12s.pt",
        os.path.join(mc_root, "data.yaml"),
        exp_dir,
        "1stage_yolo12s",
        cfg,
        resume=resume,
        seed=seed,
        forbid_training=forbid_training,
    )
    params_1s_s = count_parameters(best_1s_s.model)
    gflops_1s_s = measure_model_gflops(best_1s_s.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))

    # (3) Proposed Stage 1: YOLO12n 1-Class
    print(f"\n[3/5] Huấn luyện / Nạp Proposed Stage 1 (YOLO12n 1-Class) trên {ds_name}...")
    best_s1 = train_or_resume_yolo(
        "yolo12n.pt",
        os.path.join(s1_root, "data.yaml"),
        exp_dir,
        "stage1_1class_yolo12n",
        cfg,
        resume=resume,
        seed=seed,
        forbid_training=forbid_training,
    )
    params_s1 = count_parameters(best_s1.model)
    gflops_s1 = measure_model_gflops(best_s1.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))

    # (4) Proposed Stage 2: Dedicated Classifier (EfficientNet-B0)
    print(f"\n[4/5] Huấn luyện / Nạp Proposed Stage 2 ({cfg['cls_backbone']}) trên {ds_name}...")
    s2_ckpt_path = os.path.join(exp_dir, "stage2_cls_best.pt")
    stage2_cls, s2_ckpt, _ = train_classifier(
        os.path.join(s2_root, "train_manifest.json"),
        os.path.join(s2_root, "val_manifest.json"),
        num_classes=num_classes,
        save_path=s2_ckpt_path,
        epochs=cfg["cls_epochs"],
        batch_size=cfg["cls_batch"],
        lr=cfg["cls_lr"],
        backbone=cfg["cls_backbone"],
        imgsz=cfg["cls_imgsz"],
        resume=resume,
        max_train_items=cfg["smoke_max_cls_train"],
        max_val_items=cfg["smoke_max_cls_val"],
        seed=seed,
        workers=cfg["workers"],
        device=dev,
        forbid_training=forbid_training,
    )
    params_s2 = s2_ckpt["n_params"]
    gflops_s2_per_box = measure_model_gflops(
        stage2_cls, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"])
    )

    # (5) Whole-Image Classifier (No Stage 1 — Ablation)
    print(f"\n[5/5] Huấn luyện / Nạp Whole-Image Baseline ({cfg['cls_backbone']}) trên {ds_name}...")
    wi_ckpt_path = os.path.join(exp_dir, "whole_image_cls_best.pt")
    whole_cls, _, _ = train_classifier(
        os.path.join(wi_root, "train_manifest.json"),
        os.path.join(wi_root, "val_manifest.json"),
        num_classes=num_classes,
        save_path=wi_ckpt_path,
        epochs=cfg["cls_epochs"],
        batch_size=min(32, cfg["cls_batch"]),
        lr=cfg["cls_lr"],
        backbone=cfg["cls_backbone"],
        imgsz=cfg["cls_imgsz"],
        resume=resume,
        max_train_items=cfg["smoke_max_cls_train"],
        max_val_items=cfg["smoke_max_cls_val"],
        seed=seed,
        workers=cfg["workers"],
        device=dev,
        forbid_training=forbid_training,
    )

    # Tune alpha strictly on VAL
    print(
        f"\n🔧 Tinh chỉnh alpha (s_det^alpha * p_cls^(1-alpha)) trên VAL "
        f"(topk={cfg['topk_per_box']}, conf={cfg['eval_conf_thr']})..."
    )
    s2_val_cache, lat_eval_2s_val = infer_two_stage_raw_cache(
        best_s1,
        stage2_cls,
        val_gt,
        num_classes,
        det_imgsz=cfg["det_imgsz"],
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=cfg["pad_ratio"],
        s1_conf=cfg["eval_conf_thr"],
        s1_iou=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"],
        alpha=0.5,
        include_decode_in_timing=True,
        device=dev,
    )
    best_alpha, best_val_map = 0.5, -1.0
    for alpha_cand in cfg["alpha_grid"]:
        pc_val, _ = decode_two_stage_predictions(
            s2_val_cache,
            alpha=alpha_cand,
            topk_per_box=cfg["topk_per_box"],
            score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"],
            max_det=cfg["eval_max_det"],
        )
        m_val = compute_coco_map(val_gt, pc_val, num_classes)["mAP50"]
        print(f"   • alpha={alpha_cand:.1f} -> Val mAP@50 = {m_val:.4f}")
        if m_val > best_val_map:
            best_val_map = m_val
            best_alpha = alpha_cand
    print(f"   ✅ Chọn alpha={best_alpha:.1f} (Val mAP@50={best_val_map:.4f}) — không chạm tập TEST!")

    # End-to-End Inference on eval_split
    print(f"\n📊 Đánh giá End-to-End trên tập {eval_split.upper()} ({len(eval_gt)} ảnh)...")
    p1n_coco, p1n_top1, lat_eval_1n = infer_one_stage(
        best_1s_n,
        eval_gt,
        imgsz=cfg["det_imgsz"],
        conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    p1s_coco, p1s_top1, lat_eval_1s = infer_one_stage(
        best_1s_s,
        eval_gt,
        imgsz=cfg["det_imgsz"],
        conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    if eval_test:
        s2_eval_cache, lat_eval_2s = infer_two_stage_raw_cache(
            best_s1,
            stage2_cls,
            eval_gt,
            num_classes,
            det_imgsz=cfg["det_imgsz"],
            cls_imgsz=cfg["cls_imgsz"],
            pad_ratio=cfg["pad_ratio"],
            s1_conf=cfg["eval_conf_thr"],
            s1_iou=cfg["eval_iou_thr"],
            max_det=cfg["eval_max_det"],
            cls_batch=cfg["cls_batch"],
            alpha=best_alpha,
            include_decode_in_timing=True,
            device=dev,
        )
    else:
        s2_eval_cache, lat_eval_2s = s2_val_cache, lat_eval_2s_val
    p2s_coco, p2s_top1 = decode_two_stage_predictions(
        s2_eval_cache,
        alpha=best_alpha,
        topk_per_box=cfg["topk_per_box"],
        score_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
    )

    # Tune per-model optimal E2E operating threshold strictly on VAL (never on TEST)
    if eval_test:
        _, p1n_val_top1, _ = infer_one_stage(
            best_1s_n,
            val_gt,
            imgsz=cfg["det_imgsz"],
            conf_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"],
            max_det=cfg["eval_max_det"],
            device=dev,
        )
        _, p1s_val_top1, _ = infer_one_stage(
            best_1s_s,
            val_gt,
            imgsz=cfg["det_imgsz"],
            conf_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"],
            max_det=cfg["eval_max_det"],
            device=dev,
        )
        _, p2s_val_top1 = decode_two_stage_predictions(
            s2_val_cache,
            alpha=best_alpha,
            topk_per_box=cfg["topk_per_box"],
            score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"],
            max_det=cfg["eval_max_det"],
        )
        best_op_thrs = {
            "1stage_n": find_best_operating_threshold(val_gt, p1n_val_top1, num_classes)["best_thr"],
            "1stage_s": find_best_operating_threshold(val_gt, p1s_val_top1, num_classes)["best_thr"],
            "2stage": find_best_operating_threshold(val_gt, p2s_val_top1, num_classes)["best_thr"],
        }
    else:
        best_op_thrs = {
            "1stage_n": find_best_operating_threshold(val_gt, p1n_top1, num_classes)["best_thr"],
            "1stage_s": find_best_operating_threshold(val_gt, p1s_top1, num_classes)["best_thr"],
            "2stage": find_best_operating_threshold(val_gt, p2s_top1, num_classes)["best_thr"],
        }

    lat_op_1n = benchmark_operating_latency_1stage(
        best_1s_n,
        eval_gt,
        imgsz=cfg["det_imgsz"],
        op_conf=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    lat_op_1s = benchmark_operating_latency_1stage(
        best_1s_s,
        eval_gt,
        imgsz=cfg["det_imgsz"],
        op_conf=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    lat_op_2s = benchmark_operating_latency_2stage(
        best_s1,
        stage2_cls,
        eval_gt,
        num_classes,
        alpha=best_alpha,
        det_imgsz=cfg["det_imgsz"],
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=cfg["pad_ratio"],
        op_conf=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"],
        device=dev,
    )

    gpu_name_cur = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    eval_dev_label = format_eval_device_label(dev, gpu_name_cur)
    model_specs = {
        "1stage_n": {
            "params": params_1s_n,
            "base_gflops": gflops_1s_n,
            "per_box_gflops": 0.0,
            "lat_op": lat_op_1n,
            "lat_eval": lat_eval_1n,
            "eval_device_label": eval_dev_label,
        },
        "1stage_s": {
            "params": params_1s_s,
            "base_gflops": gflops_1s_s,
            "per_box_gflops": 0.0,
            "lat_op": lat_op_1s,
            "lat_eval": lat_eval_1s,
            "eval_device_label": eval_dev_label,
        },
        "2stage": {
            "params": params_s1 + params_s2,
            "base_gflops": gflops_s1,
            "per_box_gflops": gflops_s2_per_box,
            "lat_op": lat_op_2s,
            "lat_eval": lat_eval_2s,
            "eval_device_label": eval_dev_label,
        },
    }

    print(
        f"🔬 Chạy Paired Image-Level Bootstrap trên mAP@50 "
        f"({eval_split.upper()}, B={cfg['bootstrap_n']}, N={len(eval_gt)} ảnh)..."
    )
    oracle_fn = lambda subset_gt: evaluate_oracle_gt_crops(
        s2_root, eval_split, stage2_cls, subset_gt, cfg, device=dev, restrict_to_eval_gt=True
    )
    ablation_fn = lambda subset_gt, subset_s2, subset_1n, subset_1s: evaluate_image_level_classification_ablation(
        ds_root,
        whole_cls,
        stage2_cls,
        subset_gt,
        subset_s2,
        num_classes,
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=cfg["pad_ratio"],
        eval_split=eval_split,
        device=dev,
        p1n_top1=subset_1n,
        p1s_top1=subset_1s,
        op_conf_thr=cfg["op_conf_thr"],
    )

    if eval_test:
        det_results, paired_boot, clean_test_eval = evaluate_official_and_clean_test(
            ds_name,
            eval_gt,
            p1n_coco,
            p1n_top1,
            p1s_coco,
            p1s_top1,
            s2_eval_cache,
            p2s_coco,
            p2s_top1,
            num_classes,
            cfg,
            model_specs,
            duplicates_csv=dup_csv,
            seed=seed,
            best_op_thrs=best_op_thrs,
            oracle_clean_fn=oracle_fn,
            ablation_clean_fn=ablation_fn,
        )
    else:
        det_results, paired_boot = evaluate_detection_bundle(
            eval_gt,
            p1n_coco,
            p1n_top1,
            p1s_coco,
            p1s_top1,
            s2_eval_cache,
            p2s_coco,
            p2s_top1,
            num_classes,
            cfg,
            model_specs,
            seed=seed,
            best_op_thrs=best_op_thrs,
        )
        clean_test_eval = None

    gflops_profile = build_gflops_profile(gflops_1s_n, gflops_1s_s, gflops_s1, gflops_s2_per_box)
    oracle_gt_crop_cls = evaluate_oracle_gt_crops(
        s2_root, eval_split, stage2_cls, eval_gt, cfg, device=dev, restrict_to_eval_gt=smoke_test
    )
    img_cls_ablation = ablation_fn(eval_gt, s2_eval_cache, p1n_top1, p1s_top1)

    summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "eval_split": eval_split,
        "eval_test": bool(eval_test),
        "eval_device": dev,
        "eval_gpu_name": gpu_name_cur,
        "eval_device_label": eval_dev_label,
        "dataset": ds_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "num_eval_images": len(eval_gt),
        "num_test_images": len(eval_gt) if eval_test else 0,
        "best_alpha_val": best_alpha,
        "eval_protocol": {
            "topk_per_box": cfg["topk_per_box"],
            "eval_conf_thr": cfg["eval_conf_thr"],
            "eval_iou_thr": cfg["eval_iou_thr"],
            "eval_max_det": cfg["eval_max_det"],
            "op_conf_thr": cfg["op_conf_thr"],
            "e2e_score_parity": "joint_prob_s_det_x_p_cls",
            "agnostic_ap_score": "s_det_pure",
            "matching_policy": "greedy_1to1_descending_iou",
            "decode_included_in_2stage_eval_timing": True,
            "best_op_thrs_val": best_op_thrs,
            "timing_excludes_disk_io": True,
            "bootstrap_n": cfg["bootstrap_n"],
        },
        "detection_results": det_results,
        "gflops_profile": gflops_profile,
        "oracle_gt_crop_cls": oracle_gt_crop_cls,
        "paired_bootstrap_map50": paired_boot,
        "image_level_cls_ablation": img_cls_ablation,
    }
    if clean_test_eval is not None:
        summary["clean_test_evaluation"] = clean_test_eval

    atomic_write_json(out_json, summary)
    print_dataset_summary(summary)
    print(f"💾 Đã lưu kết quả bền vững tại: {out_json}")
    return summary


# ------------------------------------------------------------------------------
# 6. MULTI-BENCHMARK AGGREGATION, TABLES & 300-DPI PLOTS
# ------------------------------------------------------------------------------
def generate_multi_benchmark_reports(
    reports_dir: str,
    eval_split: str = "val",
    schema_version: str = SCHEMA_VERSION,
    show_plots: bool = True,
) -> Dict[str, Any]:
    """Aggregate all benchmark JSONs into CSV tables (including Official vs Clean Test) & 3 plots."""
    import matplotlib.pyplot as plt
    import seaborn as sns

    sns.set_theme(style="whitegrid", font_scale=1.05)

    result_files = sorted(glob.glob(os.path.join(reports_dir, f"*_results_{eval_split}.json")))
    all_results = []
    for fp in result_files:
        with open(fp, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if obj.get("schema_version") == schema_version and obj.get("eval_split") == eval_split:
            all_results.append(obj)

    assert len(all_results) > 0, (
        f"Chưa có file kết quả hợp lệ ({schema_version}, split={eval_split}) trong {reports_dir}!"
    )
    split_banner = "FINAL TEST" if eval_split == "test" else "VAL ONLY — TEST LOCKED"
    mode_label = (
        ("SMOKE_TEST" if all_results[0].get("smoke_test", False) else "FULL_RUN")
        + f" | {split_banner}"
    )
    print(f"📂 Đã nạp {len(all_results)} bộ dữ liệu từ {reports_dir} ({mode_label})")

    def _rows_from_det(res, det_list, subset_label="Official"):
        rows = []
        res_dev_lbl = res.get("eval_device_label") or format_eval_device_label(
            res.get("eval_device"), res.get("eval_gpu_name")
        )
        for r in det_list:
            row_dev = r.get("eval_device") or res_dev_lbl
            bw_map = r.get("box_weighted_mAP50")
            neg_fp = r.get("neg_fp_per_img")
            neg_far = r.get("neg_false_alarm_rate")
            rows.append(
                {
                    "Dataset": res["dataset"],
                    "Test_Subset": subset_label,
                    "eval_device": row_dev,
                    "Model": r["model"],
                    "Params (M)": r["params_M"],
                    "Base GFLOPs": r["base_gflops"],
                    "GFLOPs/Box": r["per_box_gflops"],
                    "Boxes/Img (Op)": r["avg_boxes_op"],
                    "GFLOPs (Op)": r["gflops_op_mean"],
                    "GFLOPs (Eval)": r["gflops_eval_mean"],
                    "Lat Op (ms)": r["latency_op_ms"],
                    "Lat Eval (ms)": r["latency_eval_ms"],
                    "mAP@50 (%)": round(r["mAP50"] * 100, 2),
                    "Box_Weighted_mAP@50 (%)": (
                        round(bw_map * 100, 2) if bw_map is not None else None
                    ),
                    "mAP@50 95%CI": f"[{r['map50_ci95_low']*100:.1f}, {r['map50_ci95_high']*100:.1f}]",
                    "mAP@50:95 (%)": round(r["mAP50_95"] * 100, 2),
                    "Agn.AP@50 (%)": round(r["agnostic_AP50"] * 100, 2),
                    "Loc.Rec@50 (%)": round(r["loc_recall@50"] * 100, 2),
                    "S1 Loc.Rec@50 (%)": round(r.get("s1_loc_recall@50", r["loc_recall@50"]) * 100, 2),
                    "Matched Acc (%)": round(r["matched_top1_acc"] * 100, 2),
                    "Matched Macro-F1 (%)": round(r["matched_macro_f1"] * 100, 2),
                    "E2E GT Correct (%)": round(r["e2e_gt_correct_rate"] * 100, 2),
                    "E2E Prec (%)": round(r.get("e2e_precision", 0.0) * 100, 2),
                    "E2E Rec (%)": round(r.get("e2e_recall", 0.0) * 100, 2),
                    "E2E F1 (%)": round(r.get("e2e_f1", 0.0) * 100, 2),
                    "Best Op Thr": round(r.get("best_op_thr_val", 0.2), 4),
                    "E2E F1@BestThr (%)": round(r.get("e2e_f1_best_thr", r.get("e2e_f1", 0.0)) * 100, 2),
                    "Neg_FP_per_Img": round(neg_fp, 4) if neg_fp is not None else None,
                    "Neg_False_Alarm_Rate (%)": (
                        round(neg_far * 100, 2) if neg_far is not None else None
                    ),
                }
            )
        return rows

    det_rows = []
    dual_test_rows = []
    for res in all_results:
        det_rows.extend(_rows_from_det(res, res["detection_results"], subset_label=eval_split.upper()))
        clean = res.get("clean_test_evaluation")
        if eval_split == "test" and clean and not clean.get("identical_to_official", True):
            dual_test_rows.extend(_rows_from_det(res, res["detection_results"], subset_label="Official Test"))
            dual_test_rows.extend(
                _rows_from_det(
                    res,
                    clean["detection_results"],
                    subset_label=f"Clean Test (-{clean['excluded_count']} SHA256)",
                )
            )

    df_det_all = pd.DataFrame(det_rows)
    df_det_all.to_csv(
        os.path.join(reports_dir, f"summary_e2e_detection_{eval_split}.csv"), index=False
    )
    print("=" * 125)
    print(f"📊 BẢNG 1: SO SÁNH END-TO-END (topk_per_box=1, eval_conf=0.001) [{mode_label}]")
    print("=" * 125)
    print(df_det_all.drop(columns=["Test_Subset"]).to_string(index=False))

    df_dual_test = None
    if dual_test_rows:
        df_dual_test = pd.DataFrame(dual_test_rows)
        dual_csv = os.path.join(reports_dir, "summary_official_vs_clean_test.csv")
        df_dual_test.to_csv(dual_csv, index=False)
        print("\n" + "=" * 125)
        print("🧼 BẢNG 1B: SO SÁNH SONG SONG OFFICIAL TEST VS CLEAN TEST (LOẠI ẢNH TRÙNG SHA-256)")
        print("=" * 125)
        print(
            df_dual_test[
                [
                    "Dataset",
                    "Test_Subset",
                    "Model",
                    "mAP@50 (%)",
                    "mAP@50 95%CI",
                    "mAP@50:95 (%)",
                    "Loc.Rec@50 (%)",
                    "Matched Macro-F1 (%)",
                ]
            ].to_string(index=False)
        )

    unique_devices = sorted(
        {str(d) for d in df_det_all["eval_device"].dropna().unique().tolist() if str(d).strip()}
    )
    same_hardware = len(unique_devices) <= 1

    avg_cols = [
        "Params (M)",
        "GFLOPs (Op)",
        "GFLOPs (Eval)",
    ]
    if same_hardware:
        avg_cols.extend(["Lat Op (ms)", "Lat Eval (ms)"])
    avg_cols.extend(
        [
            "mAP@50 (%)",
            "Box_Weighted_mAP@50 (%)",
            "mAP@50:95 (%)",
            "Agn.AP@50 (%)",
            "Loc.Rec@50 (%)",
            "Matched Acc (%)",
            "Matched Macro-F1 (%)",
            "E2E F1 (%)",
            "E2E F1@BestThr (%)",
        ]
    )
    avg_cols_present = [c for c in avg_cols if c in df_det_all.columns and df_det_all[c].notna().any()]
    df_macro_avg = df_det_all.groupby("Model", sort=False)[avg_cols_present].mean().round(2)
    if same_hardware:
        df_macro_avg.insert(0, "eval_device", unique_devices[0] if unique_devices else "CPU")
    else:
        print(
            f"\n⚠️ PHÁT HIỆN TRỘN THIẾT BỊ ĐO ĐỘ TRỄ ({', '.join(unique_devices)}): "
            "Tuyệt đối KHÔNG tính trung bình cộng cột Lat Op (ms) và Lat Eval (ms) qua các phần cứng khác nhau!"
        )
    print("\n📌 TRUNG BÌNH TRÊN TOÀN BỘ BỘ DỮ LIỆU (MACRO-AVERAGE ACROSS BENCHMARKS):")
    print(df_macro_avg.to_string())

    # Table 2: GFLOPs by K
    gflops_rows = []
    for res in all_results:
        gp = res["gflops_profile"]
        r2s = res["detection_results"][2]
        gflops_rows.append(
            {
                "Dataset": res["dataset"],
                "1S-YOLO12n": gp["gflops_1stage_n"],
                "1S-YOLO12s": gp["gflops_1stage_s"],
                "2S-Base(S1)": gp["gflops_stage1"],
                "2S-PerBox(S2)": gp["gflops_stage2_per_box"],
                "Avg K (Op)": r2s["avg_boxes_op"],
                "P95 K (Op)": r2s["p95_boxes_op"],
                "2S@AvgK": r2s["gflops_op_mean"],
                "2S@P95K": r2s["gflops_op_p95"],
                "2S@K=5": gp["by_num_boxes"]["5"]["2stage"],
                "2S@K=10": gp["by_num_boxes"]["10"]["2stage"],
                "2S@K=20": gp["by_num_boxes"]["20"]["2stage"],
                "BreakEven K*(vs 12s)": gp["breakeven_k_vs_1stage_s"],
            }
        )
    df_gflops = pd.DataFrame(gflops_rows)
    df_gflops.to_csv(
        os.path.join(reports_dir, f"summary_gflops_by_boxes_{eval_split}.csv"), index=False
    )
    print("\n" + "=" * 125)
    print("⚙️ BẢNG 2: CHI PHÍ TÍNH TOÁN (GFLOPs/ẢNH) THEO SỐ KHUNG MỖI ẢNH (K)")
    print("=" * 125)
    print(df_gflops.to_string(index=False))

    # Table 3: Paired Bootstrap mAP@50 (including A vs B comparison)
    boot_rows = []
    for res in all_results:
        pb = res["paired_bootstrap_map50"]
        for key, comp_label in [
            ("2stage_vs_1stage_n", "2-Stage vs 1-Stage YOLO12n"),
            ("2stage_vs_1stage_s", "2-Stage vs 1-Stage YOLO12s"),
            ("1stage_n_vs_1stage_s", "1-Stage YOLO12n vs 1-Stage YOLO12s (A vs B)"),
        ]:
            if key not in pb:
                continue
            b = pb[key]
            boot_rows.append(
                {
                    "Dataset": res["dataset"],
                    "Comparison": comp_label,
                    "N_Imgs": b["n_images"],
                    "B_Replicates": b["n_boot"],
                    "Delta mAP@50 (pp)": round(b["delta_obs"] * 100, 2),
                    "95% CI (pp)": f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}]",
                    "Bootstrap p-val (2-sided)": f"{b['p_value']:.4g}",
                    "P(2-Stage > 1-Stage)": (
                        f"{b['prob_b_better']*100:.2f}%"
                        if key != "1stage_n_vs_1stage_s"
                        else f"P(A>B)={b['prob_b_better']*100:.2f}%"
                    ),
                }
            )
    df_boot = pd.DataFrame(boot_rows)
    df_boot.to_csv(
        os.path.join(reports_dir, f"summary_paired_bootstrap_map50_{eval_split}.csv"), index=False
    )
    print("\n" + "=" * 125)
    print("🔬 BẢNG 3: KIỂM ĐỊNH PAIRED IMAGE-LEVEL BOOTSTRAP TRÊN mAP@50")
    print("=" * 125)
    print(df_boot.to_string(index=False))

    # Table 4: Image-level Stage 1 contribution (including 1-Stage A & B controls)
    cls_rows = []
    for res in all_results:
        abl = res.get("image_level_cls_ablation")
        if abl is None:
            continue
        row_cls: Dict[str, Any] = {
            "Dataset": res["dataset"],
            "N_Imgs": abl["num_images"],
            "Whole-Image Acc (%)": round(abl["whole_image_acc"] * 100, 2),
            "1S-YOLO12n Acc (%)": (
                round(abl["one_stage_n_acc"] * 100, 2) if "one_stage_n_acc" in abl else None
            ),
            "1S-YOLO12s Acc (%)": (
                round(abl["one_stage_s_acc"] * 100, 2) if "one_stage_s_acc" in abl else None
            ),
            "2-Stage Acc (%)": round(abl["two_stage_acc"] * 100, 2),
            "Delta Acc 2S-W (pp)": round((abl["two_stage_acc"] - abl["whole_image_acc"]) * 100, 2),
            "Oracle GT Acc (%)": round(abl["oracle_gt_acc"] * 100, 2),
            "Whole-Image Macro-F1 (%)": round(abl["whole_image_macro_f1"] * 100, 2),
            "1S-YOLO12n Macro-F1 (%)": (
                round(abl["one_stage_n_macro_f1"] * 100, 2)
                if "one_stage_n_macro_f1" in abl
                else None
            ),
            "1S-YOLO12s Macro-F1 (%)": (
                round(abl["one_stage_s_macro_f1"] * 100, 2)
                if "one_stage_s_macro_f1" in abl
                else None
            ),
            "2-Stage Macro-F1 (%)": round(abl["two_stage_macro_f1"] * 100, 2),
            "Delta F1 2S-W (pp)": round(
                (abl["two_stage_macro_f1"] - abl["whole_image_macro_f1"]) * 100, 2
            ),
            "Oracle GT Macro-F1 (%)": round(abl["oracle_gt_macro_f1"] * 100, 2),
            "McNemar p (W vs 2S)": f"{abl['mcnemar_p_whole_vs_2stage']:.4g}",
            "McNemar p (1S-s vs 2S)": (
                f"{abl['mcnemar_p_1stage_s_vs_2stage']:.4g}"
                if "mcnemar_p_1stage_s_vs_2stage" in abl
                else ""
            ),
        }
        cls_rows.append(row_cls)
    df_cls_all = pd.DataFrame(cls_rows)
    if len(df_cls_all) > 0:
        df_cls_all.to_csv(
            os.path.join(reports_dir, f"summary_stage1_cls_contribution_{eval_split}.csv"),
            index=False,
        )
        print("\n" + "=" * 125)
        print("🧪 BẢNG 4: ĐÓNG GÓP CỦA STAGE 1 ĐỐI VỚI PHÂN LOẠI ẢNH ĐƠN BỆNH")
        print("=" * 125)
        print(df_cls_all.to_string(index=False))

    # Figure 1
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.8))
    palette_det = ["#6c757d", "#3b82f6", "#10b981"]
    ds_order = [r["dataset"] for r in all_results]
    model_order = [r["model"] for r in all_results[0]["detection_results"]]
    x_pos = np.arange(len(ds_order))
    bar_w = 0.25
    for m_idx, m_name in enumerate(model_order):
        vals, err_lo, err_hi = [], [], []
        for res in all_results:
            r = res["detection_results"][m_idx]
            v = r["mAP50"] * 100.0
            vals.append(v)
            err_lo.append(max(0.0, v - r["map50_ci95_low"] * 100.0))
            err_hi.append(max(0.0, r["map50_ci95_high"] * 100.0 - v))
        offset = (m_idx - 1) * bar_w
        bars = axes[0].bar(
            x_pos + offset,
            vals,
            width=bar_w,
            color=palette_det[m_idx],
            label=m_name,
            yerr=[err_lo, err_hi],
            capsize=3,
            error_kw={"elinewidth": 1.1, "ecolor": "#1f2937"},
        )
        for rect, v, hi in zip(bars, vals, err_hi):
            axes[0].text(
                rect.get_x() + rect.get_width() / 2.0,
                v + hi + 1.2,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(ds_order)
    axes[0].set_ylabel("mAP@50 (%)")
    axes[0].set_title(
        f"(a) End-to-End COCO mAP@50 (%) ± 95% CI\n(topk=1, conf=0.001 | {mode_label})",
        fontweight="bold",
    )
    axes[0].set_ylim(0, 110)
    axes[0].legend(title="", fontsize=8.5, loc="upper left")

    sns.barplot(
        data=df_det_all,
        x="Dataset",
        y="Matched Macro-F1 (%)",
        hue="Model",
        palette=palette_det,
        ax=axes[1],
    )
    axes[1].set_title(
        "(b) Phân loại Bệnh trên Box đã Định vị\n(Matched-Box Macro-F1, IoU ≥ 0.5)",
        fontweight="bold",
    )
    axes[1].set_ylim(0, 108)
    for c in axes[1].containers:
        axes[1].bar_label(c, fmt="%.1f", fontsize=8.5, padding=2)
    axes[1].legend(title="", fontsize=8.5, loc="upper left")

    if len(df_cls_all) > 0:
        plot_cls_rows = []
        for _, row in df_cls_all.iterrows():
            plot_cls_rows.append(
                {
                    "Dataset": row["Dataset"],
                    "Method": "Whole-Image (W)",
                    "Macro-F1 (%)": row["Whole-Image Macro-F1 (%)"],
                }
            )
            if pd.notna(row.get("1S-YOLO12n Macro-F1 (%)")):
                plot_cls_rows.append(
                    {
                        "Dataset": row["Dataset"],
                        "Method": "1-Stage YOLO12n (A)",
                        "Macro-F1 (%)": row["1S-YOLO12n Macro-F1 (%)"],
                    }
                )
            if pd.notna(row.get("1S-YOLO12s Macro-F1 (%)")):
                plot_cls_rows.append(
                    {
                        "Dataset": row["Dataset"],
                        "Method": "1-Stage YOLO12s (B)",
                        "Macro-F1 (%)": row["1S-YOLO12s Macro-F1 (%)"],
                    }
                )
            plot_cls_rows.append(
                {
                    "Dataset": row["Dataset"],
                    "Method": "2-Stage (C)",
                    "Macro-F1 (%)": row["2-Stage Macro-F1 (%)"],
                }
            )
            plot_cls_rows.append(
                {
                    "Dataset": row["Dataset"],
                    "Method": "Oracle GT (E)",
                    "Macro-F1 (%)": row["Oracle GT Macro-F1 (%)"],
                }
            )
        df_cls_plot = pd.DataFrame(plot_cls_rows)
        n_methods = df_cls_plot["Method"].nunique()
        cls_palette = (
            ["#ef4444", "#6c757d", "#3b82f6", "#10b981", "#f59e0b"]
            if n_methods == 5
            else ["#ef4444", "#10b981", "#f59e0b"]
        )
        sns.barplot(
            data=df_cls_plot,
            x="Dataset",
            y="Macro-F1 (%)",
            hue="Method",
            palette=cls_palette,
            ax=axes[2],
        )
        axes[2].set_title(
            "(c) Đóng góp Stage 1 cho Phân loại Ảnh (H2)\n(W vs 1-Stage A/B vs 2-Stage C vs Oracle GT)",
            fontweight="bold",
        )
        axes[2].set_ylim(0, 108)
        for c in axes[2].containers:
            axes[2].bar_label(c, fmt="%.1f", fontsize=8.0, padding=2)
        axes[2].legend(title="", fontsize=8.0, loc="lower right")
    else:
        axes[2].set_visible(False)

    plt.tight_layout()
    fig1_path = os.path.join(reports_dir, f"fig1_two_stage_proof_multi_benchmark_{eval_split}.png")
    plt.savefig(fig1_path, dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    # Figure 2: Per-class AP@50 delta
    fig2_path = None
    fig2_datasets = [r for r in all_results if len(r["class_names"]) >= 6]
    if fig2_datasets:
        fig, axes = plt.subplots(
            1,
            len(fig2_datasets),
            figsize=(
                9 * len(fig2_datasets),
                max(5.5, 0.32 * max(len(r["class_names"]) for r in fig2_datasets)),
            ),
        )
        if len(fig2_datasets) == 1:
            axes = [axes]
        for ax, res in zip(axes, fig2_datasets):
            ap_1n = res["detection_results"][0]["per_class_AP50"]
            ap_2s = res["detection_results"][2]["per_class_AP50"]
            deltas = []
            for cid, cname in enumerate(res["class_names"]):
                if str(cid) in ap_1n or cid in ap_1n:
                    v1 = ap_1n.get(cid, ap_1n.get(str(cid), 0.0))
                    v2 = ap_2s.get(cid, ap_2s.get(str(cid), 0.0))
                    deltas.append((cname, (v2 - v1) * 100.0))
            deltas.sort(key=lambda x: x[1])
            names_s = [x[0] for x in deltas]
            vals_s = [x[1] for x in deltas]
            colors = ["#10b981" if v >= 0 else "#ef4444" for v in vals_s]
            ax.barh(names_s, vals_s, color=colors)
            ax.axvline(0, color="black", linewidth=1.0)
            ax.set_xlabel("Δ AP@50 (2-Stage − 1-Stage YOLO12n, điểm %)")
            ax.set_title(
                f"{res['dataset']}: Mức tăng/giảm AP@50 theo từng lớp bệnh", fontweight="bold"
            )
        plt.tight_layout()
        fig2_path = os.path.join(reports_dir, f"fig2_per_class_ap50_gain_{eval_split}.png")
        plt.savefig(fig2_path, dpi=300, bbox_inches="tight")
        if show_plots:
            plt.show()
        else:
            plt.close(fig)

    # Figure 3: GFLOPs vs K
    gp0 = all_results[0]["gflops_profile"]
    k_vals = np.linspace(0, 40, 41)
    gf_1n = np.full_like(k_vals, gp0["gflops_1stage_n"], dtype=float)
    gf_1s = np.full_like(k_vals, gp0["gflops_1stage_s"], dtype=float)
    gf_2s = gp0["gflops_stage1"] + k_vals * gp0["gflops_stage2_per_box"]
    k_star = gp0["breakeven_k_vs_1stage_s"]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(
        k_vals,
        gf_1n,
        "--",
        color="#6c757d",
        linewidth=2.2,
        label=f"1-Stage YOLO12n ({gp0['gflops_1stage_n']:.2f} GFLOPs cố định)",
    )
    ax.plot(
        k_vals,
        gf_1s,
        "--",
        color="#3b82f6",
        linewidth=2.2,
        label=f"1-Stage YOLO12s ({gp0['gflops_1stage_s']:.2f} GFLOPs cố định)",
    )
    ax.plot(
        k_vals,
        gf_2s,
        "-",
        color="#10b981",
        linewidth=2.6,
        label=f"2-Stage ({gp0['gflops_stage1']:.2f} + K × {gp0['gflops_stage2_per_box']:.2f} GFLOPs)",
    )
    if 0 < k_star <= 40:
        ax.scatter([k_star], [gp0["gflops_1stage_s"]], color="#ef4444", s=70, zorder=5)
        ax.annotate(
            f"Điểm hòa vốn K* = {k_star:.1f} khung/ảnh",
            xy=(k_star, gp0["gflops_1stage_s"]),
            xytext=(min(k_star + 2.0, 26), gp0["gflops_1stage_s"] - 4.0),
            arrowprops={"arrowstyle": "->", "color": "#ef4444"},
            fontsize=9.5,
            fontweight="bold",
            color="#ef4444",
        )
    ds_colors = ["#8b5cf6", "#f59e0b", "#ec4899", "#14b8a6"]
    for idx, res in enumerate(all_results):
        k_avg = res["detection_results"][2]["avg_boxes_op"]
        gf_avg = res["detection_results"][2]["gflops_op_mean"]
        col = ds_colors[idx % len(ds_colors)]
        ax.axvline(k_avg, color=col, linestyle=":", linewidth=1.6, alpha=0.85)
        ax.scatter(
            [k_avg],
            [gf_avg],
            color=col,
            s=60,
            zorder=6,
            label=f"{res['dataset']} (Avg K={k_avg:.1f} → {gf_avg:.1f} GFLOPs)",
        )
    ax.set_xlabel("Số khung dự đoán mỗi ảnh (K, tại ngưỡng vận hành conf ≥ 0.20)")
    ax.set_ylabel("Tổng chi phí tính toán (GFLOPs / ảnh)")
    ax.set_title("Phân tích Chi phí Tính toán (GFLOPs/ảnh) theo Số khung Mỗi ảnh (K)", fontweight="bold")
    ax.set_xlim(0, 40)
    ax.set_ylim(0, max(gf_2s[-1], gp0["gflops_1stage_s"]) * 1.12)
    ax.legend(fontsize=8.5, loc="upper left")
    plt.tight_layout()
    fig3_path = os.path.join(reports_dir, f"fig3_compute_gflops_vs_boxes_{eval_split}.png")
    plt.savefig(fig3_path, dpi=300, bbox_inches="tight")
    if show_plots:
        plt.show()
    else:
        plt.close(fig)

    print(f"\n✅ Đã lưu đầy đủ bảng CSV và 3 biểu đồ độ phân giải cao (300 DPI) tại: {reports_dir}")
    return {
        "df_det_all": df_det_all,
        "df_dual_test": df_dual_test,
        "df_gflops": df_gflops,
        "df_boot": df_boot,
        "df_cls_all": df_cls_all,
        "figures": [p for p in [fig1_path, fig2_path, fig3_path] if p],
    }
