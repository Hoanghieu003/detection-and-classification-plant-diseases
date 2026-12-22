"""Controlled Stage-2 fairness & proposal-alignment ablation (`H4a: C_ctx`, `H4b: C2_bg`) + T4 eval sync.

Reuses 100% of existing `1stage_yolo12n` (A), `1stage_yolo12s` (B), `stage1_1class_yolo12n` (Stage 1),
`stage2_cls_best.pt` (naive baseline C), and `whole_image_cls_best.pt` (W) checkpoints without overwriting
any baseline weights or baseline report rows.

Variants implemented:
- `C_ctx` (`H4a` — Fair Context, Geometry & Imbalance Control):
    * Aspect-preserving `LetterboxSquare(224, fill=(114, 114, 114))` (eliminates aspect-ratio warping)
    * Expanded context crop `pad_ratio = 0.25` (preserves venation & chlorotic halo around small lesions)
    * Disease-safe color augmentation (`hue = 0.0`, mild brightness/contrast/saturation only)
    * `ModelEMA` (fair parity with Ultralytics YOLO12 default EMA)
    * Effective-Number Class-Balanced Loss (`beta = 0.999`) + Prior Logit Adjustment (`tau = 0.35`)
- `C2_bg` (`H4b` — Train-Test Proposal Alignment & `(C+1)` Background Rejection):
    * Inherits all fair settings of `C_ctx`
    * Trains Stage 2 on GT crops (`pad_ratio = 0.25`) + Stage 1 predicted `train` proposals:
      - Positive proposals (`IoU >= 0.50` with GT) -> foreground disease label `0 .. C-1`
      - Hard-negative background proposals (`IoU < 0.20` with GT, including negative healthy leaves) -> `C`
      - Ambiguous proposals (`0.20 <= IoU < 0.50`) -> ignored
    * Background-suppressed score fusion `s_det * (1 - p_bg) * p_c` (benchmarked side-by-side against
      alpha-power `s_det^alpha * ((1 - p_bg) * p_c)^(1 - alpha)` strictly on `VAL`).
"""

import argparse
from collections import Counter
import copy
import glob
import json
import math
import os
import random
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.ops import box_iou, nms as tv_nms

from .config import (
    DATASET_SPLIT_SEED,
    DEFAULT_DRIVE_PROJECT_DIR,
    DEFAULT_LOCAL_WORK_DIR,
    SCHEMA_VERSION,
    WorkspacePaths,
    atomic_write_json,
    build_default_cfg,
    build_workspace_paths,
    get_device,
    set_seed,
)
from .dataset import (
    ManifestImageDataset,
    compute_sha256,
    load_gt_records,
    prepare_all_benchmarks,
)
from .eval import (
    _build_per_image_coco_cache,
    _fast_map50_from_image_weights,
    benchmark_operating_latency_2stage,
    compute_coco_map,
    compute_macro_f1_on_gt_classes,
    decode_two_stage_predictions,
    evaluate_error_decomposition,
    evaluate_oracle_gt_crops,
    filter_clean_test_records,
    find_best_operating_threshold,
    format_eval_device_label,
    generate_multi_benchmark_reports,
    infer_one_stage,
    infer_two_stage_raw_cache,
    mcnemar_image_level,
    paired_image_bootstrap_map50,
    run_full_benchmark_experiment,
)
from .model import count_parameters, create_classifier, load_classifier, measure_model_gflops

LETTERBOX_FILL_RGB: Tuple[int, int, int] = (114, 114, 114)
BEST_THR_GRID_MIN: float = 0.05
BEST_THR_GRID_MAX: float = 0.70


# ------------------------------------------------------------------------------
# 1. ASPECT-PRESERVING LETTERBOX, CONTEXT CROPPING & DISEASE-SAFE TRANSFORMS
# ------------------------------------------------------------------------------
def compute_letterbox_geometry(cw: int, ch: int, imgsz: int = 224) -> Tuple[int, int, int, int]:
    """Return `(new_w, new_h, pad_left, pad_top)` preserving aspect ratio inside `imgsz x imgsz`."""
    cw_safe = max(1, int(cw))
    ch_safe = max(1, int(ch))
    scale = float(imgsz) / float(max(cw_safe, ch_safe))
    nw = max(1, min(imgsz, int(round(cw_safe * scale))))
    nh = max(1, min(imgsz, int(round(ch_safe * scale))))
    pad_left = (imgsz - nw) // 2
    pad_top = (imgsz - nh) // 2
    return nw, nh, pad_left, pad_top


class LetterboxSquare:
    """Resize longest edge to `imgsz` while preserving exact aspect ratio and center-pad with `fill`."""

    def __init__(self, imgsz: int = 224, fill: Tuple[int, int, int] = LETTERBOX_FILL_RGB):
        self.imgsz = int(imgsz)
        self.fill = tuple(int(v) for v in fill)

    def __call__(self, img: PILImage.Image) -> PILImage.Image:
        cw, ch = img.size
        nw, nh, pad_left, pad_top = compute_letterbox_geometry(cw, ch, self.imgsz)
        resized = img.resize((nw, nh), resample=PILImage.Resampling.BILINEAR)
        if nw == self.imgsz and nh == self.imgsz:
            return resized
        canvas = PILImage.new("RGB", (self.imgsz, self.imgsz), self.fill)
        canvas.paste(resized, (pad_left, pad_top))
        return canvas


class AspectPreservingRandomZoom:
    """Randomly crop a `[scale_min, 1.0]` sub-window with the exact original aspect ratio."""

    def __init__(self, scale: Tuple[float, float] = (0.85, 1.0), p: float = 0.75):
        self.scale_min = float(scale[0])
        self.scale_max = float(scale[1])
        self.p = float(p)

    def __call__(self, img: PILImage.Image) -> PILImage.Image:
        if random.random() > self.p:
            return img
        cw, ch = img.size
        if cw < 8 or ch < 8:
            return img
        s = random.uniform(self.scale_min, self.scale_max)
        nw = max(4, min(cw, int(round(cw * s))))
        nh = max(4, min(ch, int(round(ch * s))))
        left = random.randint(0, max(0, cw - nw))
        top = random.randint(0, max(0, ch - nh))
        return img.crop((left, top, left + nw, top + nh))


def get_fair_stage2_transforms(
    imgsz: int = 224,
    fill: Tuple[int, int, int] = LETTERBOX_FILL_RGB,
):
    """Return `(train_tf, eval_tf)` with aspect-preserving Letterbox & chlorosis-safe color jitter."""
    train_tf = transforms.Compose(
        [
            AspectPreservingRandomZoom(scale=(0.85, 1.0), p=0.75),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15, fill=fill),
            # Zero hue jitter (`hue=0.0`) & mild saturation/brightness to preserve chlorosis cues
            transforms.ColorJitter(brightness=0.10, contrast=0.10, saturation=0.05, hue=0.0),
            LetterboxSquare(imgsz=imgsz, fill=fill),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            LetterboxSquare(imgsz=imgsz, fill=fill),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def extract_padded_crop_coords(
    box_xyxy: Sequence[float],
    img_w: int,
    img_h: int,
    pad_ratio: float = 0.25,
) -> Tuple[int, int, int, int]:
    """Compute clamped integer crop coordinates `(cx1, cy1, cx2, cy2)` with fractional context pad."""
    x1, y1, x2, y2 = map(float, box_xyxy)
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * float(pad_ratio)
    py = bh * float(pad_ratio)
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(int(img_w), int(round(x2 + px)))
    cy2 = min(int(img_h), int(round(y2 + py)))
    if cx2 <= cx1 + 1 or cy2 <= cy1 + 1:
        return 0, 0, int(img_w), int(img_h)
    return cx1, cy1, cx2, cy2


def extract_padded_crop_bgr(
    img_bgr: np.ndarray,
    box_xyxy: Sequence[float],
    pad_ratio: float = 0.25,
) -> np.ndarray:
    """Slice padded context crop from BGR image without aspect distortion."""
    h, w = img_bgr.shape[:2]
    cx1, cy1, cx2, cy2 = extract_padded_crop_coords(box_xyxy, w, h, pad_ratio=pad_ratio)
    return img_bgr[cy1:cy2, cx1:cx2]


# ------------------------------------------------------------------------------
# 2. CLASS-BALANCED LOSS (beta=0.999) + LOGIT ADJUSTMENT & MODEL EMA
# ------------------------------------------------------------------------------
def build_cb_logit_adjustment_tensors(
    class_counts: Dict[int, int],
    total_classes: int,
    num_fg_classes: int,
    cb_beta: float = 0.999,
    la_tau: float = 0.35,
    min_w: float = 0.15,
    max_w: float = 12.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `(cb_weights, logit_offsets)` combining Cui et al. (2019) & Menon et al. (2021).

    Foreground classes `0 .. num_fg_classes - 1` receive effective-number reweighting and centered
    prior logit adjustment `tau * log(pi_c)`. When a `(C+1)` background class (`id = num_fg_classes`)
    is present, its logit offset is kept at `0.0` so background rejection probability stays calibrated.
    """
    raw_w = np.ones(total_classes, dtype=np.float64)
    active_mask = np.zeros(total_classes, dtype=bool)
    for c in range(total_classes):
        cnt = int(class_counts.get(c, 0))
        if cnt > 0:
            eff_num = (1.0 - (cb_beta ** cnt)) / max(1e-12, 1.0 - cb_beta)
            raw_w[c] = 1.0 / max(1e-12, eff_num)
            active_mask[c] = True

    if np.any(active_mask):
        raw_w[active_mask] = raw_w[active_mask] / np.mean(raw_w[active_mask])
    cb_weights = np.clip(raw_w, min_w, max_w).astype(np.float32)

    logit_offsets = np.zeros(total_classes, dtype=np.float64)
    if la_tau > 0.0 and num_fg_classes > 0:
        fg_counts = np.array(
            [max(1, int(class_counts.get(c, 0))) for c in range(num_fg_classes)],
            dtype=np.float64,
        )
        fg_priors = fg_counts / np.sum(fg_counts)
        fg_shift = la_tau * np.log(np.clip(fg_priors, 1e-12, 1.0))
        fg_shift = fg_shift - np.mean(fg_shift)
        logit_offsets[:num_fg_classes] = fg_shift

    return (
        torch.tensor(cb_weights, dtype=torch.float32),
        torch.tensor(logit_offsets.astype(np.float32), dtype=torch.float32),
    )


class ClassBalancedLogitAdjustedLoss(nn.Module):
    """Cross-entropy loss with Effective-Number Class-Balanced weights & prior Logit Adjustment."""

    def __init__(
        self,
        cb_weights: torch.Tensor,
        logit_offsets: torch.Tensor,
        label_smoothing: float = 0.03,
    ):
        super().__init__()
        self.register_buffer("cb_weights", cb_weights.clone().float())
        self.register_buffer("logit_offsets", logit_offsets.clone().float())
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        adj_logits = logits.float() + self.logit_offsets.to(device=logits.device, dtype=torch.float32)
        w = self.cb_weights.to(device=logits.device, dtype=torch.float32)
        return F.cross_entropy(
            adj_logits,
            targets,
            weight=w,
            label_smoothing=self.label_smoothing,
        )


class ModelEMA:
    """Exponential Moving Average of model weights with warmup decay matching Ultralytics YOLO."""

    def __init__(self, model: nn.Module, decay: float = 0.999, tau: float = 200.0):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0
        self.decay = float(decay)
        self.tau = float(tau)

    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = self.decay * (1.0 - math.exp(-float(self.updates) / max(1.0, self.tau)))
        msd = model.state_dict()
        with torch.no_grad():
            for k, v in self.ema.state_dict().items():
                src = msd[k].detach()
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(src.to(dtype=v.dtype), alpha=1.0 - d)
                else:
                    v.copy_(src)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "ema_state_dict": self.ema.state_dict(),
            "updates": int(self.updates),
            "decay": float(self.decay),
            "tau": float(self.tau),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.ema.load_state_dict(state["ema_state_dict"])
        self.updates = int(state.get("updates", 0))
        self.decay = float(state.get("decay", self.decay))
        self.tau = float(state.get("tau", self.tau))


# ------------------------------------------------------------------------------
# 3. PROPOSAL MINING (`IoU >= 0.50` FG / `IoU < 0.20` BG) & MANIFEST BUILDERS
# ------------------------------------------------------------------------------
def classify_proposals_by_gt_iou(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    gt_boxes: np.ndarray,
    gt_labels: np.ndarray,
    num_fg_classes: int,
    pos_iou_thr: float = 0.50,
    bg_iou_thr: float = 0.20,
) -> Dict[str, Any]:
    """Partition Stage-1 predicted boxes into positive FG (`IoU >= 0.50`), hard-negative BG (`IoU < 0.20`), and ignored.

    On negative-background images (`len(gt_boxes) == 0`), every predicted box has `max_iou = 0.0`
    and is assigned `label = num_fg_classes` (`C`, the `(C+1)` background class).
    """
    p_boxes = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4)
    p_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    g_boxes = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4)
    g_labels = np.asarray(gt_labels, dtype=np.int64).reshape(-1)

    positives: List[Dict[str, Any]] = []
    backgrounds: List[Dict[str, Any]] = []
    ignored_count = 0
    bg_class_id = int(num_fg_classes)

    if len(p_boxes) == 0:
        return {"positives": positives, "backgrounds": backgrounds, "ignored_count": 0}

    if len(g_boxes) == 0:
        for i in range(len(p_boxes)):
            backgrounds.append(
                {
                    "box": p_boxes[i].tolist(),
                    "s_det": float(p_scores[i]),
                    "iou": 0.0,
                    "label": bg_class_id,
                }
            )
        return {"positives": positives, "backgrounds": backgrounds, "ignored_count": 0}

    ious = box_iou(torch.from_numpy(p_boxes), torch.from_numpy(g_boxes)).numpy()
    for i in range(len(p_boxes)):
        best_g = int(np.argmax(ious[i]))
        max_iou = float(ious[i, best_g])
        if max_iou >= pos_iou_thr:
            positives.append(
                {
                    "box": p_boxes[i].tolist(),
                    "s_det": float(p_scores[i]),
                    "iou": max_iou,
                    "label": int(g_labels[best_g]),
                }
            )
        elif max_iou < bg_iou_thr:
            backgrounds.append(
                {
                    "box": p_boxes[i].tolist(),
                    "s_det": float(p_scores[i]),
                    "iou": max_iou,
                    "label": bg_class_id,
                }
            )
        else:
            ignored_count += 1

    return {
        "positives": positives,
        "backgrounds": backgrounds,
        "ignored_count": int(ignored_count),
    }


def build_or_load_c_ctx_manifests(
    ds_root: str,
    pad_ratio: float = 0.25,
    min_crop_px: int = 12,
    splits: Sequence[str] = ("train", "val"),
    resume: bool = True,
) -> Dict[str, str]:
    """Generate/reuse expanded-context (`pad_ratio=0.25`) GT crop manifests strictly for requested splits."""
    mc_root = os.path.join(ds_root, "multiclass")
    pad_tag = f"pad{int(round(pad_ratio * 100)):03d}"
    out_root = os.path.join(ds_root, f"stage2_crops_{pad_tag}")
    os.makedirs(out_root, exist_ok=True)
    manifests: Dict[str, str] = {}

    for sp in splits:
        assert sp in ("train", "val", "test"), f"Invalid split: {sp}"
        m_path = os.path.join(out_root, f"{sp}_manifest.json")
        if resume and os.path.exists(m_path):
            manifests[sp] = m_path
            continue

        recs = load_gt_records(mc_root, sp)
        crop_dir = os.path.join(out_root, sp)
        os.makedirs(crop_dir, exist_ok=True)
        items: List[Dict[str, Any]] = []
        for rec in recs:
            if len(rec["boxes"]) == 0:
                continue
            img = cv2.imread(rec["img_path"])
            if img is None:
                continue
            stem = os.path.splitext(os.path.basename(rec["img_path"]))[0]
            for j, (box, lbl) in enumerate(zip(rec["boxes"], rec["labels"])):
                crop_bgr = extract_padded_crop_bgr(img, box, pad_ratio=pad_ratio)
                if crop_bgr.shape[0] < min_crop_px or crop_bgr.shape[1] < min_crop_px:
                    continue
                c_path = os.path.join(crop_dir, f"{stem}_gt{j:03d}_c{int(lbl)}.jpg")
                if not os.path.exists(c_path):
                    cv2.imwrite(c_path, crop_bgr)
                items.append(
                    {
                        "path": c_path,
                        "label": int(lbl),
                        "source_image": rec["img_path"],
                        "box": [float(v) for v in box],
                        "origin": "gt",
                    }
                )
        atomic_write_json(m_path, items)
        manifests[sp] = m_path
        print(f"   📦 [C_ctx] Đã tạo {len(items)} GT crops ({pad_tag}) cho split='{sp}'.")
    return manifests


def _resolve_stage1_ckpt_sha256(stage1_yolo, stage1_ckpt_path: Optional[str] = None) -> Tuple[str, str]:
    """Resolve Stage-1 checkpoint file path and exact SHA-256 fingerprint."""
    cand = stage1_ckpt_path or getattr(stage1_yolo, "ckpt_path", None)
    if not cand or not os.path.isfile(str(cand)):
        raise RuntimeError(
            f"Valid Stage-1 checkpoint file is required to compute stage1_best_pt_sha256 "
            f"(got stage1_ckpt_path={cand!r})."
        )
    abs_p = os.path.abspath(str(cand))
    return abs_p, compute_sha256(abs_p)


def build_or_load_c2_bg_manifests(
    ds_root: str,
    stage1_yolo,
    num_fg_classes: int,
    pad_ratio: float = 0.25,
    det_imgsz: int = 640,
    s1_mine_conf: float = 0.05,
    s1_iou: float = 0.60,
    max_det: int = 100,
    pos_iou_thr: float = 0.50,
    bg_iou_thr: float = 0.20,
    max_bg_to_fg_ratio: float = 0.35,
    min_bg_samples: int = 250,
    min_crop_px: int = 12,
    splits: Sequence[str] = ("train", "val"),
    resume: bool = True,
    smoke_test: bool = False,
    smoke_max_mine_imgs: int = 64,
    seed: int = 42,
    stage1_ckpt_path: Optional[str] = None,
    audit_report_dir: Optional[str] = None,
    dataset_name: Optional[str] = None,
) -> Dict[str, str]:
    """Mine Stage-1 proposals (`IoU>=0.50` FG + `IoU<0.20` hard-negative BG) combined with GT crops.

    P0-2 & P2-11 guarantees:
    - Strictly processes ONLY `('train', 'val')` splits — hard-fails if `'test'` is ever requested.
    - Isolates proposal cache directory AND crop filenames by `seed` (`stage2_c2_bg_pad025_seed{seed}`).
    - Embeds `stage1_best_pt_sha256` and `manifest_sha256` in `{split}_manifest_meta.json`, raising
      `RuntimeError` on resume if `seed` or `stage1_best_pt_sha256` mismatches (zero cross-seed contamination).
    - Persists crop counts & SHA-256 fingerprints to `audit_report_dir` on Google Drive when provided.
    """
    for sp in splits:
        if sp not in ("train", "val"):
            raise RuntimeError(
                f"FORBIDDEN: build_or_load_c2_bg_manifests only allows ('train', 'val'), got split={sp!r}!"
            )

    s1_abs_path, s1_sha256 = _resolve_stage1_ckpt_sha256(stage1_yolo, stage1_ckpt_path)
    ds_label = dataset_name or os.path.basename(os.path.normpath(ds_root))
    mc_root = os.path.join(ds_root, "multiclass")
    pad_tag = f"pad{int(round(pad_ratio * 100)):03d}"
    mode_prefix = "stage2_c2_bg_smoke" if smoke_test else "stage2_c2_bg"
    out_root = os.path.join(ds_root, f"{mode_prefix}_{pad_tag}_seed{int(seed)}")
    os.makedirs(out_root, exist_ok=True)

    gt_manifests = build_or_load_c_ctx_manifests(
        ds_root, pad_ratio=pad_ratio, min_crop_px=min_crop_px, splits=splits, resume=resume
    )
    manifests: Dict[str, str] = {}
    audit_splits: Dict[str, Any] = {}

    for sp in splits:
        m_path = os.path.join(out_root, f"{sp}_manifest.json")
        meta_path = os.path.join(out_root, f"{sp}_manifest_meta.json")
        if resume and os.path.exists(m_path):
            if not os.path.exists(meta_path):
                raise RuntimeError(
                    f"Missing proposal manifest metadata {meta_path} for existing {m_path}; "
                    f"refusing unverified proposal cache."
                )
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta_cached = json.load(mf)
                with open(m_path, "r", encoding="utf-8") as f:
                    items_cached = json.load(f)
            except Exception as e:
                raise RuntimeError(
                    f"Corrupt C2_bg proposal manifest/meta at {out_root} (split={sp}): {e}"
                ) from e

            if int(meta_cached.get("seed", -1)) != int(seed):
                raise RuntimeError(
                    f"C2_bg proposal cache seed mismatch at {meta_path}: "
                    f"cached seed={meta_cached.get('seed')} != requested seed={seed}."
                )
            if meta_cached.get("stage1_best_pt_sha256") != s1_sha256:
                raise RuntimeError(
                    f"C2_bg proposal cache Stage-1 SHA-256 mismatch at {meta_path}: "
                    f"cached={meta_cached.get('stage1_best_pt_sha256')} != current={s1_sha256}."
                )
            if (
                bool(meta_cached.get("smoke_test")) != bool(smoke_test)
                or abs(float(meta_cached.get("pad_ratio", -1.0)) - float(pad_ratio)) > 1e-6
                or meta_cached.get("split") != sp
            ):
                raise RuntimeError(
                    f"C2_bg proposal cache config mismatch at {meta_path}: {meta_cached}"
                )
            actual_m_sha = compute_sha256(m_path)
            if meta_cached.get("manifest_sha256") != actual_m_sha or len(items_cached) != int(
                meta_cached.get("counts", {}).get("total", -1)
            ):
                raise RuntimeError(
                    f"C2_bg proposal manifest integrity check failed at {m_path}: "
                    f"expected sha={meta_cached.get('manifest_sha256')}, got={actual_m_sha}."
                )
            manifests[sp] = m_path
            audit_splits[sp] = meta_cached
            continue

        with open(gt_manifests[sp], "r", encoding="utf-8") as f:
            fg_items: List[Dict[str, Any]] = list(json.load(f))

        recs = load_gt_records(
            mc_root,
            sp,
            max_imgs=(smoke_max_mine_imgs if smoke_test else None),
            seed=seed,
        )
        if smoke_test:
            allowed_srcs = {r["img_path"] for r in recs}
            fg_items = [it for it in fg_items if it.get("source_image") in allowed_srcs]
        crop_dir = os.path.join(out_root, sp)
        os.makedirs(crop_dir, exist_ok=True)

        pos_prop_items: List[Dict[str, Any]] = []
        bg_candidates: List[Tuple[float, bool, Dict[str, Any], np.ndarray, str]] = []

        for rec in recs:
            img = cv2.imread(rec["img_path"])
            if img is None:
                continue
            res = stage1_yolo.predict(
                img,
                imgsz=det_imgsz,
                conf=s1_mine_conf,
                iou=s1_iou,
                max_det=max_det,
                verbose=False,
            )[0]
            if res.boxes is None or len(res.boxes) == 0:
                continue
            p_boxes = res.boxes.xyxy.cpu().numpy()
            p_scores = res.boxes.conf.cpu().numpy()

            part = classify_proposals_by_gt_iou(
                p_boxes,
                p_scores,
                rec["boxes"],
                rec["labels"],
                num_fg_classes=num_fg_classes,
                pos_iou_thr=pos_iou_thr,
                bg_iou_thr=bg_iou_thr,
            )
            stem = os.path.splitext(os.path.basename(rec["img_path"]))[0]
            is_neg_img = len(rec["boxes"]) == 0

            for k, p_info in enumerate(part["positives"]):
                crop_bgr = extract_padded_crop_bgr(img, p_info["box"], pad_ratio=pad_ratio)
                if crop_bgr.shape[0] < min_crop_px or crop_bgr.shape[1] < min_crop_px:
                    continue
                c_path = os.path.join(
                    crop_dir, f"{stem}_seed{int(seed)}_s1pos{k:03d}_c{p_info['label']}.jpg"
                )
                if not cv2.imwrite(c_path, crop_bgr):
                    raise RuntimeError(f"Failed writing positive proposal crop to {c_path}")
                pos_prop_items.append(
                    {
                        "path": c_path,
                        "label": int(p_info["label"]),
                        "source_image": rec["img_path"],
                        "box": p_info["box"],
                        "s_det": p_info["s_det"],
                        "iou": p_info["iou"],
                        "origin": "s1_pos",
                        "seed": int(seed),
                        "stage1_best_pt_sha256": s1_sha256,
                    }
                )

            # Cap per-image BG candidates to top-6 highest-s_det FPs so no single image dominates
            bgs_sorted = sorted(part["backgrounds"], key=lambda x: -x["s_det"])[:6]
            for k, b_info in enumerate(bgs_sorted):
                crop_bgr = extract_padded_crop_bgr(img, b_info["box"], pad_ratio=pad_ratio)
                if crop_bgr.shape[0] < min_crop_px or crop_bgr.shape[1] < min_crop_px:
                    continue
                c_path = os.path.join(
                    crop_dir, f"{stem}_seed{int(seed)}_s1bg{k:03d}_c{num_fg_classes}.jpg"
                )
                meta_item = {
                    "path": c_path,
                    "label": int(num_fg_classes),
                    "source_image": rec["img_path"],
                    "box": b_info["box"],
                    "s_det": b_info["s_det"],
                    "iou": b_info["iou"],
                    "origin": "s1_bg_neg_img" if is_neg_img else "s1_bg_pos_img",
                    "seed": int(seed),
                    "stage1_best_pt_sha256": s1_sha256,
                }
                bg_candidates.append((b_info["s_det"], is_neg_img, meta_item, crop_bgr, c_path))

        all_fg = fg_items + pos_prop_items
        eff_min_bg = 32 if smoke_test else int(min_bg_samples)
        target_bg_cap = max(eff_min_bg, int(round(len(all_fg) * float(max_bg_to_fg_ratio))))
        # Prioritize negative-image FPs and highest-confidence Stage-1 FPs
        bg_candidates.sort(key=lambda t: (0 if t[1] else 1, -t[0]))
        selected_bg = bg_candidates[:target_bg_cap]

        bg_items: List[Dict[str, Any]] = []
        for _, _, meta_item, crop_bgr, c_path in selected_bg:
            if not cv2.imwrite(c_path, crop_bgr):
                raise RuntimeError(f"Failed writing background proposal crop to {c_path}")
            bg_items.append(meta_item)

        merged = all_fg + bg_items
        atomic_write_json(m_path, merged)
        m_sha256 = compute_sha256(m_path)
        cls_counter = Counter(int(x["label"]) for x in merged)
        meta_obj = {
            "dataset": ds_label,
            "split": sp,
            "seed": int(seed),
            "smoke_test": bool(smoke_test),
            "pad_ratio": float(pad_ratio),
            "s1_mine_conf": float(s1_mine_conf),
            "pos_iou_thr": float(pos_iou_thr),
            "bg_iou_thr": float(bg_iou_thr),
            "stage1_ckpt_path": s1_abs_path,
            "stage1_best_pt_sha256": s1_sha256,
            "manifest_dir": os.path.abspath(out_root),
            "manifest_path": os.path.abspath(m_path),
            "manifest_sha256": m_sha256,
            "counts": {
                "gt": int(len(fg_items)),
                "s1_pos": int(len(pos_prop_items)),
                "s1_hard_bg": int(len(bg_items)),
                "s1_bg_neg_img": int(sum(1 for x in bg_items if x.get("origin") == "s1_bg_neg_img")),
                "s1_bg_pos_img": int(sum(1 for x in bg_items if x.get("origin") == "s1_bg_pos_img")),
                "total": int(len(merged)),
            },
            "per_class_counts": {str(cid): int(cnt) for cid, cnt in sorted(cls_counter.items())},
        }
        atomic_write_json(meta_path, meta_obj)
        manifests[sp] = m_path
        audit_splits[sp] = meta_obj
        print(
            f"   📦 [C2_bg seed={seed}] Split='{sp}': GT={len(fg_items)} + S1_Pos={len(pos_prop_items)} + "
            f"S1_HardBG(class={num_fg_classes})={len(bg_items)} -> Tổng={len(merged)} crops "
            f"(S1_sha256={s1_sha256[:12]}...)."
        )

    if audit_report_dir:
        os.makedirs(audit_report_dir, exist_ok=True)
        audit_path = os.path.join(
            audit_report_dir, f"{ds_label}_c2_bg_manifest_audit_seed{int(seed)}.json"
        )
        atomic_write_json(
            audit_path,
            {
                "dataset": ds_label,
                "seed": int(seed),
                "smoke_test": bool(smoke_test),
                "pad_ratio": float(pad_ratio),
                "stage1_ckpt_path": s1_abs_path,
                "stage1_best_pt_sha256": s1_sha256,
                "splits": audit_splits,
            },
        )
    return manifests


# ------------------------------------------------------------------------------
# 4. FAIR STAGE-2 CLASSIFIER TRAINING (CB+LA LOSS + MODEL EMA + RESUME)
# ------------------------------------------------------------------------------
def _try_load_completed_fair_stage2(
    save_path: str,
    variant_tag: str,
    epochs: int,
    seed: int,
    device: str,
) -> Optional[Tuple[nn.Module, Dict[str, Any], List[Dict[str, Any]]]]:
    """Strictly validate & load a completed fair Stage-2 checkpoint (`seed`, `epochs`, `variant_tag`).

    Raises `RuntimeError` immediately if existing checkpoint files are corrupt or belong to a
    different `seed` or `variant_tag` (P0-4 & P1-5: zero silent fallbacks or silent overwrites).
    """
    last_path = (
        save_path.replace("_best.pt", "_last.pt")
        if "_best.pt" in save_path
        else save_path + ".last"
    )
    if not (os.path.exists(save_path) and os.path.exists(last_path)):
        return None

    try:
        last_state = torch.load(last_path, map_location=device, weights_only=False)
    except Exception as e:
        raise RuntimeError(
            f"Corrupt fair Stage-2 last-checkpoint {last_path} (refusing silent retrain): {e}"
        ) from e

    last_seed = last_state.get("seed")
    if last_seed is None or int(last_seed) != int(seed):
        raise RuntimeError(
            f"Fair Stage-2 last-checkpoint seed mismatch at {last_path}: "
            f"checkpoint seed={last_seed} != requested seed={seed}."
        )
    if last_state.get("variant_tag") != variant_tag:
        raise RuntimeError(
            f"Fair Stage-2 variant_tag mismatch at {last_path}: "
            f"checkpoint variant={last_state.get('variant_tag')} != requested={variant_tag}."
        )
    if not (
        last_state.get("completed", False)
        and int(last_state.get("target_epochs", -1)) == int(epochs)
    ):
        return None

    try:
        model, ckpt = load_classifier(save_path, device=device)
    except Exception as e:
        raise RuntimeError(
            f"Corrupt fair Stage-2 best-checkpoint {save_path} (refusing silent retrain): {e}"
        ) from e
    best_seed = ckpt.get("seed")
    if best_seed is None or int(best_seed) != int(seed):
        raise RuntimeError(
            f"Fair Stage-2 best-checkpoint seed mismatch at {save_path}: "
            f"checkpoint seed={best_seed} != requested seed={seed}."
        )
    if ckpt.get("variant_tag") != variant_tag:
        raise RuntimeError(
            f"Fair Stage-2 best-checkpoint variant mismatch at {save_path}: "
            f"checkpoint variant={ckpt.get('variant_tag')} != requested={variant_tag}."
        )
    print(
        f"   ⏭️ [Resume] Đã có Stage-2 ({variant_tag}, seed={seed}) tại {os.path.basename(save_path)} "
        f"(Best FG Val Macro-F1={ckpt['best_val_macro_f1']:.4f}, Acc={ckpt['best_val_acc']:.4f})"
    )
    return model, ckpt, last_state.get("history", [])


def train_fair_stage2_classifier(
    train_manifest: str,
    val_manifest: str,
    num_fg_classes: int,
    has_background_class: bool,
    save_path: str,
    variant_tag: str,
    pad_ratio: float = 0.25,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 5e-4,
    backbone: str = "efficientnet_b0",
    imgsz: int = 224,
    cb_beta: float = 0.999,
    la_tau: float = 0.35,
    ema_decay: float = 0.999,
    ema_tau: float = 200.0,
    resume: bool = True,
    max_train_items: Optional[int] = None,
    max_val_items: Optional[int] = None,
    seed: int = 42,
    workers: int = 2,
    device: Optional[str] = None,
    forbid_training: bool = False,
) -> Tuple[nn.Module, Dict[str, Any], List[Dict[str, Any]]]:
    """Train fair Stage-2 classifier (`C_ctx` or `C2_bg`) without touching baseline `stage2_cls`."""
    dev = device or get_device()
    set_seed(seed)
    total_classes = int(num_fg_classes) + (1 if has_background_class else 0)
    last_path = (
        save_path.replace("_best.pt", "_last.pt")
        if "_best.pt" in save_path
        else save_path + ".last"
    )

    if resume:
        loaded = _try_load_completed_fair_stage2(
            save_path=save_path,
            variant_tag=variant_tag,
            epochs=epochs,
            seed=seed,
            device=dev,
        )
        if loaded is not None:
            return loaded

    if forbid_training:
        raise RuntimeError(
            f"forbid_training=True (protected seed={seed}): refusing to train or overwrite "
            f"fair Stage-2 checkpoint {save_path}."
        )

    train_tf, eval_tf = get_fair_stage2_transforms(imgsz=imgsz)
    train_ds = ManifestImageDataset(
        train_manifest, transform=train_tf, max_items=max_train_items, seed=seed
    )
    val_ds = ManifestImageDataset(
        val_manifest, transform=eval_tf, max_items=max_val_items, seed=seed + 1
    )

    counts = Counter(int(x["label"]) for x in train_ds.items)
    cb_weights, logit_offsets = build_cb_logit_adjustment_tensors(
        counts,
        total_classes=total_classes,
        num_fg_classes=num_fg_classes,
        cb_beta=cb_beta,
        la_tau=la_tau,
    )

    pin_mem = dev == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=pin_mem,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_mem,
    )

    model = create_classifier(
        backbone=backbone,
        num_classes=total_classes,
        pretrained=True,
        drop_rate=0.25,
        device=dev,
    )
    ema = ModelEMA(model, decay=ema_decay, tau=ema_tau)
    n_params = count_parameters(model)
    criterion = ClassBalancedLogitAdjustedLoss(
        cb_weights=cb_weights.to(dev),
        logit_offsets=logit_offsets.to(dev),
        label_smoothing=0.03,
    ).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-6
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    start_epoch = 1
    best_score = -1.0
    history: List[Dict[str, Any]] = []
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    if resume and os.path.exists(last_path):
        try:
            st = torch.load(last_path, map_location=dev, weights_only=False)
        except Exception as e:
            raise RuntimeError(
                f"Corrupt mid-epoch fair Stage-2 checkpoint {last_path} (refusing silent retrain): {e}"
            ) from e
        st_seed = st.get("seed")
        if st_seed is None or int(st_seed) != int(seed):
            raise RuntimeError(
                f"Mid-epoch fair Stage-2 seed mismatch at {last_path}: "
                f"checkpoint seed={st_seed} != requested seed={seed}."
            )
        if st.get("variant_tag") != variant_tag:
            raise RuntimeError(
                f"Mid-epoch fair Stage-2 variant mismatch at {last_path}: "
                f"checkpoint variant={st.get('variant_tag')} != requested={variant_tag}."
            )
        if int(st.get("target_epochs", -1)) == int(epochs) and 1 <= int(st.get("epoch", 0)) < int(epochs):
            model.load_state_dict(st["state_dict"])
            if st.get("ema") is not None:
                ema.load_state_dict(st["ema"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            if st.get("scaler") is not None:
                scaler.load_state_dict(st["scaler"])
            start_epoch = int(st["epoch"]) + 1
            best_score = float(st.get("best_score", -1.0))
            history = st.get("history", [])
            print(
                f"   🔄 [Resume] Tiếp tục Stage-2 ({variant_tag}, seed={seed}) từ epoch {start_epoch}/{epochs}..."
            )

    t0 = time.time()
    for ep in range(start_epoch, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(dev, non_blocking=pin_mem)
            yb = yb.to(dev, non_blocking=pin_mem)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            tr_loss += float(loss.item()) * len(yb)
        scheduler.step()
        tr_loss /= max(1, len(train_ds))

        # Validate EMA weights strictly on VAL split (never touches TEST)
        eval_net = ema.ema
        eval_net.eval()
        val_preds_all: List[int] = []
        val_fg_only_preds: List[int] = []
        val_targets_all: List[int] = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(dev, non_blocking=pin_mem)
                with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                    logits = eval_net(xb)
                val_preds_all.extend(logits.argmax(dim=1).cpu().tolist())
                val_fg_only_preds.extend(logits[:, :num_fg_classes].argmax(dim=1).cpu().tolist())
                val_targets_all.extend(yb.tolist())

        val_t_arr = np.asarray(val_targets_all, dtype=np.int64)
        val_p_all_arr = np.asarray(val_preds_all, dtype=np.int64)
        val_p_fg_arr = np.asarray(val_fg_only_preds, dtype=np.int64)

        fg_mask = val_t_arr < num_fg_classes
        if np.any(fg_mask):
            fg_acc = float(accuracy_score(val_t_arr[fg_mask], val_p_fg_arr[fg_mask]))
            fg_f1 = compute_macro_f1_on_gt_classes(
                val_t_arr[fg_mask].tolist(), val_p_fg_arr[fg_mask].tolist()
            )
        else:
            fg_acc, fg_f1 = 0.0, 0.0

        bg_mask = val_t_arr == num_fg_classes
        bg_rec = (
            float(np.mean(val_p_all_arr[bg_mask] == num_fg_classes))
            if (has_background_class and np.any(bg_mask))
            else 0.0
        )
        overall_f1 = compute_macro_f1_on_gt_classes(val_targets_all, val_preds_all)

        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss,
                "val_fg_acc": fg_acc,
                "val_fg_macro_f1": fg_f1,
                "val_bg_recall": bg_rec,
                "val_overall_macro_f1": overall_f1,
            }
        )

        # Checkpoint selection strictly on VAL: prioritize foreground Macro-F1 (+ mild BG specificity tie-break)
        score = (
            (0.92 * fg_f1 + 0.08 * overall_f1 + 1e-4 * fg_acc)
            if has_background_class
            else (fg_f1 + 1e-4 * fg_acc)
        )
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": eval_net.state_dict(),
                    "backbone": backbone,
                    "num_classes": total_classes,
                    "num_fg_classes": int(num_fg_classes),
                    "has_background_class": bool(has_background_class),
                    "variant_tag": variant_tag,
                    "pad_ratio": float(pad_ratio),
                    "letterbox": True,
                    "cb_beta": float(cb_beta),
                    "la_tau": float(la_tau),
                    "ema_decay": float(ema_decay),
                    "imgsz": int(imgsz),
                    "best_val_acc": fg_acc,
                    "best_val_macro_f1": fg_f1,
                    "best_val_bg_recall": bg_rec,
                    "best_val_overall_macro_f1": overall_f1,
                    "n_params": n_params,
                    "seed": int(seed),
                },
                save_path,
            )

        torch.save(
            {
                "epoch": ep,
                "target_epochs": int(epochs),
                "completed": (ep == epochs),
                "variant_tag": variant_tag,
                "best_score": best_score,
                "history": history,
                "state_dict": model.state_dict(),
                "ema": ema.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "seed": int(seed),
            },
            last_path,
        )

        if ep in (1, 10, 20, epochs):
            bg_str = f" | val_bg_rec={bg_rec:.4f}" if has_background_class else ""
            print(
                f"   [{variant_tag} Ep {ep:02d}/{epochs}] loss={tr_loss:.4f} | "
                f"val_fg_acc={fg_acc:.4f} | val_fg_F1={fg_f1:.4f}{bg_str}"
            )

    elapsed = time.time() - t0
    ckpt = torch.load(save_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(
        f"   ✅ Hoàn tất Stage-2 ({variant_tag}, {n_params/1e6:.2f}M params) trong {elapsed:.1f}s | "
        f"Best FG Acc={ckpt['best_val_acc']:.4f}, FG Macro-F1={ckpt['best_val_macro_f1']:.4f}"
    )
    return model, ckpt, history


# ------------------------------------------------------------------------------
# 5. BACKGROUND-SUPPRESSED SCORE FUSION (`s_det * (1 - p_bg) * p_c` vs ALPHA)
# ------------------------------------------------------------------------------
def compute_bg_suppressed_scores(
    s_det: np.ndarray,
    probs: np.ndarray,
    num_fg_classes: int,
    fusion_mode: str = "joint",
    alpha: float = 0.5,
) -> Dict[str, np.ndarray]:
    """Compute background-suppressed foreground class scores (`topk_per_box = 1` compatible).

    When `probs` has `C+1` columns (`C2_bg`), `p_bg = probs[:, C]` and the background-suppressed
    class confidence is `(1 - p_bg) * p_c`. When `probs` has `C` columns (`C_ctx`), `p_bg = 0`.
    - `fusion_mode == "joint"`: `score(i, c) = s_det[i] * (1 - p_bg[i]) * p[i, c]`
    - `fusion_mode == "alpha"`: `score(i, c) = s_det[i]^alpha * ((1 - p_bg[i]) * p[i, c])^(1 - alpha)`
    """
    s_arr = np.clip(np.asarray(s_det, dtype=np.float32).reshape(-1), 0.0, 1.0)
    p_arr = np.asarray(probs, dtype=np.float32)
    if len(s_arr) == 0:
        return {
            "fg_probs": np.zeros((0, num_fg_classes), dtype=np.float32),
            "p_bg": np.zeros((0,), dtype=np.float32),
            "joint_matrix": np.zeros((0, num_fg_classes), dtype=np.float32),
            "coco_matrix": np.zeros((0, num_fg_classes), dtype=np.float32),
            "top1_labels": np.zeros((0,), dtype=np.int64),
            "top1_p_cls": np.zeros((0,), dtype=np.float32),
            "top1_joint_scores": np.zeros((0,), dtype=np.float32),
            "top1_coco_scores": np.zeros((0,), dtype=np.float32),
        }

    fg_probs = np.clip(p_arr[:, :num_fg_classes], 0.0, 1.0)
    if p_arr.shape[1] > num_fg_classes:
        p_bg = np.clip(p_arr[:, num_fg_classes], 0.0, 1.0)
    else:
        p_bg = np.zeros(len(s_arr), dtype=np.float32)

    non_bg = np.clip(1.0 - p_bg, 0.0, 1.0)
    eff_cls = non_bg[:, None] * fg_probs
    joint_mat = s_arr[:, None] * eff_cls

    if fusion_mode == "joint":
        coco_mat = joint_mat
    elif fusion_mode == "alpha":
        coco_mat = (np.clip(s_arr[:, None], 1e-6, 1.0) ** float(alpha)) * (
            np.clip(eff_cls, 1e-6, 1.0) ** (1.0 - float(alpha))
        )
    else:
        raise ValueError(f"Unsupported fusion_mode: {fusion_mode}")

    top1_labels = fg_probs.argmax(axis=1).astype(np.int64)
    idx = np.arange(len(s_arr))
    return {
        "fg_probs": fg_probs.astype(np.float32),
        "p_bg": p_bg.astype(np.float32),
        "joint_matrix": joint_mat.astype(np.float32),
        "coco_matrix": coco_mat.astype(np.float32),
        "top1_labels": top1_labels,
        "top1_p_cls": eff_cls[idx, top1_labels].astype(np.float32),
        "top1_joint_scores": joint_mat[idx, top1_labels].astype(np.float32),
        "top1_coco_scores": coco_mat[idx, top1_labels].astype(np.float32),
    }


def _classify_fair_crops_batched(
    stage2_cls: nn.Module,
    img_bgr: np.ndarray,
    boxes: np.ndarray,
    eval_tf,
    pad_ratio: float = 0.25,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> np.ndarray:
    dev = device or get_device()
    crop_tensors = []
    for box in boxes:
        crop_bgr = extract_padded_crop_bgr(img_bgr, box, pad_ratio=pad_ratio)
        crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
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


def infer_fair_two_stage_cache(
    stage1_yolo,
    stage2_cls: nn.Module,
    gt_records: List[Dict[str, Any]],
    total_cls_dim: int,
    num_fg_classes: int,
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.25,
    s1_conf: float = 0.001,
    s1_iou: float = 0.60,
    max_det: int = 100,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Run Stage 1 -> `pad_ratio` + `LetterboxSquare` -> Stage 2 (`C_ctx` or `C2_bg`), excluding disk I/O."""
    dev = device or get_device()
    _, eval_tf = get_fair_stage2_transforms(cls_imgsz)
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
            probs = _classify_fair_crops_batched(
                stage2_cls,
                img_bgr,
                boxes,
                eval_tf,
                pad_ratio=pad_ratio,
                cls_batch=cls_batch,
                device=dev,
            )
            sc_pack = compute_bg_suppressed_scores(
                s_det, probs, num_fg_classes=num_fg_classes, fusion_mode="joint"
            )
            keep_thr = sc_pack["top1_coco_scores"] >= s1_conf
            if np.any(keep_thr):
                cb = torch.from_numpy(boxes[keep_thr].astype(np.float32))
                cs = torch.from_numpy(sc_pack["top1_coco_scores"][keep_thr])
                cl = torch.from_numpy(sc_pack["top1_labels"][keep_thr])
                max_coord = cb.max() + 1.0
                _ = tv_nms(cb + cl.float()[:, None] * max_coord, cs, s1_iou)[:max_det]
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            s_det = np.zeros((0,), dtype=np.float32)
            probs = np.zeros((0, total_cls_dim), dtype=np.float32)

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        cache.append({"image_id": rec["image_id"], "boxes": boxes, "s_det": s_det, "probs": probs})

    return cache, float(np.mean(latencies)) if latencies else 0.0


def benchmark_fair_operating_latency_2stage(
    stage1_yolo,
    stage2_cls: nn.Module,
    gt_records: List[Dict[str, Any]],
    num_fg_classes: int,
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.25,
    op_conf: float = 0.20,
    iou_thr: float = 0.60,
    max_det: int = 100,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> float:
    """Measure operating latency (`op_conf=0.20`) for `C_ctx` / `C2_bg` excluding disk I/O."""
    dev = device or get_device()
    _, eval_tf = get_fair_stage2_transforms(cls_imgsz)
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
            probs = _classify_fair_crops_batched(
                stage2_cls,
                img_bgr,
                boxes,
                eval_tf,
                pad_ratio=pad_ratio,
                cls_batch=cls_batch,
                device=dev,
            )
            sc_pack = compute_bg_suppressed_scores(
                s_det, probs, num_fg_classes=num_fg_classes, fusion_mode="joint"
            )
            cb = torch.from_numpy(boxes.astype(np.float32))
            cs = torch.from_numpy(sc_pack["top1_coco_scores"])
            cl = torch.from_numpy(sc_pack["top1_labels"])
            max_coord = cb.max() + 1.0
            _ = tv_nms(cb + cl.float()[:, None] * max_coord, cs, iou_thr)[:max_det]

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(latencies)) if latencies else 0.0


def decode_fair_two_stage_predictions(
    cache: List[Dict[str, Any]],
    num_fg_classes: int,
    fusion_mode: str = "joint",
    alpha: float = 0.5,
    topk_per_box: int = 1,
    score_thr: float = 0.001,
    iou_thr: float = 0.60,
    max_det: int = 100,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decode `C_ctx` / `C2_bg` raw cache into COCO predictions & fair top-1 operating predictions."""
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
                "p_bg": np.zeros((0,), dtype=np.float32),
                "labels": np.zeros((0,), dtype=np.int64),
                "s_det": np.zeros((0,), dtype=np.float32),
            }
            preds_coco.append(empty)
            preds_top1.append(empty)
            continue

        sc = compute_bg_suppressed_scores(
            s_det,
            probs,
            num_fg_classes=num_fg_classes,
            fusion_mode=fusion_mode,
            alpha=alpha,
        )
        order1 = np.argsort(-sc["top1_coco_scores"])
        preds_top1.append(
            {
                "image_id": img_id,
                "boxes": boxes[order1],
                "scores": sc["top1_coco_scores"][order1],
                "joint_scores": sc["top1_joint_scores"][order1],
                "p_cls": sc["top1_p_cls"][order1],
                "p_bg": sc["p_bg"][order1],
                "labels": sc["top1_labels"][order1],
                "s_det": s_det[order1].astype(np.float32),
                "probs": sc["fg_probs"][order1],
            }
        )

        k = min(int(topk_per_box), int(num_fg_classes))
        cand_boxes, cand_scores, cand_labels = [], [], []
        topk_idx = np.argsort(-sc["coco_matrix"], axis=1)[:, :k]
        for i in range(len(boxes)):
            for c in topk_idx[i]:
                val_sc = float(sc["coco_matrix"][i, c])
                if val_sc >= score_thr:
                    cand_boxes.append(boxes[i])
                    cand_scores.append(val_sc)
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
        keep = tv_nms(cb + (cl.float() * max_coord)[:, None], cs, iou_thr)[:max_det]
        preds_coco.append(
            {
                "image_id": img_id,
                "boxes": cb[keep].numpy(),
                "scores": cs[keep].numpy(),
                "labels": cl[keep].numpy(),
            }
        )
    return preds_coco, preds_top1


def evaluate_fair_oracle_gt(
    gt_manifest_path: str,
    stage2_cls: nn.Module,
    num_fg_classes: int,
    eval_gt: List[Dict[str, Any]],
    cfg: Dict[str, Any],
    device: Optional[str] = None,
    restrict_to_eval_gt: bool = True,
) -> Dict[str, Any]:
    """Evaluate Oracle Upper Bound (`pad_ratio=0.25` + `LetterboxSquare` GT crops -> Stage 2)."""
    dev = device or get_device()
    _, eval_tf = get_fair_stage2_transforms(cfg["cls_imgsz"])
    allowed = {r["img_path"] for r in eval_gt} if restrict_to_eval_gt else None
    crop_ds = ManifestImageDataset(gt_manifest_path, transform=eval_tf, allowed_sources=allowed)
    if len(crop_ds) == 0:
        return {"top1_acc": 0.0, "macro_f1": 0.0, "num_crops": 0}

    loader = DataLoader(crop_ds, batch_size=cfg["cls_batch"], shuffle=False, num_workers=cfg["workers"])
    stage2_cls.eval()
    preds, tgts = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                logits = stage2_cls(xb)
            preds.extend(logits[:, :num_fg_classes].argmax(dim=1).cpu().tolist())
            tgts.extend(yb.tolist())
    return {
        "top1_acc": float(accuracy_score(tgts, preds)),
        "macro_f1": compute_macro_f1_on_gt_classes(tgts, preds),
        "num_crops": int(len(tgts)),
    }


# ------------------------------------------------------------------------------
# 6. ORCHESTRATOR FOR PRIORITY 1 (T4 SYNC) & PRIORITY 2 (`C_ctx` + `C2_bg`)
# ------------------------------------------------------------------------------
def sync_baseline_eval_on_current_device(
    datasets: Sequence[str],
    smoke_test: bool = False,
    eval_test: bool = False,
    seed: int = 42,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
) -> Dict[str, Any]:
    """Re-run eval-only (`recompute_eval=True`, `resume=True`) on saved baseline checkpoints.

    Synchronizes `PlantDoc` latency onto Tesla T4 (`CUDA:Tesla T4`) and populates `eval_device`,
    `Box_Weighted_mAP@50`, `Neg_FP_per_Img`, `Neg_False_Alarm_Rate (%)`, and `A vs B` bootstrap
    across all baseline JSONs and `summary_*_val.csv` tables without retraining any weight.
    """
    assert not eval_test, "Khóa tập TEST: EVAL_TEST phải giữ False trong toàn bộ Pha B!"
    paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )
    cfg = build_default_cfg(smoke_test=smoke_test, seed=seed)
    prepare_all_benchmarks(paths.datasets_dir, paths.raw_dir, seed=DATASET_SPLIT_SEED, resume=True)

    synced = {}
    for ds_name in datasets:
        synced[ds_name] = run_full_benchmark_experiment(
            ds_name=ds_name,
            cfg=cfg,
            paths=paths,
            seed=seed,
            resume=True,
            eval_test=False,
            smoke_test=smoke_test,
            recompute_eval=True,
        )
    generate_multi_benchmark_reports(
        reports_dir=paths.reports_dir,
        eval_split="val",
        schema_version=SCHEMA_VERSION,
        show_plots=False,
    )
    return synced


def check_best_thr_grid_boundary(
    ds_name: str,
    seed: int,
    model_key: str,
    best_thr: float,
    grid_min: float = BEST_THR_GRID_MIN,
    grid_max: float = BEST_THR_GRID_MAX,
) -> Optional[str]:
    """Return a STOP TRIGGER #6 warning string if `best_thr` hits the sweep boundary (`0.05` or `0.70`)."""
    t = float(best_thr)
    if abs(t - float(grid_min)) < 1e-6 or abs(t - float(grid_max)) < 1e-6:
        msg = (
            f"STOP TRIGGER #6 [{ds_name} | seed={seed} | model={model_key}]: "
            f"BestThr={t:.4f} hit operating-threshold grid boundary [{grid_min:.2f}, {grid_max:.2f}]. "
            f"STOP and consult user before expanding threshold grid or unlocking EVAL_TEST."
        )
        print(f"   🛑 {msg}")
        return msg
    return None


def _load_strict_baseline_alpha_val(base_json_path: str, expected_seed: int) -> float:
    """Strictly read `best_alpha_val` from baseline VAL report JSON (P0-4: zero silent `alpha=0.5` fallback)."""
    if not os.path.exists(base_json_path):
        raise FileNotFoundError(
            f"Missing required baseline VAL report {base_json_path} for seed={expected_seed}; "
            f"refusing silent fallback to alpha=0.5."
        )
    try:
        with open(base_json_path, "r", encoding="utf-8") as f:
            base_obj = json.load(f)
    except Exception as e:
        raise RuntimeError(
            f"Corrupt baseline VAL report JSON at {base_json_path}: {e}"
        ) from e

    if base_obj.get("eval_split") != "val" or bool(base_obj.get("eval_test", False)):
        raise RuntimeError(
            f"Invalid split in baseline VAL report {base_json_path}: "
            f"eval_split={base_obj.get('eval_split')!r}, eval_test={base_obj.get('eval_test')!r}."
        )
    rep_seed = base_obj.get("seed")
    if rep_seed is None or int(rep_seed) != int(expected_seed):
        raise RuntimeError(
            f"Seed mismatch in baseline VAL report {base_json_path}: "
            f"report seed={rep_seed} != requested seed={expected_seed}."
        )
    if "best_alpha_val" not in base_obj or base_obj["best_alpha_val"] is None:
        raise RuntimeError(
            f"Missing 'best_alpha_val' field in baseline VAL report {base_json_path}."
        )
    return float(base_obj["best_alpha_val"])


def _compute_paired_bootstrap_replicates_map50(
    gt_records: List[Dict[str, Any]],
    model_preds_dict: Dict[str, List[Dict[str, Any]]],
    num_classes: int,
    n_boot: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Compute exact per-replicate paired image-level bootstrap mAP@50 vectors (`[n_boot]`) per model."""
    n_imgs = len(gt_records)
    caches = {
        name: _build_per_image_coco_cache(gt_records, preds_coco, num_classes)
        for name, preds_coco in model_preds_dict.items()
    }
    rng = np.random.default_rng(seed)
    boot_scores = {name: np.empty(n_boot, dtype=np.float64) for name in model_preds_dict}
    for b in range(n_boot):
        sampled_idx = rng.integers(0, n_imgs, size=n_imgs)
        img_weights = np.bincount(sampled_idx, minlength=n_imgs)
        for name, (n_gt_mat, dets_c, _) in caches.items():
            boot_scores[name][b] = _fast_map50_from_image_weights(n_gt_mat, dets_c, img_weights)
    return boot_scores


def _pack_ablation_detection_bundle(
    gt_records: List[Dict[str, Any]],
    model_entries: Dict[str, Dict[str, Any]],
    locked_best_op_thrs: Dict[str, float],
    num_classes: int,
    cfg: Dict[str, Any],
    dev_label: str,
    seed: int,
    boot_npz_path: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], Dict[str, Any]]:
    """Evaluate COCO mAP, error decomposition at `@0.20` and `@locked_best_op_thrs`, and paired bootstrap.

    Never calls `find_best_operating_threshold`: operating thresholds must be pre-computed on VAL
    and passed explicitly via `locked_best_op_thrs`.
    """
    preds_boot_map = {k: v["coco"] for k, v in model_entries.items()}
    boot_ci, compare_pair = paired_image_bootstrap_map50(
        gt_records, preds_boot_map, num_classes, n_boot=cfg["bootstrap_n"], seed=seed
    )
    boot_reps = _compute_paired_bootstrap_replicates_map50(
        gt_records, preds_boot_map, num_classes, n_boot=cfg["bootstrap_n"], seed=seed
    )
    for k in preds_boot_map:
        assert abs(float(np.mean(boot_reps[k])) - float(boot_ci[k]["boot_mean"])) < 1e-10, (
            f"Bootstrap replicate mismatch for {k}"
        )
    if boot_npz_path:
        os.makedirs(os.path.dirname(boot_npz_path), exist_ok=True)
        np.savez_compressed(boot_npz_path, **{k: arr for k, arr in boot_reps.items()})

    candidate_pairs = [
        ("C_ctx", "C", "C_ctx (H4a) vs C (Naive 2-Stage)"),
        ("C2_bg", "C", "C2_bg (H4b) vs C (Naive 2-Stage)"),
        ("C2_bg", "C_ctx", "C2_bg (H4b) vs C_ctx (H4a)"),
        ("C_ctx", "A", "C_ctx (H4a) vs A (1-Stage YOLO12n)"),
        ("C_ctx", "B", "C_ctx (H4a) vs B (1-Stage YOLO12s)"),
        ("C2_bg", "A", "C2_bg (H4b) vs A (1-Stage YOLO12n)"),
        ("C2_bg", "B", "C2_bg (H4b) vs B (1-Stage YOLO12s)"),
        ("C", "A", "C (Naive 2-Stage) vs A (1-Stage YOLO12n)"),
        ("C", "B", "C (Naive 2-Stage) vs B (1-Stage YOLO12s)"),
        ("A", "B", "A (1-Stage YOLO12n) vs B (1-Stage YOLO12s)"),
    ]
    pairwise_boot: Dict[str, Any] = {}
    for lhs, rhs, desc in candidate_pairs:
        if lhs in model_entries and rhs in model_entries:
            res_cmp = compare_pair(lhs, rhs)
            res_cmp["description"] = desc
            pairwise_boot[f"{lhs}_vs_{rhs}"] = res_cmp

    det_rows: List[Dict[str, Any]] = []
    for key, info in model_entries.items():
        if key not in locked_best_op_thrs:
            raise KeyError(f"Missing locked BestThr from VAL for model key={key!r}.")
        b_thr = float(locked_best_op_thrs[key])
        at_boundary = (
            abs(b_thr - BEST_THR_GRID_MIN) < 1e-6 or abs(b_thr - BEST_THR_GRID_MAX) < 1e-6
        )

        coco_m = compute_coco_map(gt_records, info["coco"], num_classes, class_agnostic=False)
        p_agn = [
            {
                "image_id": p["image_id"],
                "boxes": p["boxes"],
                "scores": p.get("s_det", p["scores"]),
                "labels": p["labels"],
            }
            for p in info["top1"]
        ]
        agn_m = compute_coco_map(gt_records, p_agn, num_classes, class_agnostic=True)
        err_m = evaluate_error_decomposition(
            gt_records, info["top1"], num_classes, conf_thr=cfg["op_conf_thr"], iou_thr=0.50
        )
        err_best = evaluate_error_decomposition(
            gt_records, info["top1"], num_classes, conf_thr=b_thr, iou_thr=0.50
        )
        avg_b_eval = float(np.mean(info["eval_boxes"])) if info["eval_boxes"] else 0.0
        det_rows.append(
            {
                "key": key,
                "model": info["label"],
                "eval_device": dev_label,
                "params_M": round(info["params"] / 1e6, 2),
                "base_gflops": round(info["base_gf"], 2),
                "per_box_gflops": round(info["pb_gf"], 3),
                "avg_boxes_op": round(err_m["avg_boxes_op"], 2),
                "p95_boxes_op": round(err_m["p95_boxes_op"], 2),
                "avg_boxes_eval": round(avg_b_eval, 2),
                "gflops_op_mean": round(info["base_gf"] + err_m["avg_boxes_op"] * info["pb_gf"], 2),
                "gflops_op_p95": round(info["base_gf"] + err_m["p95_boxes_op"] * info["pb_gf"], 2),
                "gflops_eval_mean": round(info["base_gf"] + avg_b_eval * info["pb_gf"], 2),
                "latency_op_ms": round(info["lat_op"], 1),
                "latency_eval_ms": round(info["lat_eval"], 1),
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
                "best_op_thr_val": round(b_thr, 4),
                "best_thr_at_grid_boundary": bool(at_boundary),
                "e2e_precision_best_thr": err_best["e2e_precision"],
                "e2e_recall_best_thr": err_best["e2e_recall"],
                "e2e_f1_best_thr": err_best["e2e_f1"],
                "num_neg_images": err_m["num_neg_images"],
                "neg_fp_per_img": err_m["neg_fp_per_img"],
                "neg_false_alarm_rate": err_m["neg_false_alarm_rate"],
                "neg_fp_per_img_best_thr": err_best["neg_fp_per_img"],
                "neg_false_alarm_rate_best_thr": err_best["neg_false_alarm_rate"],
                "oracle_gt_crop_cls": info["oracle"],
                "fusion_info": info["fusion_info"],
                "per_class_AP50": coco_m["per_class_AP50"],
            }
        )
    return det_rows, boot_ci, pairwise_boot


def run_stage2_ablation_for_dataset(
    ds_name: str,
    variants: Sequence[str] = ("c_ctx", "c2_bg"),
    pad_ratio: float = 0.25,
    cb_beta: float = 0.999,
    la_tau: float = 0.35,
    smoke_test: bool = False,
    eval_test: bool = False,
    resume: bool = True,
    recompute_eval: bool = False,
    seed: int = 42,
    paths: Optional[WorkspacePaths] = None,
    cfg: Optional[Dict[str, Any]] = None,
    device: Optional[str] = None,
    forbid_training: bool = False,
    raise_on_boundary_thr: bool = False,
) -> Dict[str, Any]:
    """Run `H4a (C_ctx)` and/or `H4b (C2_bg)` reusing `A, B, Stage 1, C` checkpoints on `VAL`."""
    assert not eval_test, "Khóa tập TEST: EVAL_TEST phải giữ False trong giai đoạn đối chứng Stage 2!"
    from ultralytics import YOLO

    dev = device or get_device()
    set_seed(seed)
    paths = paths or build_workspace_paths(smoke_test=smoke_test)
    cfg = cfg or build_default_cfg(smoke_test=smoke_test, seed=seed)
    eval_split = "val"

    out_json = os.path.join(paths.reports_dir, f"{ds_name}_stage2_ablation_{eval_split}.json")
    boot_npz = os.path.join(
        paths.reports_dir, f"{ds_name}_stage2_boot_replicates_{eval_split}.npz"
    )
    req_variants = [v.lower() for v in variants]
    if resume and not recompute_eval and os.path.exists(out_json):
        try:
            with open(out_json, "r", encoding="utf-8") as f:
                cached = json.load(f)
        except Exception as e:
            raise RuntimeError(
                f"Corrupt Stage-2 ablation report JSON at {out_json} (refusing silent ignore): {e}"
            ) from e
        done_vars = set(cached.get("variants_evaluated", []))
        det0 = (cached.get("detection_results") or [{}])[0]
        has_p1_6_fields = (
            ("s1_loc_recall@50" in det0)
            and ("s1_matched_macro_f1" in det0)
            and ("e2e_gt_correct_rate" in det0)
            and os.path.exists(boot_npz)
        )
        if (
            cached.get("smoke_test") == bool(smoke_test)
            and int(cached.get("seed", -1)) == int(seed)
            and all(v in done_vars for v in req_variants)
            and has_p1_6_fields
        ):
            print(f"⏭️ [Resume] Đã có kết quả Stage-2 Ablation cho {ds_name} (seed={seed}): {out_json}")
            return cached
        if not has_p1_6_fields:
            print(
                f"🔄 [Stage-2 Ablation] Tái chạy eval-only cho {ds_name} (seed={seed}) để bổ sung "
                f"các trường chẩn đoán P1-6 & replicate bootstrap (không train lại checkpoint)."
            )

    ds_root = os.path.join(paths.datasets_dir, ds_name)
    mc_root = os.path.join(ds_root, "multiclass")
    s2_orig_root = os.path.join(ds_root, "stage2_crops")
    exp_dir = os.path.join(paths.runs_dir, ds_name)

    with open(os.path.join(ds_root, "dataset_summary.json"), "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    class_names = ds_summary["class_names"]
    num_classes = len(class_names)

    val_gt = load_gt_records(mc_root, "val", max_imgs=cfg["smoke_max_eval_imgs"], seed=seed)

    # Require existing A, B, Stage 1, and baseline C checkpoints (100% reuse — 0 YOLO training!)
    w_1n = os.path.join(exp_dir, "1stage_yolo12n", "weights", "best.pt")
    w_1s = os.path.join(exp_dir, "1stage_yolo12s", "weights", "best.pt")
    w_s1 = os.path.join(exp_dir, "stage1_1class_yolo12n", "weights", "best.pt")
    w_s2_base = os.path.join(exp_dir, "stage2_cls_best.pt")
    for req_p in (w_1n, w_1s, w_s1, w_s2_base):
        assert os.path.exists(req_p), (
            f"Thiếu checkpoint baseline bắt buộc ({req_p})! Hãy đảm bảo Drive đã gắn đúng runs_dir."
        )

    best_1s_n = YOLO(w_1n)
    best_1s_s = YOLO(w_1s)
    best_s1 = YOLO(w_s1)
    base_s2_cls, base_s2_ckpt = load_classifier(w_s2_base, device=dev)
    if base_s2_ckpt.get("seed") is not None and int(base_s2_ckpt["seed"]) != int(seed):
        raise RuntimeError(
            f"Baseline Stage-2 checkpoint seed mismatch at {w_s2_base}: "
            f"checkpoint seed={base_s2_ckpt.get('seed')} != requested seed={seed}."
        )

    params_1s_n = count_parameters(best_1s_n.model)
    params_1s_s = count_parameters(best_1s_s.model)
    params_s1 = count_parameters(best_s1.model)
    gflops_1s_n = measure_model_gflops(best_1s_n.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gflops_1s_s = measure_model_gflops(best_1s_s.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gflops_s1 = measure_model_gflops(best_s1.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gflops_s2_base = measure_model_gflops(base_s2_cls, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"]))

    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    dev_label = format_eval_device_label(dev, gpu_name)

    # Strictly read baseline alpha from saved baseline VAL JSON of the exact same seed (P0-4)
    base_json_p = os.path.join(paths.reports_dir, f"{ds_name}_results_val.json")
    base_alpha = _load_strict_baseline_alpha_val(base_json_p, expected_seed=seed)

    print(
        f"\n🔬 [Stage-2 Ablation] Đánh giá đối chứng A, B, C (baseline, alpha={base_alpha:.1f}) "
        f"trên {ds_name} VAL (seed={seed}, N={len(val_gt)})..."
    )
    p1n_coco, p1n_top1, lat_eval_1n = infer_one_stage(
        best_1s_n, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    p1s_coco, p1s_top1, lat_eval_1s = infer_one_stage(
        best_1s_s, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    s2_base_cache, lat_eval_c = infer_two_stage_raw_cache(
        best_s1, base_s2_cls, val_gt, num_classes,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=cfg["pad_ratio"],
        s1_conf=cfg["eval_conf_thr"], s1_iou=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], alpha=base_alpha, include_decode_in_timing=True, device=dev,
    )
    pc_base_coco, pc_base_top1 = decode_two_stage_predictions(
        s2_base_cache, alpha=base_alpha, topk_per_box=cfg["topk_per_box"],
        score_thr=cfg["eval_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
    )

    _, _, lat_op_1n = infer_one_stage(
        best_1s_n, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    _, _, lat_op_1s = infer_one_stage(
        best_1s_s, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    lat_op_c = benchmark_operating_latency_2stage(
        best_s1, base_s2_cls, val_gt, num_classes, alpha=base_alpha,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=cfg["pad_ratio"],
        op_conf=cfg["op_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], device=dev,
    )
    oracle_base = evaluate_oracle_gt_crops(
        s2_orig_root, "val", base_s2_cls, val_gt, cfg, device=dev, restrict_to_eval_gt=smoke_test
    )

    model_entries: Dict[str, Dict[str, Any]] = {
        "A": {
            "label": "A: 1-Stage YOLO12n",
            "coco": p1n_coco,
            "top1": p1n_top1,
            "eval_boxes": [len(p["boxes"]) for p in p1n_coco],
            "params": params_1s_n,
            "base_gf": gflops_1s_n,
            "pb_gf": 0.0,
            "lat_op": lat_op_1n,
            "lat_eval": lat_eval_1n,
            "oracle": None,
            "fusion_info": {"mode": "1stage_native"},
        },
        "B": {
            "label": "B: 1-Stage YOLO12s",
            "coco": p1s_coco,
            "top1": p1s_top1,
            "eval_boxes": [len(p["boxes"]) for p in p1s_coco],
            "params": params_1s_s,
            "base_gf": gflops_1s_s,
            "pb_gf": 0.0,
            "lat_op": lat_op_1s,
            "lat_eval": lat_eval_1s,
            "oracle": None,
            "fusion_info": {"mode": "1stage_native"},
        },
        "C": {
            "label": "C: 2-Stage Naive (pad=0.08, Resize)",
            "coco": pc_base_coco,
            "top1": pc_base_top1,
            "eval_boxes": [len(c["boxes"]) for c in s2_base_cache],
            "params": params_s1 + int(base_s2_ckpt["n_params"]),
            "base_gf": gflops_s1,
            "pb_gf": gflops_s2_base,
            "lat_op": lat_op_c,
            "lat_eval": lat_eval_c,
            "oracle": oracle_base,
            "fusion_info": {"mode": "alpha", "selected_mode": "alpha", "best_alpha_val": base_alpha},
        },
    }

    # Variant 1: H4a (`C_ctx`)
    ctx_manifests: Optional[Dict[str, str]] = None
    if "c_ctx" in req_variants:
        print(f"\n🚀 [H4a — C_ctx] Huấn luyện / Nạp Stage 2 Fair Context & Imbalance trên {ds_name}...")
        ckpt_ctx_p = os.path.join(exp_dir, "stage2_c_ctx_best.pt")
        loaded_ctx = (
            _try_load_completed_fair_stage2(
                save_path=ckpt_ctx_p,
                variant_tag="C_ctx",
                epochs=cfg["cls_epochs"],
                seed=seed,
                device=dev,
            )
            if resume
            else None
        )
        if loaded_ctx is not None:
            s2_ctx, ckpt_ctx, _ = loaded_ctx
            ctx_manifests = build_or_load_c_ctx_manifests(
                ds_root, pad_ratio=pad_ratio, splits=("val",), resume=resume
            )
        else:
            if forbid_training:
                raise RuntimeError(
                    f"forbid_training=True (seed={seed}): missing/incomplete C_ctx checkpoint {ckpt_ctx_p}."
                )
            ctx_manifests = build_or_load_c_ctx_manifests(
                ds_root, pad_ratio=pad_ratio, splits=("train", "val"), resume=resume
            )
            s2_ctx, ckpt_ctx, _ = train_fair_stage2_classifier(
                train_manifest=ctx_manifests["train"],
                val_manifest=ctx_manifests["val"],
                num_fg_classes=num_classes,
                has_background_class=False,
                save_path=ckpt_ctx_p,
                variant_tag="C_ctx",
                pad_ratio=pad_ratio,
                epochs=cfg["cls_epochs"],
                batch_size=cfg["cls_batch"],
                lr=cfg["cls_lr"],
                backbone=cfg["cls_backbone"],
                imgsz=cfg["cls_imgsz"],
                cb_beta=cb_beta,
                la_tau=la_tau,
                resume=resume,
                max_train_items=cfg["smoke_max_cls_train"],
                max_val_items=cfg["smoke_max_cls_val"],
                seed=seed,
                workers=cfg["workers"],
                device=dev,
                forbid_training=forbid_training,
            )
        gf_ctx = measure_model_gflops(s2_ctx, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"]))
        cache_ctx, lat_eval_ctx = infer_fair_two_stage_cache(
            best_s1, s2_ctx, val_gt, total_cls_dim=num_classes, num_fg_classes=num_classes,
            det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
            s1_conf=cfg["eval_conf_thr"], s1_iou=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
            cls_batch=cfg["cls_batch"], device=dev,
        )
        # Tune fusion strictly on VAL (`joint` vs `alpha_grid`)
        fusion_grid_ctx: Dict[str, float] = {}
        pc_j, _ = decode_fair_two_stage_predictions(
            cache_ctx, num_fg_classes=num_classes, fusion_mode="joint",
            topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        )
        map_j = compute_coco_map(val_gt, pc_j, num_classes)["mAP50"]
        fusion_grid_ctx["joint_sdet_x_pcls"] = round(map_j * 100, 3)
        best_mode_ctx, best_alpha_ctx, best_map_ctx = "joint", 0.5, map_j
        for a_cand in cfg["alpha_grid"]:
            pc_a, _ = decode_fair_two_stage_predictions(
                cache_ctx, num_fg_classes=num_classes, fusion_mode="alpha", alpha=a_cand,
                topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
                iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
            )
            m_a = compute_coco_map(val_gt, pc_a, num_classes)["mAP50"]
            fusion_grid_ctx[f"alpha_{a_cand:.1f}"] = round(m_a * 100, 3)
            if m_a > best_map_ctx:
                best_map_ctx, best_mode_ctx, best_alpha_ctx = m_a, "alpha", float(a_cand)

        pc_ctx_coco, pc_ctx_top1 = decode_fair_two_stage_predictions(
            cache_ctx, num_fg_classes=num_classes, fusion_mode=best_mode_ctx, alpha=best_alpha_ctx,
            topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        )
        lat_op_ctx = benchmark_fair_operating_latency_2stage(
            best_s1, s2_ctx, val_gt, num_fg_classes=num_classes,
            det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
            op_conf=cfg["op_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
            cls_batch=cfg["cls_batch"], device=dev,
        )
        oracle_ctx = evaluate_fair_oracle_gt(
            ctx_manifests["val"], s2_ctx, num_classes, val_gt, cfg,
            device=dev, restrict_to_eval_gt=smoke_test,
        )
        model_entries["C_ctx"] = {
            "label": "C_ctx: 2-Stage Fair (Letterbox, pad=0.25, CB+LA, EMA)",
            "coco": pc_ctx_coco,
            "top1": pc_ctx_top1,
            "eval_boxes": [len(c["boxes"]) for c in cache_ctx],
            "params": params_s1 + int(ckpt_ctx["n_params"]),
            "base_gf": gflops_s1,
            "pb_gf": gf_ctx,
            "lat_op": lat_op_ctx,
            "lat_eval": lat_eval_ctx,
            "oracle": oracle_ctx,
            "fusion_info": {
                "selected_mode": best_mode_ctx,
                "best_alpha_val": best_alpha_ctx,
                "val_map50_by_rule_%": fusion_grid_ctx,
            },
        }

    # Variant 2: H4b (`C2_bg`)
    if "c2_bg" in req_variants:
        ckpt_c2_p = os.path.join(exp_dir, "stage2_c2_bg_best.pt")
        # P0-4: Check completed `stage2_c2_bg_best.pt` BEFORE proposal mining to avoid redundant mining on seed=42
        loaded_c2 = (
            _try_load_completed_fair_stage2(
                save_path=ckpt_c2_p,
                variant_tag="C2_bg",
                epochs=cfg["cls_epochs"],
                seed=seed,
                device=dev,
            )
            if resume
            else None
        )
        if loaded_c2 is not None:
            s2_c2, ckpt_c2, _ = loaded_c2
            if ctx_manifests is None or "val" not in ctx_manifests:
                ctx_manifests = build_or_load_c_ctx_manifests(
                    ds_root, pad_ratio=pad_ratio, splits=("val",), resume=resume
                )
        else:
            if forbid_training:
                raise RuntimeError(
                    f"forbid_training=True (protected seed={seed}): missing or incomplete C2_bg "
                    f"checkpoint {ckpt_c2_p}; refusing to mine proposals or train."
                )
            print(
                f"\n🚀 [H4b — C2_bg] Trích xuất proposal Stage 1 (seed={seed}) & "
                f"Huấn luyện Stage 2 (C+1 BG) trên {ds_name}..."
            )
            if ctx_manifests is None or "val" not in ctx_manifests:
                ctx_manifests = build_or_load_c_ctx_manifests(
                    ds_root, pad_ratio=pad_ratio, splits=("train", "val"), resume=resume
                )
            c2_manifests = build_or_load_c2_bg_manifests(
                ds_root=ds_root,
                stage1_yolo=best_s1,
                num_fg_classes=num_classes,
                pad_ratio=pad_ratio,
                det_imgsz=cfg["det_imgsz"],
                splits=("train", "val"),
                resume=resume,
                smoke_test=smoke_test,
                seed=seed,
                stage1_ckpt_path=w_s1,
                audit_report_dir=paths.reports_dir,
                dataset_name=ds_name,
            )
            s2_c2, ckpt_c2, _ = train_fair_stage2_classifier(
                train_manifest=c2_manifests["train"],
                val_manifest=c2_manifests["val"],
                num_fg_classes=num_classes,
                has_background_class=True,
                save_path=ckpt_c2_p,
                variant_tag="C2_bg",
                pad_ratio=pad_ratio,
                epochs=cfg["cls_epochs"],
                batch_size=cfg["cls_batch"],
                lr=cfg["cls_lr"],
                backbone=cfg["cls_backbone"],
                imgsz=cfg["cls_imgsz"],
                cb_beta=cb_beta,
                la_tau=la_tau,
                resume=resume,
                max_train_items=cfg["smoke_max_cls_train"],
                max_val_items=cfg["smoke_max_cls_val"],
                seed=seed,
                workers=cfg["workers"],
                device=dev,
                forbid_training=forbid_training,
            )

        gf_c2 = measure_model_gflops(s2_c2, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"]))
        cache_c2, lat_eval_c2 = infer_fair_two_stage_cache(
            best_s1, s2_c2, val_gt, total_cls_dim=num_classes + 1, num_fg_classes=num_classes,
            det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
            s1_conf=cfg["eval_conf_thr"], s1_iou=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
            cls_batch=cfg["cls_batch"], device=dev,
        )
        # Benchmark `joint` s_det*(1-p_bg)*p_c side-by-side against alpha-power strictly on VAL
        fusion_grid_c2: Dict[str, float] = {}
        pc_c2_j, _ = decode_fair_two_stage_predictions(
            cache_c2, num_fg_classes=num_classes, fusion_mode="joint",
            topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        )
        map_c2_j = compute_coco_map(val_gt, pc_c2_j, num_classes)["mAP50"]
        fusion_grid_c2["joint_sdet_x_1mbg_x_pcls"] = round(map_c2_j * 100, 3)
        best_mode_c2, best_alpha_c2, best_map_c2 = "joint", 0.5, map_c2_j
        for a_cand in cfg["alpha_grid"]:
            pc_a, _ = decode_fair_two_stage_predictions(
                cache_c2, num_fg_classes=num_classes, fusion_mode="alpha", alpha=a_cand,
                topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
                iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
            )
            m_a = compute_coco_map(val_gt, pc_a, num_classes)["mAP50"]
            fusion_grid_c2[f"alpha_{a_cand:.1f}"] = round(m_a * 100, 3)
            if m_a > best_map_c2:
                best_map_c2, best_mode_c2, best_alpha_c2 = m_a, "alpha", float(a_cand)

        pc_c2_coco, pc_c2_top1 = decode_fair_two_stage_predictions(
            cache_c2, num_fg_classes=num_classes, fusion_mode=best_mode_c2, alpha=best_alpha_c2,
            topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        )
        lat_op_c2 = benchmark_fair_operating_latency_2stage(
            best_s1, s2_c2, val_gt, num_fg_classes=num_classes,
            det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
            op_conf=cfg["op_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
            cls_batch=cfg["cls_batch"], device=dev,
        )
        oracle_c2 = evaluate_fair_oracle_gt(
            ctx_manifests["val"], s2_c2, num_classes, val_gt, cfg,
            device=dev, restrict_to_eval_gt=smoke_test,
        )
        model_entries["C2_bg"] = {
            "label": "C2_bg: 2-Stage Fair + S1 Proposals + (C+1) Background",
            "coco": pc_c2_coco,
            "top1": pc_c2_top1,
            "eval_boxes": [len(c["boxes"]) for c in cache_c2],
            "params": params_s1 + int(ckpt_c2["n_params"]),
            "base_gf": gflops_s1,
            "pb_gf": gf_c2,
            "lat_op": lat_op_c2,
            "lat_eval": lat_eval_c2,
            "oracle": oracle_c2,
            "fusion_info": {
                "selected_mode": best_mode_c2,
                "best_alpha_val": best_alpha_c2,
                "val_map50_by_rule_%": fusion_grid_c2,
            },
        }

    # Sweep BestThr STRICTLY ON VAL and check STOP TRIGGER #6 grid boundaries (0.05 / 0.70)
    val_best_op_thrs: Dict[str, float] = {}
    stop6_warnings: List[str] = []
    for key, info in model_entries.items():
        b_info = find_best_operating_threshold(val_gt, info["top1"], num_classes, iou_thr=0.50)
        b_thr = round(float(b_info["best_thr"]), 4)
        val_best_op_thrs[key] = b_thr
        if not smoke_test:
            w_msg = check_best_thr_grid_boundary(ds_name, seed, key, b_thr)
            if w_msg:
                stop6_warnings.append(w_msg)

    if stop6_warnings and raise_on_boundary_thr:
        raise RuntimeError("\n".join(stop6_warnings))

    det_rows, boot_ci, pairwise_boot = _pack_ablation_detection_bundle(
        gt_records=val_gt,
        model_entries=model_entries,
        locked_best_op_thrs=val_best_op_thrs,
        num_classes=num_classes,
        cfg=cfg,
        dev_label=dev_label,
        seed=seed,
        boot_npz_path=boot_npz,
    )

    manifest_audit_p = os.path.join(
        paths.reports_dir, f"{ds_name}_c2_bg_manifest_audit_seed{int(seed)}.json"
    )
    c2_manifest_audit = None
    if os.path.exists(manifest_audit_p):
        with open(manifest_audit_p, "r", encoding="utf-8") as af:
            c2_manifest_audit = json.load(af)

    out_summary = {
        "schema_version": SCHEMA_VERSION,
        "ablation_suite": "priority2_stage2_fair_controls",
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "eval_split": eval_split,
        "eval_test": False,
        "eval_device": dev,
        "eval_gpu_name": gpu_name,
        "eval_device_label": dev_label,
        "dataset": ds_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "num_eval_images": len(val_gt),
        "variants_evaluated": req_variants,
        "best_op_thrs_val": val_best_op_thrs,
        "stop_trigger_6_warnings": stop6_warnings,
        "boot_replicates_npz": os.path.basename(boot_npz),
        "c2_bg_manifest_audit": c2_manifest_audit,
        "ablation_hyperparams": {
            "pad_ratio": pad_ratio,
            "letterbox": True,
            "hue_jitter": 0.0,
            "cb_beta": cb_beta,
            "la_tau": la_tau,
            "model_ema": True,
            "c2_pos_iou_thr": 0.50,
            "c2_bg_iou_thr": 0.20,
        },
        "detection_results": det_rows,
        "paired_bootstrap_map50": {
            "per_model_ci": boot_ci,
            "pairwise": pairwise_boot,
        },
    }
    atomic_write_json(out_json, out_summary)
    print(f"💾 Đã lưu báo cáo đối chứng Stage 2 ({ds_name}, seed={seed}) tại: {out_json}")
    return out_summary


# ------------------------------------------------------------------------------
# 7. LOCKED ONE-SHOT TEST EVALUATION PATH (`EVAL_TEST=True` & `--dry-run-val`)
# ------------------------------------------------------------------------------
def extract_locked_seed_cfg_from_val_json(
    val_ablation_json_path: str,
    runs_dir: Optional[str] = None,
    allow_boundary_best_thr: bool = False,
) -> Dict[str, Any]:
    """Extract locked `fusion_rule`, `alpha`, `BestThr`, and checkpoint SHA-256s from a VAL report JSON."""
    if not os.path.exists(val_ablation_json_path):
        raise FileNotFoundError(f"Missing VAL Stage-2 ablation report: {val_ablation_json_path}")
    with open(val_ablation_json_path, "r", encoding="utf-8") as f:
        val_obj = json.load(f)

    if val_obj.get("eval_split") != "val" or bool(val_obj.get("eval_test", False)):
        raise RuntimeError(
            f"Locked test config must come strictly from a VAL report (eval_split='val', eval_test=False), "
            f"got {val_ablation_json_path}."
        )
    ds_name = str(val_obj["dataset"])
    seed = int(val_obj["seed"])
    smoke_test = bool(val_obj.get("smoke_test", False))

    by_key = {r["key"]: r for r in val_obj.get("detection_results", [])}
    required_keys = ("A", "B", "C", "C2_bg")
    missing_keys = [k for k in required_keys if k not in by_key]
    if missing_keys:
        raise RuntimeError(
            f"VAL report {val_ablation_json_path} is missing required locked models: {missing_keys}"
        )

    c_fi = by_key["C"].get("fusion_info") or {}
    if "best_alpha_val" not in c_fi or c_fi["best_alpha_val"] is None:
        raise RuntimeError(f"Missing C best_alpha_val in {val_ablation_json_path}")
    c_naive_alpha_val = float(c_fi["best_alpha_val"])

    c2_fi = by_key["C2_bg"].get("fusion_info") or {}
    c2_mode = c2_fi.get("selected_mode")
    if c2_mode not in ("joint", "alpha"):
        raise RuntimeError(
            f"Invalid C2_bg selected_mode={c2_mode!r} in {val_ablation_json_path}"
        )
    c2_alpha = float(c2_fi.get("best_alpha_val", 0.5))

    best_op_thrs_val: Dict[str, float] = {}
    boundary_hits: List[str] = []
    for k in required_keys:
        if "best_op_thr_val" not in by_key[k] or by_key[k]["best_op_thr_val"] is None:
            raise RuntimeError(f"Missing best_op_thr_val for {k} in {val_ablation_json_path}")
        thr = round(float(by_key[k]["best_op_thr_val"]), 4)
        best_op_thrs_val[k] = thr
        if not smoke_test and (
            abs(thr - BEST_THR_GRID_MIN) < 1e-6 or abs(thr - BEST_THR_GRID_MAX) < 1e-6
        ):
            boundary_hits.append(f"{ds_name}/seed_{seed}/{k}: BestThr={thr:.4f}")

    if boundary_hits and not allow_boundary_best_thr:
        raise RuntimeError(
            "STOP TRIGGER #6: Cannot lock config for TEST because BestThr hit grid boundary "
            f"[{BEST_THR_GRID_MIN:.2f}, {BEST_THR_GRID_MAX:.2f}]: {boundary_hits}. "
            "Consult user first!"
        )

    checkpoints: Dict[str, Dict[str, Any]] = {}
    if runs_dir is not None:
        exp_dir = os.path.join(runs_dir, ds_name)
        ckpt_rel_map = {
            "A_1stage_yolo12n": os.path.join("1stage_yolo12n", "weights", "best.pt"),
            "B_1stage_yolo12s": os.path.join("1stage_yolo12s", "weights", "best.pt"),
            "Stage1_1class_yolo12n": os.path.join("stage1_1class_yolo12n", "weights", "best.pt"),
            "C_stage2_cls": "stage2_cls_best.pt",
            "C2_bg_stage2": "stage2_c2_bg_best.pt",
            "W_whole_image_cls": "whole_image_cls_best.pt",
        }
        for tag, rel_p in ckpt_rel_map.items():
            full_p = os.path.join(exp_dir, rel_p)
            if tag == "W_whole_image_cls" and not os.path.exists(full_p):
                continue
            if not os.path.isfile(full_p):
                raise FileNotFoundError(
                    f"Missing checkpoint {full_p} when locking config for {ds_name} seed={seed}."
                )
            checkpoints[tag] = {
                "path": os.path.abspath(full_p),
                "sha256": compute_sha256(full_p),
                "size_bytes": int(os.path.getsize(full_p)),
            }

    return {
        "dataset": ds_name,
        "seed": seed,
        "smoke_test": smoke_test,
        "source_val_report": os.path.abspath(val_ablation_json_path),
        "source_val_report_sha256": compute_sha256(val_ablation_json_path),
        "c_naive_alpha_val": c_naive_alpha_val,
        "c2_bg_fusion_mode_val": c2_mode,
        "c2_bg_alpha_val": c2_alpha,
        "best_op_thrs_val": best_op_thrs_val,
        "checkpoints": checkpoints,
    }


def evaluate_stage2_locked_test_for_dataset(
    ds_name: str,
    locked_seed_cfg: Dict[str, Any],
    pad_ratio: float = 0.25,
    smoke_test: bool = False,
    eval_test: bool = False,
    dry_run_val: bool = False,
    resume: bool = True,
    recompute_eval: bool = False,
    seed: int = 42,
    paths: Optional[WorkspacePaths] = None,
    cfg: Optional[Dict[str, Any]] = None,
    duplicates_csv: Optional[str] = None,
    device: Optional[str] = None,
    verify_against_val_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate locked `{A, B, C, C2_bg, E}` on `TEST` (Official + Clean) or `--dry-run-val` (`split='val'`).

    P0-3 zero-leakage invariants:
    - Uses ONLY pre-locked `c_naive_alpha_val`, `c2_bg_fusion_mode_val`, `c2_bg_alpha_val`, and
      `best_op_thrs_val` from `locked_seed_cfg` (tuned on VAL).
    - NEVER sweeps `alpha` or operating thresholds, and NEVER mines Stage-1 proposals.
    - When `eval_test=True`, automatically evaluates BOTH Official Test and Clean Test (asserting
      exact `236 -> 226` (-10 SHA-256 duplicates) on full `PlantDoc`).
    - When `dry_run_val=True` (`eval_test=False`), executes the exact same locked code path on
      `split='val'` and optionally verifies `<= 1e-6` parity against `verify_against_val_json`.
    """
    if dry_run_val:
        assert not eval_test, "dry_run_val=True requires eval_test=False (must NEVER touch TEST)!"
        target_split = "val"
        out_suffix = "dryrun_val"
    elif eval_test:
        target_split = "test"
        out_suffix = "test"
    else:
        raise ValueError(
            "evaluate_stage2_locked_test_for_dataset requires either dry_run_val=True (with eval_test=False) "
            "or eval_test=True."
        )

    from ultralytics import YOLO

    if int(locked_seed_cfg.get("seed", -1)) != int(seed) or locked_seed_cfg.get("dataset") != ds_name:
        raise RuntimeError(
            f"locked_seed_cfg mismatch: expected ({ds_name}, seed={seed}), "
            f"got ({locked_seed_cfg.get('dataset')}, seed={locked_seed_cfg.get('seed')})."
        )

    c_alpha = float(locked_seed_cfg["c_naive_alpha_val"])
    c2_mode = str(locked_seed_cfg["c2_bg_fusion_mode_val"])
    c2_alpha = float(locked_seed_cfg["c2_bg_alpha_val"])
    locked_thrs = {k: float(locked_seed_cfg["best_op_thrs_val"][k]) for k in ("A", "B", "C", "C2_bg")}

    dev = device or get_device()
    set_seed(seed)
    paths = paths or build_workspace_paths(smoke_test=smoke_test)
    cfg = cfg or build_default_cfg(smoke_test=smoke_test, seed=seed)
    dup_csv = duplicates_csv or paths.duplicates_csv

    out_json = os.path.join(paths.reports_dir, f"{ds_name}_stage2_ablation_{out_suffix}.json")
    boot_npz = os.path.join(
        paths.reports_dir, f"{ds_name}_stage2_boot_replicates_{out_suffix}.npz"
    )
    clean_boot_npz = os.path.join(
        paths.reports_dir, f"{ds_name}_stage2_boot_replicates_{out_suffix}_clean.npz"
    )

    if resume and not recompute_eval and os.path.exists(out_json) and not dry_run_val:
        with open(out_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
        has_clean = (target_split != "test") or ("clean_test_evaluation" in cached)
        if (
            cached.get("smoke_test") == bool(smoke_test)
            and int(cached.get("seed", -1)) == int(seed)
            and cached.get("eval_split") == target_split
            and has_clean
            and os.path.exists(boot_npz)
        ):
            print(f"⏭️ [Resume] Đã có báo cáo locked {out_suffix.upper()} cho {ds_name} (seed={seed}).")
            return cached

    ds_root = os.path.join(paths.datasets_dir, ds_name)
    mc_root = os.path.join(ds_root, "multiclass")
    s2_orig_root = os.path.join(ds_root, "stage2_crops")
    exp_dir = os.path.join(paths.runs_dir, ds_name)

    w_1n = os.path.join(exp_dir, "1stage_yolo12n", "weights", "best.pt")
    w_1s = os.path.join(exp_dir, "1stage_yolo12s", "weights", "best.pt")
    w_s1 = os.path.join(exp_dir, "stage1_1class_yolo12n", "weights", "best.pt")
    w_s2_base = os.path.join(exp_dir, "stage2_cls_best.pt")
    w_s2_c2 = os.path.join(exp_dir, "stage2_c2_bg_best.pt")
    ckpt_check_map = {
        "A_1stage_yolo12n": w_1n,
        "B_1stage_yolo12s": w_1s,
        "Stage1_1class_yolo12n": w_s1,
        "C_stage2_cls": w_s2_base,
        "C2_bg_stage2": w_s2_c2,
    }
    expected_ckpts = locked_seed_cfg.get("checkpoints") or {}
    for tag, fp in ckpt_check_map.items():
        if not os.path.isfile(fp):
            raise FileNotFoundError(f"Missing locked checkpoint {fp} for {ds_name} seed={seed}")
        if tag in expected_ckpts:
            actual_sha = compute_sha256(fp)
            exp_sha = expected_ckpts[tag]["sha256"]
            if actual_sha != exp_sha:
                raise RuntimeError(
                    f"Locked checkpoint SHA-256 mismatch for {tag} ({fp}): "
                    f"expected={exp_sha}, actual={actual_sha}."
                )

    with open(os.path.join(ds_root, "dataset_summary.json"), "r", encoding="utf-8") as f:
        ds_summary = json.load(f)
    class_names = ds_summary["class_names"]
    num_classes = len(class_names)

    gt_rng_seed = seed if target_split == "val" else (seed + 1)
    eval_gt = load_gt_records(
        mc_root, target_split, max_imgs=cfg["smoke_max_eval_imgs"], seed=gt_rng_seed
    )

    best_1s_n = YOLO(w_1n)
    best_1s_s = YOLO(w_1s)
    best_s1 = YOLO(w_s1)
    base_s2_cls, base_s2_ckpt = load_classifier(w_s2_base, device=dev)
    s2_c2, ckpt_c2 = load_classifier(w_s2_c2, device=dev)
    if base_s2_ckpt.get("seed") is not None and int(base_s2_ckpt["seed"]) != int(seed):
        raise RuntimeError(f"Seed mismatch in {w_s2_base}")
    if ckpt_c2.get("seed") is not None and int(ckpt_c2["seed"]) != int(seed):
        raise RuntimeError(f"Seed mismatch in {w_s2_c2}")

    params_1s_n = count_parameters(best_1s_n.model)
    params_1s_s = count_parameters(best_1s_s.model)
    params_s1 = count_parameters(best_s1.model)
    gflops_1s_n = measure_model_gflops(best_1s_n.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gflops_1s_s = measure_model_gflops(best_1s_s.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gflops_s1 = measure_model_gflops(best_s1.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gflops_s2_base = measure_model_gflops(base_s2_cls, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"]))
    gf_c2 = measure_model_gflops(s2_c2, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"]))

    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    dev_label = format_eval_device_label(dev, gpu_name)

    p1n_coco, p1n_top1, lat_eval_1n = infer_one_stage(
        best_1s_n, eval_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    p1s_coco, p1s_top1, lat_eval_1s = infer_one_stage(
        best_1s_s, eval_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    s2_base_cache, lat_eval_c = infer_two_stage_raw_cache(
        best_s1, base_s2_cls, eval_gt, num_classes,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=cfg["pad_ratio"],
        s1_conf=cfg["eval_conf_thr"], s1_iou=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], alpha=c_alpha, include_decode_in_timing=True, device=dev,
    )
    pc_base_coco, pc_base_top1 = decode_two_stage_predictions(
        s2_base_cache, alpha=c_alpha, topk_per_box=cfg["topk_per_box"],
        score_thr=cfg["eval_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
    )
    cache_c2, lat_eval_c2 = infer_fair_two_stage_cache(
        best_s1, s2_c2, eval_gt, total_cls_dim=num_classes + 1, num_fg_classes=num_classes,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
        s1_conf=cfg["eval_conf_thr"], s1_iou=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], device=dev,
    )
    pc_c2_coco, pc_c2_top1 = decode_fair_two_stage_predictions(
        cache_c2, num_fg_classes=num_classes, fusion_mode=c2_mode, alpha=c2_alpha,
        topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
    )

    _, _, lat_op_1n = infer_one_stage(
        best_1s_n, eval_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    _, _, lat_op_1s = infer_one_stage(
        best_1s_s, eval_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    lat_op_c = benchmark_operating_latency_2stage(
        best_s1, base_s2_cls, eval_gt, num_classes, alpha=c_alpha,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=cfg["pad_ratio"],
        op_conf=cfg["op_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], device=dev,
    )
    lat_op_c2 = benchmark_fair_operating_latency_2stage(
        best_s1, s2_c2, eval_gt, num_fg_classes=num_classes,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
        op_conf=cfg["op_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], device=dev,
    )

    gt_pad_manifest = build_or_load_c_ctx_manifests(
        ds_root, pad_ratio=pad_ratio, splits=(target_split,), resume=resume
    )[target_split]
    oracle_base = evaluate_oracle_gt_crops(
        s2_orig_root, target_split, base_s2_cls, eval_gt, cfg, device=dev, restrict_to_eval_gt=smoke_test
    )
    oracle_c2 = evaluate_fair_oracle_gt(
        gt_pad_manifest, s2_c2, num_classes, eval_gt, cfg, device=dev, restrict_to_eval_gt=smoke_test
    )

    def _make_entries(
        sub_p1n_c, sub_p1n_t,
        sub_p1s_c, sub_p1s_t,
        sub_s2_cache, sub_pc_c, sub_pc_t,
        sub_c2_cache, sub_pc2_c, sub_pc2_t,
        sub_orc_base, sub_orc_c2,
    ) -> Dict[str, Dict[str, Any]]:
        return {
            "A": {
                "label": "A: 1-Stage YOLO12n",
                "coco": sub_p1n_c,
                "top1": sub_p1n_t,
                "eval_boxes": [len(p["boxes"]) for p in sub_p1n_c],
                "params": params_1s_n,
                "base_gf": gflops_1s_n,
                "pb_gf": 0.0,
                "lat_op": lat_op_1n,
                "lat_eval": lat_eval_1n,
                "oracle": None,
                "fusion_info": {"mode": "1stage_native"},
            },
            "B": {
                "label": "B: 1-Stage YOLO12s",
                "coco": sub_p1s_c,
                "top1": sub_p1s_t,
                "eval_boxes": [len(p["boxes"]) for p in sub_p1s_c],
                "params": params_1s_s,
                "base_gf": gflops_1s_s,
                "pb_gf": 0.0,
                "lat_op": lat_op_1s,
                "lat_eval": lat_eval_1s,
                "oracle": None,
                "fusion_info": {"mode": "1stage_native"},
            },
            "C": {
                "label": "C: 2-Stage Naive (pad=0.08, Resize)",
                "coco": sub_pc_c,
                "top1": sub_pc_t,
                "eval_boxes": [len(c["boxes"]) for c in sub_s2_cache],
                "params": params_s1 + int(base_s2_ckpt["n_params"]),
                "base_gf": gflops_s1,
                "pb_gf": gflops_s2_base,
                "lat_op": lat_op_c,
                "lat_eval": lat_eval_c,
                "oracle": sub_orc_base,
                "fusion_info": {"mode": "alpha", "selected_mode": "alpha", "best_alpha_val": c_alpha, "locked_from_val": True},
            },
            "C2_bg": {
                "label": "C2_bg: 2-Stage Fair + S1 Proposals + (C+1) Background",
                "coco": sub_pc2_c,
                "top1": sub_pc2_t,
                "eval_boxes": [len(c["boxes"]) for c in sub_c2_cache],
                "params": params_s1 + int(ckpt_c2["n_params"]),
                "base_gf": gflops_s1,
                "pb_gf": gf_c2,
                "lat_op": lat_op_c2,
                "lat_eval": lat_eval_c2,
                "oracle": sub_orc_c2,
                "fusion_info": {"selected_mode": c2_mode, "best_alpha_val": c2_alpha, "locked_from_val": True},
            },
        }

    official_entries = _make_entries(
        p1n_coco, p1n_top1, p1s_coco, p1s_top1,
        s2_base_cache, pc_base_coco, pc_base_top1,
        cache_c2, pc_c2_coco, pc_c2_top1,
        oracle_base, oracle_c2,
    )
    det_rows, boot_ci, pairwise_boot = _pack_ablation_detection_bundle(
        gt_records=eval_gt,
        model_entries=official_entries,
        locked_best_op_thrs=locked_thrs,
        num_classes=num_classes,
        cfg=cfg,
        dev_label=dev_label,
        seed=seed,
        boot_npz_path=boot_npz,
    )

    clean_test_eval: Optional[Dict[str, Any]] = None
    if target_split == "test":
        clean_gt, excluded_gt, clean_meta = filter_clean_test_records(eval_gt, dup_csv, ds_name)
        if ds_name == "PlantDoc" and not smoke_test:
            assert len(eval_gt) == 236 and clean_meta["excluded_count"] == 10 and len(clean_gt) == 226, (
                f"PlantDoc Clean Test filter integrity failed: expected 236 -> 226 (-10 SHA-256 duplicates), "
                f"got official={len(eval_gt)}, excluded={clean_meta['excluded_count']}, clean={len(clean_gt)}!"
            )
        elif ds_name in ("TomatoVillage", "CoffeeLeafCO") and not smoke_test:
            assert clean_meta["excluded_count"] == 0, (
                f"Expected 0 SHA-256 duplicates on {ds_name}, got {clean_meta['excluded_count']}!"
            )

        if len(excluded_gt) == 0:
            clean_test_eval = {
                **clean_meta,
                "identical_to_official": True,
            }
        else:
            keep_ids = {r["image_id"] for r in clean_gt}
            filt = lambda arr: [it for it in arr if it["image_id"] in keep_ids]
            clean_orc_base = evaluate_oracle_gt_crops(
                s2_orig_root, target_split, base_s2_cls, clean_gt, cfg, device=dev, restrict_to_eval_gt=True
            )
            clean_orc_c2 = evaluate_fair_oracle_gt(
                gt_pad_manifest, s2_c2, num_classes, clean_gt, cfg, device=dev, restrict_to_eval_gt=True
            )
            clean_entries = _make_entries(
                filt(p1n_coco), filt(p1n_top1),
                filt(p1s_coco), filt(p1s_top1),
                filt(s2_base_cache), filt(pc_base_coco), filt(pc_base_top1),
                filt(cache_c2), filt(pc_c2_coco), filt(pc_c2_top1),
                clean_orc_base, clean_orc_c2,
            )
            clean_det_rows, clean_boot_ci, clean_pairwise_boot = _pack_ablation_detection_bundle(
                gt_records=clean_gt,
                model_entries=clean_entries,
                locked_best_op_thrs=locked_thrs,
                num_classes=num_classes,
                cfg=cfg,
                dev_label=dev_label,
                seed=seed,
                boot_npz_path=clean_boot_npz,
            )
            clean_test_eval = {
                **clean_meta,
                "identical_to_official": False,
                "boot_replicates_npz": os.path.basename(clean_boot_npz),
                "detection_results": clean_det_rows,
                "paired_bootstrap_map50": {
                    "per_model_ci": clean_boot_ci,
                    "pairwise": clean_pairwise_boot,
                },
            }

    out_summary: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "ablation_suite": "priority3_locked_c2_bg_evaluation",
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "eval_split": target_split,
        "eval_test": bool(eval_test),
        "dry_run_val": bool(dry_run_val),
        "eval_device": dev,
        "eval_gpu_name": gpu_name,
        "eval_device_label": dev_label,
        "dataset": ds_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "num_eval_images": len(eval_gt),
        "variants_evaluated": ["c2_bg"],
        "locked_from_val": {
            "c_naive_alpha_val": c_alpha,
            "c2_bg_fusion_mode_val": c2_mode,
            "c2_bg_alpha_val": c2_alpha,
            "best_op_thrs_val": locked_thrs,
            "source_val_report": locked_seed_cfg.get("source_val_report"),
            "source_val_report_sha256": locked_seed_cfg.get("source_val_report_sha256"),
        },
        "boot_replicates_npz": os.path.basename(boot_npz),
        "detection_results": det_rows,
        "paired_bootstrap_map50": {
            "per_model_ci": boot_ci,
            "pairwise": pairwise_boot,
        },
    }
    if clean_test_eval is not None:
        out_summary["clean_test_evaluation"] = clean_test_eval

    if dry_run_val and verify_against_val_json:
        with open(verify_against_val_json, "r", encoding="utf-8") as vf:
            ref_val = json.load(vf)
        ref_by_key = {r["key"]: r for r in ref_val["detection_results"]}
        parity_metrics = (
            "mAP50",
            "box_weighted_mAP50",
            "mAP50_95",
            "agnostic_AP50",
            "loc_recall@50",
            "matched_macro_f1",
            "e2e_f1",
            "e2e_f1_best_thr",
        )
        for row in det_rows:
            k = row["key"]
            assert k in ref_by_key, f"Missing {k} in reference VAL JSON {verify_against_val_json}"
            for mk in parity_metrics:
                diff = abs(float(row[mk]) - float(ref_by_key[k][mk]))
                assert diff <= 1e-6, (
                    f"Dry-run VAL parity check failed on {ds_name} seed={seed} model={k} metric={mk}: "
                    f"dry_run={row[mk]} vs val={ref_by_key[k][mk]} (diff={diff})"
                )
        out_summary["dry_run_val_parity_verified"] = True
        print(f"   ✅ [Dry-Run VAL Parity] Khớp 100% (<=1e-6) với {verify_against_val_json}!")

    atomic_write_json(out_json, out_summary)
    print(f"💾 Đã lưu báo cáo locked {out_suffix.upper()} ({ds_name}, seed={seed}) tại: {out_json}")
    return out_summary


def generate_stage2_ablation_summary_tables(
    reports_dir: str,
    eval_split: str = "val",
) -> Dict[str, pd.DataFrame]:
    """Export side-by-side E2E & Paired Bootstrap CSV summaries across all Stage-2 ablation JSONs."""
    files = sorted(glob.glob(os.path.join(reports_dir, f"*_stage2_ablation_{eval_split}.json")))
    e2e_rows: List[Dict[str, Any]] = []
    boot_rows: List[Dict[str, Any]] = []

    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            obj = json.load(f)
        ds = obj["dataset"]
        for r in obj["detection_results"]:
            oc = r.get("oracle_gt_crop_cls") or {}
            neg_fp = r.get("neg_fp_per_img")
            neg_far = r.get("neg_false_alarm_rate")
            neg_far_best = r.get("neg_false_alarm_rate_best_thr")
            s1_lr = r.get("s1_loc_recall@50")
            s1_mf1 = r.get("s1_matched_macro_f1")
            e2e_rows.append(
                {
                    "Dataset": ds,
                    "eval_device": r.get("eval_device"),
                    "Variant": r["key"],
                    "Model": r["model"],
                    "Params (M)": r["params_M"],
                    "GFLOPs (Op)": r["gflops_op_mean"],
                    "Lat Op (ms)": r["latency_op_ms"],
                    "mAP@50 (%)": round(r["mAP50"] * 100, 2),
                    "Box_Weighted_mAP@50 (%)": round(r["box_weighted_mAP50"] * 100, 2),
                    "mAP@50 95%CI": f"[{r['map50_ci95_low']*100:.1f}, {r['map50_ci95_high']*100:.1f}]",
                    "mAP@50:95 (%)": round(r["mAP50_95"] * 100, 2),
                    "S1 Loc.Rec@50 (%)": round(s1_lr * 100, 2) if s1_lr is not None else None,
                    "Loc.Rec@50 (%)": round(r["loc_recall@50"] * 100, 2),
                    "S1 Matched Macro-F1 (%)": round(s1_mf1 * 100, 2) if s1_mf1 is not None else None,
                    "Matched Macro-F1 (%)": round(r["matched_macro_f1"] * 100, 2),
                    "Oracle GT Acc (%)": (
                        round(oc["top1_acc"] * 100, 2) if "top1_acc" in oc else None
                    ),
                    "Oracle GT Macro-F1 (%)": (
                        round(oc["macro_f1"] * 100, 2) if "macro_f1" in oc else None
                    ),
                    "E2E F1 (%)": round(r["e2e_f1"] * 100, 2),
                    "Best Op Thr": r.get("best_op_thr_val"),
                    "E2E F1@BestThr (%)": round(r["e2e_f1_best_thr"] * 100, 2),
                    "Neg_FP_per_Img": round(neg_fp, 4) if neg_fp is not None else None,
                    "Neg_False_Alarm_Rate (%)": (
                        round(neg_far * 100, 2) if neg_far is not None else None
                    ),
                    "Neg_FAR@BestThr (%)": (
                        round(neg_far_best * 100, 2) if neg_far_best is not None else None
                    ),
                    "Fusion_Rule_Val": r.get("fusion_info", {}).get("selected_mode"),
                }
            )
        pw = obj.get("paired_bootstrap_map50", {}).get("pairwise", {})
        for _, b in pw.items():
            boot_rows.append(
                {
                    "Dataset": ds,
                    "Comparison": b.get("description", f"{b['model_b']} vs {b['model_a']}"),
                    "N_Imgs": b["n_images"],
                    "B_Replicates": b["n_boot"],
                    "Delta mAP@50 (pp)": round(b["delta_obs"] * 100, 2),
                    "95% CI (pp)": f"[{b['ci95_low']*100:+.2f}, {b['ci95_high']*100:+.2f}]",
                    "Bootstrap p-val (2-sided)": f"{b['p_value']:.4g}",
                    "P(LHS > RHS)": f"{b['prob_b_better']*100:.2f}%",
                }
            )

    df_e2e = pd.DataFrame(e2e_rows)
    df_boot = pd.DataFrame(boot_rows)
    if len(df_e2e) > 0:
        p_e2e = os.path.join(reports_dir, f"summary_stage2_ablation_e2e_{eval_split}.csv")
        df_e2e.to_csv(p_e2e, index=False)
        print("\n📊 BẢNG TỔNG HỢP ĐỐI CHỨNG STAGE 2 (A vs B vs C vs C_ctx vs C2_bg):")
        print(df_e2e.to_string(index=False))
    if len(df_boot) > 0:
        p_boot = os.path.join(reports_dir, f"summary_stage2_ablation_bootstrap_{eval_split}.csv")
        df_boot.to_csv(p_boot, index=False)
        print("\n🔬 KIỂM ĐỊNH PAIRED BOOTSTRAP mAP@50 CHO CÁC BIẾN THỂ ĐỐI CHỨNG STAGE 2:")
        print(df_boot.to_string(index=False))
    return {"df_e2e": df_e2e, "df_boot": df_boot}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Priority-1 T4 baseline eval sync, Priority-2 Stage-2 ablations & Dry-Run VAL test-path verification."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["PlantDoc", "TomatoVillage", "CoffeeLeafCO"],
        help="Datasets to process.",
    )
    parser.add_argument(
        "--sync-baseline-eval",
        action="store_true",
        help="Run eval-only on saved baseline checkpoints to sync T4 latency & Priority-1 metrics.",
    )
    parser.add_argument(
        "--variants",
        nargs="*",
        default=["c_ctx", "c2_bg"],
        help="Stage-2 variants to run: c_ctx (H4a), c2_bg (H4b). Empty list skips Priority-2 training.",
    )
    parser.add_argument(
        "--force-c-ctx-coffee",
        action="store_true",
        help="Also run C_ctx on CoffeeLeafCO (by default skipped because Matched F1=99.64% is saturated).",
    )
    parser.add_argument("--pad-ratio", type=float, default=0.25)
    parser.add_argument("--cb-beta", type=float, default=0.999)
    parser.add_argument("--la-tau", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--recompute-eval", action="store_true")
    parser.add_argument(
        "--forbid-training",
        action="store_true",
        help="Refuse to train or overwrite any checkpoint (enforced automatically for seed=42).",
    )
    parser.add_argument(
        "--dry-run-val",
        action="store_true",
        help="Execute the locked test evaluation code path forced onto split='val' (EVAL_TEST=False) and verify 100% parity.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.sync_baseline_eval:
        sync_baseline_eval_on_current_device(
            datasets=args.datasets,
            smoke_test=args.smoke_test,
            eval_test=False,
            seed=args.seed,
        )

    paths_main = build_workspace_paths(smoke_test=args.smoke_test)
    cfg_main = build_default_cfg(smoke_test=args.smoke_test, seed=args.seed)
    if args.dry_run_val:
        prepare_all_benchmarks(
            paths_main.datasets_dir, paths_main.raw_dir, seed=DATASET_SPLIT_SEED, resume=True
        )
        for ds in args.datasets:
            val_json_p = os.path.join(paths_main.reports_dir, f"{ds}_stage2_ablation_val.json")
            locked_cfg = extract_locked_seed_cfg_from_val_json(
                val_json_p, runs_dir=paths_main.runs_dir
            )
            evaluate_stage2_locked_test_for_dataset(
                ds_name=ds,
                locked_seed_cfg=locked_cfg,
                pad_ratio=args.pad_ratio,
                smoke_test=args.smoke_test,
                eval_test=False,
                dry_run_val=True,
                resume=not args.no_resume,
                recompute_eval=True,
                seed=args.seed,
                paths=paths_main,
                cfg=cfg_main,
                verify_against_val_json=val_json_p,
            )
    else:
        req_vars = [v.lower() for v in (args.variants or [])]
        if req_vars:
            prepare_all_benchmarks(
                paths_main.datasets_dir, paths_main.raw_dir, seed=DATASET_SPLIT_SEED, resume=True
            )
            eff_forbid = bool(args.forbid_training or (args.seed == 42 and not args.smoke_test))
            for ds in args.datasets:
                ds_vars = list(req_vars)
                if ds == "CoffeeLeafCO" and "c_ctx" in ds_vars and not args.force_c_ctx_coffee:
                    ds_vars = [v for v in ds_vars if v != "c_ctx"]
                    print(
                        "ℹ️ [CoffeeLeafCO] Bỏ qua C_ctx theo khuyến nghị reviewer-2 (Matched F1=99.64% đã chạm trần); "
                        "chỉ chạy C2_bg để kiểm chứng khử báo động giả trên 157 ảnh lá khỏe nền âm."
                    )
                if not ds_vars:
                    continue
                run_stage2_ablation_for_dataset(
                    ds_name=ds,
                    variants=ds_vars,
                    pad_ratio=args.pad_ratio,
                    cb_beta=args.cb_beta,
                    la_tau=args.la_tau,
                    smoke_test=args.smoke_test,
                    eval_test=False,
                    resume=not args.no_resume,
                    recompute_eval=args.recompute_eval,
                    seed=args.seed,
                    paths=paths_main,
                    cfg=cfg_main,
                    forbid_training=eff_forbid,
                )
            generate_stage2_ablation_summary_tables(paths_main.reports_dir, eval_split="val")
