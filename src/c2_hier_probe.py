"""Standalone Go/No-Go Probe for `H6: C2_hier` (Hierarchical Species-Guided 2-Stage, 100% Base Models).

Design & isolation invariants:
- Strictly standalone from `src/multi_seed.py` (Article 1 pipeline remains 100% untouched).
- 100% unmodified base architectures (`YOLO12n` Stage 1 + `EfficientNet-B0` Stage 2 — ZERO CBAM or custom layers).
- Fair training data parity: uses the EXACT standardized `PlantDoc` `train/val` split (`1990 / 352`, NO 3x offline duplication)
  by generating species-level labels (`27 disease classes -> 13 plant species`) under `datasets/PlantDoc_species/`.
- Zero-Retrain Stage 2: reuses `full_run/runs/PlantDoc/stage2_c2_bg_best.pt` read-only after verifying all 17
  `PlantDoc` `seed=42` checkpoint SHA-256 hashes against `seed42_checkpoints_sha256.json` (before AND after run).
- Saves Stage-1 species checkpoint separately under `runs/PlantDoc/stage1_species_yolo12n/` and probe reports
  under `reports/PlantDoc_c2_hier_probe_val.json` and `reports/summary_c2_hier_probe_val.csv` (`EVAL_TEST = False`).
"""

import argparse
from collections import Counter, defaultdict
import json
import os
import shutil
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torchvision.ops import box_iou, nms as tv_nms
import yaml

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
    compute_split_fingerprints,
    is_dataset_ready,
    load_gt_records,
    prepare_all_benchmarks,
)
from .error_analysis import _extract_species_prefix, collect_error_cases
from .eval import (
    compute_coco_map,
    compute_macro_f1_on_gt_classes,
    evaluate_error_decomposition,
    find_best_operating_threshold,
    format_eval_device_label,
    infer_one_stage,
    paired_image_bootstrap_map50,
)
from .model import count_parameters, load_classifier, measure_model_gflops
from .multi_seed import verify_seed_checkpoints_sha256
from .stage2_ablation import (
    _classify_fair_crops_batched,
    benchmark_fair_operating_latency_2stage,
    build_or_load_c_ctx_manifests,
    decode_fair_two_stage_predictions,
    get_fair_stage2_transforms,
    infer_fair_two_stage_cache,
)
from .train import train_or_resume_yolo

SOFT_GAMMA_GRID: Tuple[float, ...] = (0.25, 0.5, 1.0, 1.5)
GO_NO_GO_MAP50_THRESHOLD: float = 0.540
GO_NO_GO_P_VALUE_THRESHOLD: float = 0.05
GO_NO_GO_REL_CROSS_SPECIES_REDUCTION_MIN: float = 0.25
RUN0012_PLANTDOC_C2_BG_VAL_MAP50: float = 0.49217949322211263
RUN0012_PLANTDOC_VAL_MAP50_TOL: float = 1e-3

# Explicit, verified mapping for all 27 active PlantDoc classes -> 13 botanical plant species
EXPLICIT_PLANTDOC_27_TO_SPECIES: Dict[str, str] = {
    "Apple_Scab_Leaf": "apple",
    "Apple_leaf": "apple",
    "Apple_rust_leaf": "apple",
    "Bell_pepper_leaf": "bell_pepper",
    "Bell_pepper_leaf_spot": "bell_pepper",
    "Blueberry_leaf": "blueberry",
    "Cherry_leaf": "cherry",
    "Corn_Gray_leaf_spot": "corn",
    "Corn_leaf_blight": "corn",
    "Corn_rust_leaf": "corn",
    "Peach_leaf": "peach",
    "Potato_leaf_early_blight": "potato",
    "Potato_leaf_late_blight": "potato",
    "Raspberry_leaf": "raspberry",
    "Soyabean_leaf": "soyabean",
    "Squash_Powdery_mildew_leaf": "squash",
    "Strawberry_leaf": "strawberry",
    "Tomato_Early_blight_leaf": "tomato",
    "Tomato_Septoria_leaf_spot": "tomato",
    "Tomato_leaf": "tomato",
    "Tomato_leaf_bacterial_spot": "tomato",
    "Tomato_leaf_late_blight": "tomato",
    "Tomato_leaf_mosaic_virus": "tomato",
    "Tomato_leaf_yellow_virus": "tomato",
    "Tomato_mold_leaf": "tomato",
    "grape_leaf": "grape",
    "grape_leaf_black_rot": "grape",
}


# ------------------------------------------------------------------------------
# 1. DETERMINISTIC 27-CLASS -> 13-SPECIES MAPPING & LOCAL SSD LABEL BUILDER
# ------------------------------------------------------------------------------
def load_plantdoc_27_class_names(
    datasets_dir: Optional[str] = None,
    reports_dir: Optional[str] = None,
) -> List[str]:
    """Read exact 27 `PlantDoc` class names from prepared `dataset_summary.json` or `PlantDoc_results_val.json`."""
    candidates: List[str] = []
    if datasets_dir:
        candidates.append(os.path.join(datasets_dir, "PlantDoc", "dataset_summary.json"))
    if reports_dir:
        candidates.append(os.path.join(reports_dir, "PlantDoc_results_val.json"))
    candidates.append(
        os.path.join(DEFAULT_DRIVE_PROJECT_DIR, "full_run", "reports", "PlantDoc_results_val.json")
    )

    for p in candidates:
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                obj = json.load(f)
            names = list(obj.get("class_names") or [])
            if names:
                return names
    raise FileNotFoundError(
        f"Could not locate PlantDoc class_names in any of: {candidates}"
    )


def build_plantdoc_species_mapping(
    class_names: Sequence[str],
    verbose: bool = True,
) -> Dict[str, Any]:
    """Map all 27 `PlantDoc` disease classes deterministically onto `N = 13` plant species.

    Asserts 100% coverage of all 27 classes, 0 orphan/unmapped classes, and 100% consistency
    with `src.error_analysis._extract_species_prefix`.
    """
    cls_list = [str(c) for c in class_names]
    assert len(cls_list) == 27, f"Expected exactly 27 PlantDoc classes, got {len(cls_list)}!"
    assert len(set(cls_list)) == 27, "Duplicate class names detected in PlantDoc class list!"

    unmapped = [c for c in cls_list if c not in EXPLICIT_PLANTDOC_27_TO_SPECIES]
    assert len(unmapped) == 0, f"Orphan unmapped PlantDoc classes found: {unmapped}!"

    extra_keys = [k for k in EXPLICIT_PLANTDOC_27_TO_SPECIES if k not in set(cls_list)]
    assert len(extra_keys) == 0, f"Stale keys in EXPLICIT_PLANTDOC_27_TO_SPECIES: {extra_keys}!"

    for c in cls_list:
        sp_explicit = EXPLICIT_PLANTDOC_27_TO_SPECIES[c]
        sp_inferred = _extract_species_prefix(c)
        assert sp_explicit == sp_inferred and len(sp_explicit) > 0, (
            f"Species prefix inconsistency for {c!r}: explicit={sp_explicit!r} vs inferred={sp_inferred!r}!"
        )

    species_names = sorted(set(EXPLICIT_PLANTDOC_27_TO_SPECIES[c] for c in cls_list))
    num_species = len(species_names)
    assert num_species == 13, f"Expected 13 distinct PlantDoc species, got {num_species}: {species_names}"
    sp_to_idx = {sp: i for i, sp in enumerate(species_names)}

    class_to_species_idx = np.array(
        [sp_to_idx[EXPLICIT_PLANTDOC_27_TO_SPECIES[c]] for c in cls_list],
        dtype=np.int64,
    )
    species_to_class_indices: Dict[str, List[int]] = defaultdict(list)
    species_to_class_names: Dict[str, List[str]] = defaultdict(list)
    for cid, cname in enumerate(cls_list):
        sp = EXPLICIT_PLANTDOC_27_TO_SPECIES[cname]
        species_to_class_indices[sp].append(cid)
        species_to_class_names[sp].append(cname)

    assert sum(len(v) for v in species_to_class_indices.values()) == 27
    assert all(len(species_to_class_indices[sp]) >= 1 for sp in species_names)

    if verbose:
        print(f"\n🌿 [C2_hier] Ánh xạ xác định 27 lớp PlantDoc -> {num_species} loài thực vật (100% phủ, 0 mồ côi):")
        for sid, sp in enumerate(species_names):
            c_members = species_to_class_names[sp]
            print(f"   • [{sid:02d}] {sp:12s} ({len(c_members)} lớp): {', '.join(c_members)}")

    return {
        "num_disease_classes": 27,
        "num_species": num_species,
        "class_names": cls_list,
        "species_names": species_names,
        "species_to_idx": sp_to_idx,
        "class_to_species_idx": class_to_species_idx,
        "class_to_species_name": {c: EXPLICIT_PLANTDOC_27_TO_SPECIES[c] for c in cls_list},
        "species_to_class_indices": {sp: list(species_to_class_indices[sp]) for sp in species_names},
        "species_to_class_names": {sp: list(species_to_class_names[sp]) for sp in species_names},
    }


def build_plantdoc_species_yolo_dataset(
    datasets_dir: str,
    mapping: Dict[str, Any],
    resume: bool = True,
) -> Dict[str, Any]:
    """Create `datasets/PlantDoc_species/` (`train` & `val` ONLY, 0% `test` access, 0 duplication).

    Uses symlinks (with file-copy fallback) to the exact standardized `datasets/PlantDoc/multiclass`
    `train` (`1990` imgs) and `val` (`352` imgs) splits and remaps label IDs `0..26 -> 0..12`.
    """
    src_mc_root = os.path.join(datasets_dir, "PlantDoc", "multiclass")
    if not os.path.isdir(src_mc_root):
        raise FileNotFoundError(
            f"Missing standardized PlantDoc multiclass directory at {src_mc_root}; "
            f"call prepare_all_benchmarks first."
        )

    dst_root = os.path.join(datasets_dir, "PlantDoc_species")
    meta_path = os.path.join(dst_root, "species_dataset_summary.json")
    yaml_path = os.path.join(dst_root, "data.yaml")
    cls_to_sp = np.asarray(mapping["class_to_species_idx"], dtype=np.int64)
    species_names: List[str] = list(mapping["species_names"])

    # Count source images & compute split fingerprints in train & val to prevent stale split reuse (P0-0)
    src_summary_p = os.path.join(datasets_dir, "PlantDoc", "dataset_summary.json")
    if os.path.isfile(src_summary_p):
        with open(src_summary_p, "r", encoding="utf-8") as sf:
            src_sum_obj = json.load(sf)
        if "split_seed" in src_sum_obj and int(src_sum_obj["split_seed"]) != DATASET_SPLIT_SEED:
            raise RuntimeError(
                f"[P0-0 SPLIT-SEED GUARD] Source PlantDoc dataset_summary.json at {src_summary_p} has "
                f"split_seed={src_sum_obj['split_seed']} != DATASET_SPLIT_SEED={DATASET_SPLIT_SEED}!"
            )

    src_fps_all = compute_split_fingerprints(src_mc_root)
    src_train_val_fps = {"train": src_fps_all["train"], "val": src_fps_all["val"]}

    expected_imgs: Dict[str, int] = {}
    for sp in ("train", "val"):
        src_img_d = os.path.join(src_mc_root, "images", sp)
        expected_imgs[sp] = sum(
            1
            for fn in os.listdir(src_img_d)
            if os.path.splitext(fn)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )

    if resume and os.path.isfile(meta_path) and os.path.isfile(yaml_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if (
            cached.get("species_names") == species_names
            and cached.get("class_to_species_idx") == cls_to_sp.tolist()
            and cached.get("source_split_seed") == DATASET_SPLIT_SEED
            and cached.get("source_split_fingerprints") == src_train_val_fps
            and cached.get("splits", {}).get("train", {}).get("images") == expected_imgs["train"]
            and cached.get("splits", {}).get("val", {}).get("images") == expected_imgs["val"]
        ):
            print(
                f"⏭️ [Resume] Đã có bộ nhãn loài PlantDoc_species tại {dst_root} "
                f"(split_seed={DATASET_SPLIT_SEED}, train={expected_imgs['train']}, "
                f"val={expected_imgs['val']} ảnh, 13 loài)."
            )
            return cached

    if os.path.exists(dst_root):
        shutil.rmtree(dst_root)

    split_stats: Dict[str, Any] = {}
    for sp in ("train", "val"):
        src_img_dir = os.path.join(src_mc_root, "images", sp)
        src_lbl_dir = os.path.join(src_mc_root, "labels", sp)
        dst_img_dir = os.path.join(dst_root, "images", sp)
        dst_lbl_dir = os.path.join(dst_root, "labels", sp)
        os.makedirs(dst_img_dir, exist_ok=True)
        os.makedirs(dst_lbl_dir, exist_ok=True)

        n_imgs = 0
        n_boxes = 0
        sp_counter: Counter = Counter()

        for fname in sorted(os.listdir(src_img_dir)):
            ext = os.path.splitext(fname)[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                continue
            src_img = os.path.abspath(os.path.join(src_img_dir, fname))
            dst_img = os.path.join(dst_img_dir, fname)
            try:
                os.symlink(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)
            n_imgs += 1

            stem = os.path.splitext(fname)[0]
            src_lbl = os.path.join(src_lbl_dir, stem + ".txt")
            dst_lbl = os.path.join(dst_lbl_dir, stem + ".txt")
            out_lines: List[str] = []
            if os.path.isfile(src_lbl):
                with open(src_lbl, "r", encoding="utf-8") as lf:
                    for raw_line in lf:
                        parts = raw_line.strip().split()
                        if len(parts) < 5:
                            continue
                        cid = int(float(parts[0]))
                        assert 0 <= cid < len(cls_to_sp), (
                            f"Invalid disease class id {cid} in {src_lbl}"
                        )
                        sid = int(cls_to_sp[cid])
                        out_lines.append(f"{sid} {' '.join(parts[1:5])}")
                        sp_counter[sid] += 1
                        n_boxes += 1
            with open(dst_lbl, "w", encoding="utf-8") as out_f:
                out_f.write("\n".join(out_lines))

        assert n_imgs == expected_imgs[sp], (
            f"Image count mismatch on split={sp}: {n_imgs} != {expected_imgs[sp]}"
        )
        split_stats[sp] = {
            "images": int(n_imgs),
            "boxes": int(n_boxes),
            "present_species": int(len(sp_counter)),
            "per_species_boxes": {species_names[k]: int(v) for k, v in sorted(sp_counter.items())},
        }

    # Point `test` in data.yaml to `images/val` so Ultralytics never touches test images (`EVAL_TEST=False`)
    data_yaml_obj = {
        "path": os.path.abspath(dst_root),
        "train": "images/train",
        "val": "images/val",
        "test": "images/val",
        "nc": len(species_names),
        "names": {i: sp for i, sp in enumerate(species_names)},
    }
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yaml.safe_dump(data_yaml_obj, yf, sort_keys=False)

    summary = {
        "dataset": "PlantDoc_species",
        "source_multiclass_dir": os.path.abspath(src_mc_root),
        "source_split_seed": DATASET_SPLIT_SEED,
        "source_split_fingerprints": src_train_val_fps,
        "data_yaml": os.path.abspath(yaml_path),
        "eval_test_locked": True,
        "no_offline_duplication": True,
        "num_species": len(species_names),
        "species_names": species_names,
        "class_to_species_idx": cls_to_sp.tolist(),
        "splits": split_stats,
    }
    atomic_write_json(meta_path, summary)
    print(
        f"✅ [C2_hier] Đã tạo bộ nhãn 13 loài tại {dst_root}: "
        f"train={split_stats['train']['images']} ảnh ({split_stats['train']['boxes']} boxes), "
        f"val={split_stats['val']['images']} ảnh ({split_stats['val']['boxes']} boxes) — KHÔNG chạm TEST!"
    )
    return summary


# ------------------------------------------------------------------------------
# 2. ZERO-RETRAIN SPECIES GATING MATH (SOFT GAMMA GATING & HARD TOP-1 MASKING)
# ------------------------------------------------------------------------------
def normalize_species_probabilities(raw_species_scores: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalize `[N, S]` non-negative species sigmoid scores into conditional `P_S1(species | box)` (`sum=1`)."""
    q = np.clip(np.asarray(raw_species_scores, dtype=np.float32), 0.0, 1.0)
    if q.ndim == 1:
        q = q.reshape(1, -1)
    if len(q) == 0:
        return q
    denom = np.sum(q, axis=1, keepdims=True)
    uniform = np.full_like(q, 1.0 / float(max(1, q.shape[1])))
    return np.where(denom > eps, q / np.maximum(denom, eps), uniform).astype(np.float32)


def compute_species_gated_scores(
    s_det: np.ndarray,
    s1_species_probs: np.ndarray,
    s2_probs: np.ndarray,
    class_to_species_idx: Sequence[int],
    num_fg_classes: int = 27,
    gating_mode: str = "soft",
    gamma: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Combine Stage-1 `P_S1(species)` with Stage-2 `(C+1)` probabilities (`topk_per_box = 1` compatible).

    Modes:
    - `"soft"`: `score(i, c) = s_det[i] * (P_S1(species(c) | i) ** gamma) * (1 - p_bg[i]) * P_S2(i, c)`
    - `"hard"`: `score(i, c) = s_det[i] * 1[species(c) == argmax_s P_S1(s | i)] * (1 - p_bg[i]) * P_S2(i, c)`
    - `"ungated"`: `score(i, c) = s_det[i] * (1 - p_bg[i]) * P_S2(i, c)` (`gamma = 0` control)
    """
    s_arr = np.clip(np.asarray(s_det, dtype=np.float32).reshape(-1), 0.0, 1.0)
    cls_to_sp = np.asarray(class_to_species_idx, dtype=np.int64)
    assert len(cls_to_sp) == int(num_fg_classes), (
        f"class_to_species_idx length {len(cls_to_sp)} != num_fg_classes {num_fg_classes}"
    )

    if len(s_arr) == 0:
        return {
            "p_s1_species": np.zeros((0, int(np.max(cls_to_sp) + 1) if len(cls_to_sp) else 0), dtype=np.float32),
            "top1_species": np.zeros((0,), dtype=np.int64),
            "species_gate_matrix": np.zeros((0, num_fg_classes), dtype=np.float32),
            "p_bg": np.zeros((0,), dtype=np.float32),
            "score_matrix": np.zeros((0, num_fg_classes), dtype=np.float32),
            "top1_labels": np.zeros((0,), dtype=np.int64),
            "top1_p_cls_gated": np.zeros((0,), dtype=np.float32),
            "top1_scores": np.zeros((0,), dtype=np.float32),
        }

    p_sp = normalize_species_probabilities(s1_species_probs)
    p_s2 = np.asarray(s2_probs, dtype=np.float32)
    assert len(p_sp) == len(s_arr) and len(p_s2) == len(s_arr), (
        f"Batch size mismatch: s_det={len(s_arr)}, p_sp={len(p_sp)}, p_s2={len(p_s2)}"
    )

    fg_probs = np.clip(p_s2[:, :num_fg_classes], 0.0, 1.0)
    if p_s2.shape[1] > num_fg_classes:
        p_bg = np.clip(p_s2[:, num_fg_classes], 0.0, 1.0)
    else:
        p_bg = np.zeros(len(s_arr), dtype=np.float32)

    top1_sp = np.argmax(p_sp, axis=1).astype(np.int64)
    mode = gating_mode.lower().strip()
    if mode == "soft":
        assert float(gamma) >= 0.0, f"gamma must be non-negative, got {gamma}"
        p_sp_per_cls = np.clip(p_sp[:, cls_to_sp], 0.0, 1.0)
        gate_mat = (p_sp_per_cls ** float(gamma)).astype(np.float32)
    elif mode == "hard":
        gate_mat = (cls_to_sp[None, :] == top1_sp[:, None]).astype(np.float32)
    elif mode == "ungated":
        gate_mat = np.ones((len(s_arr), num_fg_classes), dtype=np.float32)
    else:
        raise ValueError(f"Unsupported gating_mode={gating_mode!r}; expected 'soft', 'hard', or 'ungated'.")

    eff_cls = gate_mat * (1.0 - p_bg)[:, None] * fg_probs
    score_mat = s_arr[:, None] * eff_cls

    argmax_target = np.where(gate_mat > 0.0, eff_cls, -1.0) if mode == "hard" else eff_cls
    top1_labels = np.argmax(argmax_target, axis=1).astype(np.int64)
    row_idx = np.arange(len(s_arr))
    return {
        "p_s1_species": p_sp,
        "top1_species": top1_sp,
        "species_gate_matrix": gate_mat,
        "p_bg": p_bg.astype(np.float32),
        "score_matrix": score_mat.astype(np.float32),
        "top1_labels": top1_labels,
        "top1_p_cls_gated": eff_cls[row_idx, top1_labels].astype(np.float32),
        "top1_scores": score_mat[row_idx, top1_labels].astype(np.float32),
    }


def decode_species_gated_predictions(
    cache: List[Dict[str, Any]],
    class_to_species_idx: Sequence[int],
    num_fg_classes: int = 27,
    gating_mode: str = "soft",
    gamma: float = 1.0,
    topk_per_box: int = 1,
    score_thr: float = 0.001,
    iou_thr: float = 0.60,
    max_det: int = 100,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Decode cached Stage-1 species proposals + Stage-2 probs into COCO & top-1 operating predictions."""
    preds_coco: List[Dict[str, Any]] = []
    preds_top1: List[Dict[str, Any]] = []

    for item in cache:
        boxes = item["boxes"]
        s_det = item["s_det"]
        s1_sp_probs = item["s1_species_probs"]
        s2_probs = item["s2_probs"]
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
                "top1_species": np.zeros((0,), dtype=np.int64),
            }
            preds_coco.append(empty)
            preds_top1.append(empty)
            continue

        sc = compute_species_gated_scores(
            s_det=s_det,
            s1_species_probs=s1_sp_probs,
            s2_probs=s2_probs,
            class_to_species_idx=class_to_species_idx,
            num_fg_classes=num_fg_classes,
            gating_mode=gating_mode,
            gamma=gamma,
        )
        order1 = np.argsort(-sc["top1_scores"])
        preds_top1.append(
            {
                "image_id": img_id,
                "boxes": boxes[order1],
                "scores": sc["top1_scores"][order1],
                "joint_scores": sc["top1_scores"][order1],
                "p_cls": sc["top1_p_cls_gated"][order1],
                "p_bg": sc["p_bg"][order1],
                "labels": sc["top1_labels"][order1],
                "s_det": s_det[order1].astype(np.float32),
                "top1_species": sc["top1_species"][order1],
            }
        )

        k = min(int(topk_per_box), int(num_fg_classes))
        cand_boxes, cand_scores, cand_labels = [], [], []
        topk_idx = np.argsort(-sc["score_matrix"], axis=1)[:, :k]
        for i in range(len(boxes)):
            for c in topk_idx[i]:
                val_sc = float(sc["score_matrix"][i, c])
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


# ------------------------------------------------------------------------------
# 3. STAGE-1 FULL-SPECIES-VECTOR EXTRACTION & LATENCY BENCHMARKING
# ------------------------------------------------------------------------------
def predict_yolo_boxes_with_species_vectors(
    stage1_species_yolo,
    img_bgr: np.ndarray,
    num_species: int = 13,
    imgsz: int = 640,
    conf_thr: float = 0.001,
    iou_thr: float = 0.60,
    max_det: int = 100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract class-agnostic leaf boxes (`[M, 4]`), `s_det` (`[M]`), and full species vectors (`[M, 13]`).

    Uses Ultralytics' native `predictor.preprocess` + unmodified `YOLO12n` forward pass + class-agnostic
    `torchvision.ops.nms` + `scale_boxes`, preserving all 13 sigmoid species scores per anchor without
    altering any model layer.
    """
    if hasattr(stage1_species_yolo, "predict_with_species_probs"):
        return stage1_species_yolo.predict_with_species_probs(
            img_bgr, imgsz=imgsz, conf_thr=conf_thr, iou_thr=iou_thr, max_det=max_det
        )

    from ultralytics.utils.checks import check_imgsz
    from ultralytics.utils.ops import scale_boxes

    if getattr(stage1_species_yolo, "predictor", None) is None:
        _ = stage1_species_yolo.predict(
            img_bgr,
            imgsz=imgsz,
            conf=conf_thr,
            iou=iou_thr,
            max_det=max_det,
            agnostic_nms=True,
            verbose=False,
        )

    predictor = stage1_species_yolo.predictor
    predictor.args.imgsz = imgsz
    predictor.imgsz = check_imgsz(imgsz, stride=predictor.model.stride, min_dim=2)
    with torch.no_grad():
        im = predictor.preprocess([img_bgr])
        raw_out = predictor.inference(im)

    y = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
    if y.ndim != 3:
        raise RuntimeError(f"Unexpected YOLO raw output shape: {tuple(y.shape)}")
    if y.shape[1] == 4 + num_species:
        pred = y[0]
    elif y.shape[2] == 4 + num_species:
        pred = y[0].T
    else:
        raise RuntimeError(
            f"YOLO raw output shape {tuple(y.shape)} incompatible with 4 + num_species ({4 + num_species})."
        )

    xywh = pred[:4, :].T
    cls_scores = pred[4 : 4 + num_species, :].T
    assert float(cls_scores.min()) >= -1e-4 and float(cls_scores.max()) <= 1.0 + 1e-4, (
        f"Expected sigmoid probabilities in [0, 1] from YOLO eval head, "
        f"got range [{float(cls_scores.min()):.4f}, {float(cls_scores.max()):.4f}]."
    )
    max_scores, _ = cls_scores.max(dim=1)
    keep_conf = max_scores > float(conf_thr)
    if not bool(torch.any(keep_conf)):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, num_species), dtype=np.float32),
        )

    xywh_f = xywh[keep_conf]
    cls_f = cls_scores[keep_conf]
    sc_f = max_scores[keep_conf]

    half_wh = xywh_f[:, 2:4] * 0.5
    xyxy_f = torch.cat([xywh_f[:, :2] - half_wh, xywh_f[:, :2] + half_wh], dim=1)

    order = torch.argsort(sc_f, descending=True)[:30000]
    nms_keep = tv_nms(xyxy_f[order], sc_f[order], float(iou_thr))[: int(max_det)]
    sel = order[nms_keep]

    boxes_lb = xyxy_f[sel].clone()
    boxes_orig = scale_boxes(im.shape[2:], boxes_lb, img_bgr.shape).float().cpu().numpy()
    s_det_out = sc_f[sel].float().cpu().numpy()
    q_species_out = cls_f[sel].float().cpu().numpy()
    return boxes_orig, s_det_out, q_species_out


def infer_c2_hier_raw_cache(
    stage1_species_yolo,
    stage2_c2_bg_cls: nn.Module,
    gt_records: List[Dict[str, Any]],
    class_to_species_idx: Sequence[int],
    num_species: int = 13,
    num_fg_classes: int = 27,
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.25,
    s1_conf: float = 0.001,
    s1_iou: float = 0.60,
    max_det: int = 100,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """Run Species Stage 1 (`640x640`) -> `Letterbox(224, pad=0.25)` -> `C2_bg` Stage 2, excluding disk I/O."""
    dev = device or get_device()
    _, eval_tf = get_fair_stage2_transforms(cls_imgsz)
    cache: List[Dict[str, Any]] = []
    latencies: List[float] = []
    total_cls_dim = int(num_fg_classes) + 1

    stage2_c2_bg_cls.eval()
    if len(gt_records) > 0:
        w_img = cv2.imread(gt_records[0]["img_path"])
        dummy_s2 = torch.zeros((4, 3, cls_imgsz, cls_imgsz), device=dev)
        for _ in range(3):
            _ = predict_yolo_boxes_with_species_vectors(
                stage1_species_yolo,
                w_img,
                num_species=num_species,
                imgsz=det_imgsz,
                conf_thr=s1_conf,
                iou_thr=s1_iou,
                max_det=max_det,
            )
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                _ = stage2_c2_bg_cls(dummy_s2)

    for rec in gt_records:
        img_bgr = cv2.imread(rec["img_path"])
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        boxes, s_det, q_sp = predict_yolo_boxes_with_species_vectors(
            stage1_species_yolo,
            img_bgr,
            num_species=num_species,
            imgsz=det_imgsz,
            conf_thr=s1_conf,
            iou_thr=s1_iou,
            max_det=max_det,
        )
        if len(boxes) > 0:
            s2_probs = _classify_fair_crops_batched(
                stage2_c2_bg_cls,
                img_bgr,
                boxes,
                eval_tf,
                pad_ratio=pad_ratio,
                cls_batch=cls_batch,
                device=dev,
            )
            p_sp = normalize_species_probabilities(q_sp)
            sc_pack = compute_species_gated_scores(
                s_det=s_det,
                s1_species_probs=p_sp,
                s2_probs=s2_probs,
                class_to_species_idx=class_to_species_idx,
                num_fg_classes=num_fg_classes,
                gating_mode="soft",
                gamma=1.0,
            )
            keep_thr = sc_pack["top1_scores"] >= s1_conf
            if np.any(keep_thr):
                cb = torch.from_numpy(boxes[keep_thr].astype(np.float32))
                cs = torch.from_numpy(sc_pack["top1_scores"][keep_thr])
                cl = torch.from_numpy(sc_pack["top1_labels"][keep_thr])
                max_coord = cb.max() + 1.0
                _ = tv_nms(cb + cl.float()[:, None] * max_coord, cs, s1_iou)[:max_det]
        else:
            p_sp = np.zeros((0, num_species), dtype=np.float32)
            s2_probs = np.zeros((0, total_cls_dim), dtype=np.float32)

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
        cache.append(
            {
                "image_id": rec["image_id"],
                "boxes": boxes,
                "s_det": s_det,
                "s1_species_probs": p_sp,
                "s2_probs": s2_probs,
            }
        )

    return cache, float(np.mean(latencies)) if latencies else 0.0


def benchmark_c2_hier_operating_latency(
    stage1_species_yolo,
    stage2_c2_bg_cls: nn.Module,
    gt_records: List[Dict[str, Any]],
    class_to_species_idx: Sequence[int],
    num_species: int = 13,
    num_fg_classes: int = 27,
    gating_mode: str = "soft",
    gamma: float = 1.0,
    det_imgsz: int = 640,
    cls_imgsz: int = 224,
    pad_ratio: float = 0.25,
    op_conf: float = 0.20,
    iou_thr: float = 0.60,
    max_det: int = 100,
    cls_batch: int = 64,
    device: Optional[str] = None,
) -> float:
    """Measure operating latency (`s_det >= 0.20`) for `C2_hier` excluding disk I/O."""
    dev = device or get_device()
    _, eval_tf = get_fair_stage2_transforms(cls_imgsz)
    stage2_c2_bg_cls.eval()
    latencies: List[float] = []

    if len(gt_records) > 0:
        w_img = cv2.imread(gt_records[0]["img_path"])
        dummy_s2 = torch.zeros((4, 3, cls_imgsz, cls_imgsz), device=dev)
        for _ in range(3):
            _ = predict_yolo_boxes_with_species_vectors(
                stage1_species_yolo,
                w_img,
                num_species=num_species,
                imgsz=det_imgsz,
                conf_thr=op_conf,
                iou_thr=iou_thr,
                max_det=max_det,
            )
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                _ = stage2_c2_bg_cls(dummy_s2)

    for rec in gt_records:
        img_bgr = cv2.imread(rec["img_path"])
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        boxes, s_det, q_sp = predict_yolo_boxes_with_species_vectors(
            stage1_species_yolo,
            img_bgr,
            num_species=num_species,
            imgsz=det_imgsz,
            conf_thr=op_conf,
            iou_thr=iou_thr,
            max_det=max_det,
        )
        if len(boxes) > 0:
            s2_probs = _classify_fair_crops_batched(
                stage2_c2_bg_cls,
                img_bgr,
                boxes,
                eval_tf,
                pad_ratio=pad_ratio,
                cls_batch=cls_batch,
                device=dev,
            )
            sc_pack = compute_species_gated_scores(
                s_det=s_det,
                s1_species_probs=q_sp,
                s2_probs=s2_probs,
                class_to_species_idx=class_to_species_idx,
                num_fg_classes=num_fg_classes,
                gating_mode=gating_mode,
                gamma=gamma,
            )
            cb = torch.from_numpy(boxes.astype(np.float32))
            cs = torch.from_numpy(sc_pack["top1_scores"])
            cl = torch.from_numpy(sc_pack["top1_labels"])
            max_coord = cb.max() + 1.0
            _ = tv_nms(cb + cl.float()[:, None] * max_coord, cs, iou_thr)[:max_det]

        if dev == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(latencies)) if latencies else 0.0


# ------------------------------------------------------------------------------
# 4. CROSS-SPECIES ERROR DIAGNOSTICS (ORACLE GT & END-TO-END BEFORE/AFTER)
# ------------------------------------------------------------------------------
def compute_oracle_cross_species_diagnostics(
    gt_pad_manifest_path: str,
    val_gt: List[Dict[str, Any]],
    c2_hier_cache: List[Dict[str, Any]],
    stage2_c2_bg_cls: nn.Module,
    class_names: Sequence[str],
    class_to_species_idx: Sequence[int],
    cfg: Dict[str, Any],
    smoke_test: bool = False,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare Oracle GT cross-species error rate BEFORE (`C2_bg` pure) vs AFTER Stage-1 species gating."""
    dev = device or get_device()
    num_fg = len(class_names)
    cls_to_sp = np.asarray(class_to_species_idx, dtype=np.int64)
    num_species = int(np.max(cls_to_sp) + 1)

    _, eval_tf = get_fair_stage2_transforms(cfg["cls_imgsz"])
    allowed = {r["img_path"] for r in val_gt} if smoke_test else None
    crop_ds = ManifestImageDataset(gt_pad_manifest_path, transform=eval_tf, allowed_sources=allowed)
    if len(crop_ds) == 0:
        return {}

    # Map `img_path -> cached Stage-1 species proposals` to pair each GT crop with its overlapping S1 proposal
    cache_by_img_path: Dict[str, Dict[str, Any]] = {
        rec["img_path"]: item for rec, item in zip(val_gt, c2_hier_cache)
    }

    loader = torch.utils.data.DataLoader(
        crop_ds, batch_size=cfg["cls_batch"], shuffle=False, num_workers=cfg["workers"]
    )
    stage2_c2_bg_cls.eval()
    probs_chunks = []
    targets: List[int] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(dev)
            with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                logits = stage2_c2_bg_cls(xb)
            probs_chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
            targets.extend(yb.tolist())
    all_s2_probs = np.concatenate(probs_chunks, axis=0)

    # Match each GT crop box to the highest-IoU Stage-1 proposal (`IoU >= 0.50`); fallback uniform if missed
    matched_s1_probs = np.full((len(crop_ds.items), num_species), 1.0 / float(num_species), dtype=np.float32)
    s1_matched_flags = np.zeros(len(crop_ds.items), dtype=bool)
    for idx_it, it in enumerate(crop_ds.items):
        c_item = cache_by_img_path.get(it.get("source_image", ""))
        if c_item is None or len(c_item["boxes"]) == 0 or "box" not in it:
            continue
        gt_b = torch.tensor([it["box"]], dtype=torch.float32)
        pr_b = torch.tensor(c_item["boxes"], dtype=torch.float32)
        ious = box_iou(gt_b, pr_b).numpy()[0]
        best_j = int(np.argmax(ious))
        if float(ious[best_j]) >= 0.50:
            matched_s1_probs[idx_it] = c_item["s1_species_probs"][best_j]
            s1_matched_flags[idx_it] = True

    def _eval_preds(pred_labels: np.ndarray) -> Dict[str, Any]:
        y_t = np.asarray(targets, dtype=np.int64)
        y_p = np.asarray(pred_labels, dtype=np.int64)
        mis_mask = y_t != y_p
        n_mis = int(np.sum(mis_mask))
        cross_cnt = int(np.sum(cls_to_sp[y_t[mis_mask]] != cls_to_sp[y_p[mis_mask]])) if n_mis > 0 else 0
        intra_cnt = n_mis - cross_cnt
        return {
            "num_crops": int(len(y_t)),
            "top1_acc": round(float(np.mean(y_t == y_p)), 6),
            "macro_f1": round(float(compute_macro_f1_on_gt_classes(y_t.tolist(), y_p.tolist())), 6),
            "num_misclassifications": n_mis,
            "num_cross_species_errors": cross_cnt,
            "num_intra_species_errors": intra_cnt,
            "cross_species_share_of_errors": round(cross_cnt / max(1, n_mis), 4),
            "cross_species_rate_over_all_crops": round(cross_cnt / max(1, len(y_t)), 4),
        }

    ones_sdet = np.ones(len(crop_ds.items), dtype=np.float32)
    out_diag: Dict[str, Any] = {
        "s1_gt_proposal_match_rate_iou50": round(float(np.mean(s1_matched_flags)), 4),
        "oracle_c2_bg_before_gating": _eval_preds(all_s2_probs[:, :num_fg].argmax(axis=1)),
    }
    for g_val in SOFT_GAMMA_GRID:
        sc_g = compute_species_gated_scores(
            ones_sdet, matched_s1_probs, all_s2_probs, cls_to_sp, num_fg_classes=num_fg, gating_mode="soft", gamma=g_val
        )
        out_diag[f"oracle_c2_hier_soft_g{g_val:.2f}"] = _eval_preds(sc_g["top1_labels"])
    sc_hard = compute_species_gated_scores(
        ones_sdet, matched_s1_probs, all_s2_probs, cls_to_sp, num_fg_classes=num_fg, gating_mode="hard"
    )
    out_diag["oracle_c2_hier_hard_mask"] = _eval_preds(sc_hard["top1_labels"])
    return out_diag


def summarize_e2e_cross_species_errors(
    val_gt: List[Dict[str, Any]],
    preds_top1: List[Dict[str, Any]],
    class_names: Sequence[str],
    op_conf_thr: float = 0.20,
    best_op_thr: float = 0.20,
) -> Dict[str, Any]:
    """Measure End-to-End cross-species error rates at `@0.20`, `@BestThr`, and survivorship-free `s_det>=0.20`."""
    at_020 = collect_error_cases(
        val_gt, preds_top1, class_names, conf_thr=op_conf_thr, iou_thr=0.50, score_mode="joint"
    )["summary"]
    at_best = collect_error_cases(
        val_gt, preds_top1, class_names, conf_thr=best_op_thr, iou_thr=0.50, score_mode="joint"
    )["summary"]
    at_sdet = collect_error_cases(
        val_gt, preds_top1, class_names, conf_thr=op_conf_thr, iou_thr=0.50, score_mode="s_det"
    )["summary"]
    return {
        "at_fixed_020": at_020,
        "at_best_thr_val": at_best,
        "at_raw_sdet_020_survivorship_free": at_sdet,
    }


def verify_c2_bg_val_parity_with_run0012(
    actual_c2_bg_map50: float,
    abl_val_json_path: Optional[str] = None,
    expected_map50: float = RUN0012_PLANTDOC_C2_BG_VAL_MAP50,
    tol: float = RUN0012_PLANTDOC_VAL_MAP50_TOL,
) -> Dict[str, float]:
    """Verify re-evaluated `C2_bg` on `PlantDoc val` matches `RUN-0012` (`49.22% ± 0.1 pp`) before declaring verdict."""
    ref_map50 = float(expected_map50)
    if abl_val_json_path and os.path.isfile(abl_val_json_path):
        with open(abl_val_json_path, "r", encoding="utf-8") as f:
            abl_obj = json.load(f)
        for r in abl_obj.get("detection_results", []):
            if r.get("key") == "C2_bg" and r.get("mAP50") is not None:
                file_ref = float(r["mAP50"])
                if abs(file_ref - float(expected_map50)) > float(tol):
                    raise RuntimeError(
                        f"[P0-0 SPLIT-DRIFT GUARD] Reference file {abl_val_json_path} C2_bg mAP@50="
                        f"{file_ref * 100:.2f}% deviates from canonical RUN-0012 "
                        f"({float(expected_map50) * 100:.2f}% ± {float(tol) * 100:.2f} pp)!"
                    )
                ref_map50 = file_ref
                break

    actual_v = float(actual_c2_bg_map50)
    diff = abs(actual_v - ref_map50)
    if diff > float(tol):
        raise RuntimeError(
            f"[P0-0 SPLIT-DRIFT GUARD] PlantDoc VAL C2_bg re-evaluation mAP@50={actual_v * 100:.2f}% "
            f"failed RUN-0012 parity check ({ref_map50 * 100:.2f}% ± {float(tol) * 100:.2f} pp; "
            f"|Δ|={diff * 100:.3f} pp > {float(tol) * 100:.2f} pp)! Refusing to declare C2_hier Go/No-Go verdict."
        )
    return {
        "actual_c2_bg_mAP50": actual_v,
        "run0012_c2_bg_mAP50": ref_map50,
        "abs_diff": diff,
        "tol": float(tol),
    }


def evaluate_c2_hier_go_no_go_decision(
    by_key_row: Dict[str, Dict[str, Any]],
    hier_variant_keys: Sequence[str],
    pairwise_boot: Dict[str, Dict[str, Any]],
    oracle_cross_species: Dict[str, Any],
    c2_bg_parity_info: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Evaluate tightened pre-registered `H6 (C2_hier)` Go/No-Go decision rule.

    Strict `GO_FOR_PAPER_2` conjunction (ALL 3 required):
    1. `best_c2_hier_mAP50 >= 54.0%` (`0.540`)
    2. `delta_vs_C2_bg > 0` AND two-sided paired bootstrap `p_val_vs_C2_bg < 0.05`
    3. Relative cross-species error reduction `>= 25%` (`0.25`) without increasing either Oracle or E2E cross-species errors.
    """
    best_hier_key = max(hier_variant_keys, key=lambda k: float(by_key_row[k]["mAP50"]))
    best_hier_row = by_key_row[best_hier_key]

    orc_before = float(
        (oracle_cross_species.get("oracle_c2_bg_before_gating") or {}).get(
            "cross_species_share_of_errors", 0.512
        )
    )
    orc_key_map = {
        f"C2_hier_soft_g{g:.2f}": f"oracle_c2_hier_soft_g{g:.2f}" for g in SOFT_GAMMA_GRID
    }
    orc_key_map["C2_hier_hard_mask"] = "oracle_c2_hier_hard_mask"
    orc_after = float(
        (oracle_cross_species.get(orc_key_map[best_hier_key]) or {}).get(
            "cross_species_share_of_errors", orc_before
        )
    )
    rel_orc_reduction = (orc_before - orc_after) / max(1e-6, orc_before) if orc_before > 0.0 else 0.0

    e2e_cs_before = float(by_key_row["C2_bg"]["cross_species_err_rate_at_sdet_020"])
    e2e_cs_after = float(best_hier_row["cross_species_err_rate_at_sdet_020"])
    rel_e2e_reduction = (
        (e2e_cs_before - e2e_cs_after) / max(1e-6, e2e_cs_before) if e2e_cs_before > 0.0 else 0.0
    )

    best_map50 = float(best_hier_row["mAP50"])
    cmp_vs_c2_bg = pairwise_boot[f"{best_hier_key}_vs_C2_bg"]
    delta_vs_c2_bg = float(cmp_vs_c2_bg["delta_obs"])
    p_val_vs_c2_bg = float(cmp_vs_c2_bg["p_value"])

    meets_map_gate = bool(best_map50 >= GO_NO_GO_MAP50_THRESHOLD)
    meets_c2_bg_gain_gate = bool(
        (delta_vs_c2_bg > 0.0) and (p_val_vs_c2_bg < GO_NO_GO_P_VALUE_THRESHOLD)
    )
    meets_cs_gate = bool(
        (
            (rel_orc_reduction >= GO_NO_GO_REL_CROSS_SPECIES_REDUCTION_MIN)
            or (rel_e2e_reduction >= GO_NO_GO_REL_CROSS_SPECIES_REDUCTION_MIN)
        )
        and (rel_orc_reduction >= -1e-9)
        and (rel_e2e_reduction >= -1e-9)
    )
    is_go = bool(meets_map_gate and meets_c2_bg_gain_gate and meets_cs_gate)

    decision: Dict[str, Any] = {
        "best_c2_hier_variant": best_hier_key,
        "best_c2_hier_mAP50_%": round(best_map50 * 100.0, 2),
        "c2_bg_recomputed_mAP50_%": round(float(by_key_row["C2_bg"]["mAP50"]) * 100.0, 2),
        "c2_bg_run0012_parity_verified": bool(c2_bg_parity_info is not None),
        "target_go_mAP50_threshold_%": round(GO_NO_GO_MAP50_THRESHOLD * 100.0, 2),
        "target_p_value_alpha": float(GO_NO_GO_P_VALUE_THRESHOLD),
        "target_cross_species_reduction_%": round(
            GO_NO_GO_REL_CROSS_SPECIES_REDUCTION_MIN * 100.0, 2
        ),
        "delta_vs_A_YOLO12n_pp": round(
            float(pairwise_boot[f"{best_hier_key}_vs_A"]["delta_obs"]) * 100.0, 2
        ),
        "p_val_vs_A": float(pairwise_boot[f"{best_hier_key}_vs_A"]["p_value"]),
        "delta_vs_B_YOLO12s_pp": round(
            float(pairwise_boot[f"{best_hier_key}_vs_B"]["delta_obs"]) * 100.0, 2
        ),
        "p_val_vs_B": float(pairwise_boot[f"{best_hier_key}_vs_B"]["p_value"]),
        "delta_vs_C2_bg_pp": round(delta_vs_c2_bg * 100.0, 2),
        "p_val_vs_C2_bg": p_val_vs_c2_bg,
        "oracle_cross_species_share_before_%": round(orc_before * 100.0, 2),
        "oracle_cross_species_share_after_%": round(orc_after * 100.0, 2),
        "oracle_cross_species_relative_reduction_%": round(rel_orc_reduction * 100.0, 2),
        "e2e_sdet020_cross_species_share_before_%": round(e2e_cs_before * 100.0, 2),
        "e2e_sdet020_cross_species_share_after_%": round(e2e_cs_after * 100.0, 2),
        "e2e_sdet020_cross_species_relative_reduction_%": round(rel_e2e_reduction * 100.0, 2),
        "meets_map50_ge_54pct": meets_map_gate,
        "meets_delta_vs_c2_bg_pos_sig": meets_c2_bg_gain_gate,
        "meets_cross_species_reduction": meets_cs_gate,
        "verdict": "GO_FOR_PAPER_2" if is_go else "NO_GO_FOLD_INTO_PAPER_1_ABLATION",
    }
    if c2_bg_parity_info is not None:
        decision["c2_bg_run0012_parity_check"] = {
            "actual_mAP50_%": round(c2_bg_parity_info["actual_c2_bg_mAP50"] * 100.0, 3),
            "run0012_mAP50_%": round(c2_bg_parity_info["run0012_c2_bg_mAP50"] * 100.0, 3),
            "abs_diff_pp": round(c2_bg_parity_info["abs_diff"] * 100.0, 3),
            "tol_pp": round(c2_bg_parity_info["tol"] * 100.0, 3),
        }
    return decision


# ------------------------------------------------------------------------------
# 5. MAIN STANDALONE `H6 (C2_hier)` GO/NO-GO PROBE RUNNER
# ------------------------------------------------------------------------------
def run_c2_hier_go_no_go_probe(
    seed: int = 42,
    pad_ratio: float = 0.25,
    smoke_test: bool = False,
    eval_test: bool = False,
    resume: bool = True,
    recompute_eval: bool = False,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the standalone `H6: C2_hier` Go/No-Go probe on `PlantDoc val` (`EVAL_TEST = False`)."""
    assert not eval_test, "Khóa tập TEST: C2_hier Go/No-Go probe chỉ được phép chạy trên PlantDoc VAL!"
    from ultralytics import YOLO

    dev = device or get_device()
    set_seed(seed)
    paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )
    cfg = build_default_cfg(smoke_test=smoke_test, seed=seed)
    ds_name = "PlantDoc"

    out_json = os.path.join(paths.reports_dir, "PlantDoc_c2_hier_probe_val.json")
    out_csv = os.path.join(paths.reports_dir, "summary_c2_hier_probe_val.csv")
    abl_val_p = os.path.join(paths.reports_dir, "PlantDoc_stage2_ablation_val.json")
    if resume and not recompute_eval and os.path.isfile(out_json) and os.path.isfile(out_csv):
        with open(out_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("smoke_test") == bool(smoke_test) and int(cached.get("seed", -1)) == int(seed):
            if not smoke_test:
                cached_by_key = {r["key"]: r for r in cached.get("detection_results", [])}
                if "C2_bg" not in cached_by_key:
                    raise RuntimeError(f"Cached {out_json} is missing 'C2_bg' row!")
                verify_c2_bg_val_parity_with_run0012(
                    float(cached_by_key["C2_bg"]["mAP50"]),
                    abl_val_json_path=abl_val_p,
                )
            print(f"⏭️ [Resume] Đã có kết quả C2_hier Go/No-Go Probe tại: {out_json}")
            return cached

    # Verify all 49 seed=42 checkpoints in full_run on Drive BEFORE running (zero mutation guarantee!)
    full_run_sha256_p = os.path.join(
        paths.persist_dir, "full_run", "reports", "seed42_checkpoints_sha256.json"
    )
    full_run_runs_d = os.path.join(paths.persist_dir, "full_run", "runs")
    if not smoke_test and not os.path.isfile(full_run_sha256_p):
        raise FileNotFoundError(
            f"Missing seed=42 SHA-256 baseline manifest at {full_run_sha256_p}!"
        )
    if os.path.isfile(full_run_sha256_p) and os.path.isdir(full_run_runs_d):
        ver_pre = verify_seed_checkpoints_sha256(full_run_runs_d, full_run_sha256_p)
        print(
            f"🔐 [Pre-Check] Đã xác minh nguyên vẹn SHA-256 cho toàn bộ {ver_pre['verified_files']} file "
            f"checkpoint seed=42 trước khi chạy C2_hier."
        )

    # Ensure PlantDoc standardized dataset exists on local SSD and is strictly locked to DATASET_SPLIT_SEED=42
    ds_root = os.path.join(paths.datasets_dir, ds_name)
    summary_p = os.path.join(ds_root, "dataset_summary.json")
    if not os.path.isfile(summary_p) or is_dataset_ready(paths.datasets_dir, ds_name):
        prepare_all_benchmarks(
            paths.datasets_dir,
            paths.raw_dir,
            seed=DATASET_SPLIT_SEED,
            resume=resume,
        )
    else:
        with open(summary_p, "r", encoding="utf-8") as sf:
            partial_sum = json.load(sf)
        raw_sp_seed = partial_sum.get("split_seed")
        if raw_sp_seed is None or int(raw_sp_seed) != DATASET_SPLIT_SEED:
            print(
                f"⚠️ [P0-0 SPLIT-SEED GUARD] {summary_p} có split_seed={raw_sp_seed!r} != "
                f"DATASET_SPLIT_SEED={DATASET_SPLIT_SEED} -> gọi prepare_all_benchmarks("
                f"seed={DATASET_SPLIT_SEED}, force_rebuild=True)!"
            )
            prepare_all_benchmarks(
                paths.datasets_dir,
                paths.raw_dir,
                seed=DATASET_SPLIT_SEED,
                resume=resume,
                force_rebuild=True,
            )

    class_names = load_plantdoc_27_class_names(paths.datasets_dir, paths.reports_dir)
    mapping = build_plantdoc_species_mapping(class_names, verbose=True)
    cls_to_sp = mapping["class_to_species_idx"]
    species_names = mapping["species_names"]
    num_classes = len(class_names)
    num_species = len(species_names)

    # Build isolated 13-species YOLO dataset on local SSD (`datasets/PlantDoc_species/`)
    sp_ds_info = build_plantdoc_species_yolo_dataset(
        paths.datasets_dir, mapping=mapping, resume=resume
    )

    exp_dir = os.path.join(paths.runs_dir, ds_name)
    os.makedirs(exp_dir, exist_ok=True)
    w_1n = os.path.join(exp_dir, "1stage_yolo12n", "weights", "best.pt")
    w_1s = os.path.join(exp_dir, "1stage_yolo12s", "weights", "best.pt")
    w_s1_1cls = os.path.join(exp_dir, "stage1_1class_yolo12n", "weights", "best.pt")
    w_s2_c2_bg = os.path.join(exp_dir, "stage2_c2_bg_best.pt")
    for req_p in (w_1n, w_1s, w_s1_1cls, w_s2_c2_bg):
        if not os.path.isfile(req_p):
            raise FileNotFoundError(
                f"Missing required read-only checkpoint {req_p}! Run baseline/C2_bg first."
            )

    # Train/resume isolated Stage 1 Species Detector (`stage1_species_yolo12n`, 100% base YOLO12n)
    print(
        f"\n🚀 [H6 — C2_hier] Huấn luyện / Nạp Stage 1 Species Detector "
        f"(YOLO12n gốc, {num_species} loài, epochs={cfg['det_epochs']}, seed={seed})..."
    )
    best_s1_species = train_or_resume_yolo(
        "yolo12n.pt",
        sp_ds_info["data_yaml"],
        exp_dir,
        "stage1_species_yolo12n",
        cfg,
        resume=resume,
        seed=seed,
        forbid_training=False,
    )

    # Load read-only baselines A, B, 1-class Stage 1, and C2_bg Stage 2 (ZERO retraining!)
    best_1s_n = YOLO(w_1n)
    best_1s_s = YOLO(w_1s)
    best_s1_1cls = YOLO(w_s1_1cls)
    s2_c2_cls, ckpt_c2 = load_classifier(w_s2_c2_bg, device=dev)
    s2_c2_cls.eval()
    for p in s2_c2_cls.parameters():
        p.requires_grad_(False)

    mc_root = os.path.join(ds_root, "multiclass")
    val_gt = load_gt_records(mc_root, "val", max_imgs=cfg["smoke_max_eval_imgs"], seed=seed)

    # 1. Standalone 13-Species Stage-1 Evaluation on PlantDoc VAL
    val_species_gt = [
        {
            **rec,
            "labels": cls_to_sp[np.asarray(rec["labels"], dtype=np.int64)]
            if len(rec["labels"]) > 0
            else np.zeros((0,), dtype=np.int64),
        }
        for rec in val_gt
    ]
    sp_coco_preds, sp_top1_preds, lat_s1_sp_only = infer_one_stage(
        best_s1_species,
        val_species_gt,
        imgsz=cfg["det_imgsz"],
        conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        device=dev,
    )
    sp_map = compute_coco_map(val_species_gt, sp_coco_preds, num_species, class_agnostic=False)
    sp_agn = compute_coco_map(val_species_gt, sp_coco_preds, num_species, class_agnostic=True)
    sp_err = evaluate_error_decomposition(
        val_species_gt, sp_top1_preds, num_species, conf_thr=cfg["op_conf_thr"], iou_thr=0.50
    )
    stage1_species_metrics = {
        "num_species": num_species,
        "species_mAP50": sp_map["mAP50"],
        "species_box_weighted_mAP50": sp_map["box_weighted_mAP50"],
        "species_mAP50_95": sp_map["mAP50_95"],
        "species_agnostic_AP50": sp_agn["mAP50"],
        "species_loc_recall@50": sp_err["loc_recall@50"],
        "species_matched_top1_acc": sp_err["matched_top1_acc"],
        "species_matched_macro_f1": sp_err["matched_macro_f1"],
        "species_e2e_f1_at_020": sp_err["e2e_f1"],
        "per_species_AP50": {
            species_names[i]: sp_map["per_class_AP50"].get(i) for i in range(num_species)
        },
        "latency_s1_only_eval_ms": round(lat_s1_sp_only, 1),
    }
    print(
        f"   🌿 [Stage-1 13-Species VAL] Species mAP@50={sp_map['mAP50']*100:.2f}% | "
        f"Agn.AP@50={sp_agn['mAP50']*100:.2f}% | Species Matched Acc={sp_err['matched_top1_acc']*100:.2f}% "
        f"(Macro-F1={sp_err['matched_macro_f1']*100:.2f}%)"
    )

    # 2. Same-session reference inference for A (YOLO12n), B (YOLO12s), and C2_bg
    c2_bg_fusion_mode = "alpha"
    c2_bg_alpha = 0.6
    if os.path.isfile(abl_val_p):
        with open(abl_val_p, "r", encoding="utf-8") as f:
            abl_obj = json.load(f)
        for r in abl_obj.get("detection_results", []):
            if r.get("key") == "C2_bg":
                fi = r.get("fusion_info") or {}
                c2_bg_fusion_mode = str(fi.get("selected_mode", "alpha"))
                c2_bg_alpha = float(fi.get("best_alpha_val", 0.6))

    params_1s_n = count_parameters(best_1s_n.model)
    params_1s_s = count_parameters(best_1s_s.model)
    params_s1_1cls = count_parameters(best_s1_1cls.model)
    params_s1_sp = count_parameters(best_s1_species.model)
    params_s2 = int(ckpt_c2["n_params"])

    gf_1s_n = measure_model_gflops(best_1s_n.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gf_1s_s = measure_model_gflops(best_1s_s.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gf_s1_1cls = measure_model_gflops(best_s1_1cls.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gf_s1_sp = measure_model_gflops(best_s1_species.model, (1, 3, cfg["det_imgsz"], cfg["det_imgsz"]))
    gf_s2 = measure_model_gflops(s2_c2_cls, (1, 3, cfg["cls_imgsz"], cfg["cls_imgsz"]))

    gpu_name = torch.cuda.get_device_name(0) if dev == "cuda" else "CPU"
    dev_label = format_eval_device_label(dev, gpu_name)

    p1n_coco, p1n_top1, lat_eval_1n = infer_one_stage(
        best_1s_n, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    p1s_coco, p1s_top1, lat_eval_1s = infer_one_stage(
        best_1s_s, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    _, _, lat_op_1n = infer_one_stage(
        best_1s_n, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )
    _, _, lat_op_1s = infer_one_stage(
        best_1s_s, val_gt, imgsz=cfg["det_imgsz"], conf_thr=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"], device=dev,
    )

    c2_bg_cache, lat_eval_c2_bg = infer_fair_two_stage_cache(
        best_s1_1cls, s2_c2_cls, val_gt, total_cls_dim=num_classes + 1, num_fg_classes=num_classes,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
        s1_conf=cfg["eval_conf_thr"], s1_iou=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], device=dev,
    )
    pc2_bg_coco, pc2_bg_top1 = decode_fair_two_stage_predictions(
        c2_bg_cache, num_fg_classes=num_classes, fusion_mode=c2_bg_fusion_mode, alpha=c2_bg_alpha,
        topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
    )
    lat_op_c2_bg = benchmark_fair_operating_latency_2stage(
        best_s1_1cls, s2_c2_cls, val_gt, num_fg_classes=num_classes,
        det_imgsz=cfg["det_imgsz"], cls_imgsz=cfg["cls_imgsz"], pad_ratio=pad_ratio,
        op_conf=cfg["op_conf_thr"], iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"], device=dev,
    )

    # 3. Run C2_hier raw cache ONCE & decode Soft Species Gating (gamma in {0.25, 0.5, 1.0, 1.5}) + Hard Mask
    hier_cache, lat_eval_hier = infer_c2_hier_raw_cache(
        best_s1_species,
        s2_c2_cls,
        val_gt,
        class_to_species_idx=cls_to_sp,
        num_species=num_species,
        num_fg_classes=num_classes,
        det_imgsz=cfg["det_imgsz"],
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=pad_ratio,
        s1_conf=cfg["eval_conf_thr"],
        s1_iou=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"],
        device=dev,
    )
    lat_op_hier_soft = benchmark_c2_hier_operating_latency(
        best_s1_species,
        s2_c2_cls,
        val_gt,
        class_to_species_idx=cls_to_sp,
        num_species=num_species,
        num_fg_classes=num_classes,
        gating_mode="soft",
        gamma=1.0,
        det_imgsz=cfg["det_imgsz"],
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=pad_ratio,
        op_conf=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"],
        device=dev,
    )
    lat_op_hier_hard = benchmark_c2_hier_operating_latency(
        best_s1_species,
        s2_c2_cls,
        val_gt,
        class_to_species_idx=cls_to_sp,
        num_species=num_species,
        num_fg_classes=num_classes,
        gating_mode="hard",
        det_imgsz=cfg["det_imgsz"],
        cls_imgsz=cfg["cls_imgsz"],
        pad_ratio=pad_ratio,
        op_conf=cfg["op_conf_thr"],
        iou_thr=cfg["eval_iou_thr"],
        max_det=cfg["eval_max_det"],
        cls_batch=cfg["cls_batch"],
        device=dev,
    )

    model_entries: Dict[str, Dict[str, Any]] = {
        "A": {
            "label": "A: 1-Stage YOLO12n",
            "coco": p1n_coco,
            "top1": p1n_top1,
            "eval_boxes": [len(p["boxes"]) for p in p1n_coco],
            "params": params_1s_n,
            "base_gf": gf_1s_n,
            "pb_gf": 0.0,
            "lat_op": lat_op_1n,
            "lat_eval": lat_eval_1n,
            "gating_rule": "1stage_native",
        },
        "B": {
            "label": "B: 1-Stage YOLO12s",
            "coco": p1s_coco,
            "top1": p1s_top1,
            "eval_boxes": [len(p["boxes"]) for p in p1s_coco],
            "params": params_1s_s,
            "base_gf": gf_1s_s,
            "pb_gf": 0.0,
            "lat_op": lat_op_1s,
            "lat_eval": lat_eval_1s,
            "gating_rule": "1stage_native",
        },
        "C2_bg": {
            "label": f"C2_bg: 1-Class S1 + Fair S2 ({c2_bg_fusion_mode})",
            "coco": pc2_bg_coco,
            "top1": pc2_bg_top1,
            "eval_boxes": [len(c["boxes"]) for c in c2_bg_cache],
            "params": params_s1_1cls + params_s2,
            "base_gf": gf_s1_1cls,
            "pb_gf": gf_s2,
            "lat_op": lat_op_c2_bg,
            "lat_eval": lat_eval_c2_bg,
            "gating_rule": f"1class_{c2_bg_fusion_mode}",
        },
    }

    hier_eval_boxes = [len(c["boxes"]) for c in hier_cache]
    hier_variant_keys: List[str] = []

    # Ungated control on Species-S1 proposals (`gamma=0`) to isolate S1 localization vs species gating
    p_ung_c, p_ung_t = decode_species_gated_predictions(
        hier_cache, cls_to_sp, num_fg_classes=num_classes, gating_mode="ungated",
        topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
    )
    model_entries["C2_hier_g0.00_ungated"] = {
        "label": "C2_hier (gamma=0.00 Ungated S1-13sp Control)",
        "coco": p_ung_c,
        "top1": p_ung_t,
        "eval_boxes": hier_eval_boxes,
        "params": params_s1_sp + params_s2,
        "base_gf": gf_s1_sp,
        "pb_gf": gf_s2,
        "lat_op": lat_op_hier_soft,
        "lat_eval": lat_eval_hier,
        "gating_rule": "ungated_gamma_0",
    }

    for g_val in SOFT_GAMMA_GRID:
        v_key = f"C2_hier_soft_g{g_val:.2f}"
        hier_variant_keys.append(v_key)
        p_c, p_t = decode_species_gated_predictions(
            hier_cache, cls_to_sp, num_fg_classes=num_classes, gating_mode="soft", gamma=g_val,
            topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
            iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
        )
        model_entries[v_key] = {
            "label": f"C2_hier Soft Species Gate (gamma={g_val:.2f})",
            "coco": p_c,
            "top1": p_t,
            "eval_boxes": hier_eval_boxes,
            "params": params_s1_sp + params_s2,
            "base_gf": gf_s1_sp,
            "pb_gf": gf_s2,
            "lat_op": lat_op_hier_soft,
            "lat_eval": lat_eval_hier,
            "gating_rule": f"soft_gamma_{g_val:.2f}",
        }

    p_hard_c, p_hard_t = decode_species_gated_predictions(
        hier_cache, cls_to_sp, num_fg_classes=num_classes, gating_mode="hard",
        topk_per_box=cfg["topk_per_box"], score_thr=cfg["eval_conf_thr"],
        iou_thr=cfg["eval_iou_thr"], max_det=cfg["eval_max_det"],
    )
    hier_variant_keys.append("C2_hier_hard_mask")
    model_entries["C2_hier_hard_mask"] = {
        "label": "C2_hier Hard Species Mask (Top-1 S1 Species)",
        "coco": p_hard_c,
        "top1": p_hard_t,
        "eval_boxes": hier_eval_boxes,
        "params": params_s1_sp + params_s2,
        "base_gf": gf_s1_sp,
        "pb_gf": gf_s2,
        "lat_op": lat_op_hier_hard,
        "lat_eval": lat_eval_hier,
        "gating_rule": "hard_top1_species_mask",
    }

    # 4. Paired Image-Level Bootstrap (`B = 2000`) across A, B, C2_bg, and all C2_hier variants
    preds_boot_map = {k: v["coco"] for k, v in model_entries.items()}
    boot_ci, compare_pair = paired_image_bootstrap_map50(
        val_gt, preds_boot_map, num_classes, n_boot=cfg["bootstrap_n"], seed=seed
    )

    det_rows: List[Dict[str, Any]] = []
    cross_species_by_model: Dict[str, Any] = {}

    for key, info in model_entries.items():
        coco_m = compute_coco_map(val_gt, info["coco"], num_classes, class_agnostic=False)
        p_agn = [
            {
                "image_id": p["image_id"],
                "boxes": p["boxes"],
                "scores": p.get("s_det", p["scores"]),
                "labels": p["labels"],
            }
            for p in info["top1"]
        ]
        agn_m = compute_coco_map(val_gt, p_agn, num_classes, class_agnostic=True)
        err_m = evaluate_error_decomposition(
            val_gt, info["top1"], num_classes, conf_thr=cfg["op_conf_thr"], iou_thr=0.50
        )
        b_info = find_best_operating_threshold(val_gt, info["top1"], num_classes, iou_thr=0.50)
        b_thr = round(float(b_info["best_thr"]), 4)
        err_best = evaluate_error_decomposition(
            val_gt, info["top1"], num_classes, conf_thr=b_thr, iou_thr=0.50
        )
        cs_diag = summarize_e2e_cross_species_errors(
            val_gt, info["top1"], class_names, op_conf_thr=cfg["op_conf_thr"], best_op_thr=b_thr
        )
        cross_species_by_model[key] = cs_diag
        avg_b_eval = float(np.mean(info["eval_boxes"])) if info["eval_boxes"] else 0.0

        det_rows.append(
            {
                "key": key,
                "model": info["label"],
                "gating_rule": info["gating_rule"],
                "eval_device": dev_label,
                "params_M": round(info["params"] / 1e6, 2),
                "gflops_op_mean": round(info["base_gf"] + err_m["avg_boxes_op"] * info["pb_gf"], 2),
                "gflops_eval_mean": round(info["base_gf"] + avg_b_eval * info["pb_gf"], 2),
                "latency_op_ms": round(info["lat_op"], 1),
                "latency_eval_ms": round(info["lat_eval"], 1),
                "species_mAP50": (
                    stage1_species_metrics["species_mAP50"] if key.startswith("C2_hier") else None
                ),
                "agnostic_AP50": agn_m["mAP50"],
                "mAP50": coco_m["mAP50"],
                "box_weighted_mAP50": coco_m["box_weighted_mAP50"],
                "map50_ci95_low": boot_ci[key]["ci95_low"],
                "map50_ci95_high": boot_ci[key]["ci95_high"],
                "mAP50_95": coco_m["mAP50_95"],
                "s1_loc_recall@50": err_m["s1_loc_recall@50"],
                "loc_recall@50": err_m["loc_recall@50"],
                "matched_top1_acc": err_m["matched_top1_acc"],
                "matched_macro_f1": err_m["matched_macro_f1"],
                "e2e_f1": err_m["e2e_f1"],
                "best_op_thr_val": b_thr,
                "e2e_f1_best_thr": err_best["e2e_f1"],
                "cross_species_err_rate_at_020": cs_diag["at_fixed_020"]["cross_species_error_rate"],
                "cross_species_cnt_at_020": cs_diag["at_fixed_020"]["num_cross_species_misclassifications"],
                "total_miscls_at_020": cs_diag["at_fixed_020"]["num_misclassifications"],
                "cross_species_err_rate_at_best_thr": cs_diag["at_best_thr_val"]["cross_species_error_rate"],
                "cross_species_err_rate_at_sdet_020": cs_diag["at_raw_sdet_020_survivorship_free"][
                    "cross_species_error_rate"
                ],
                "cross_species_cnt_at_sdet_020": cs_diag["at_raw_sdet_020_survivorship_free"][
                    "num_cross_species_misclassifications"
                ],
                "per_class_AP50": coco_m["per_class_AP50"],
            }
        )

    by_key_row = {r["key"]: r for r in det_rows}
    best_hier_key = max(hier_variant_keys, key=lambda k: float(by_key_row[k]["mAP50"]))
    best_hier_row = by_key_row[best_hier_key]

    pairwise_boot: Dict[str, Any] = {}
    for hk in hier_variant_keys + ["C2_hier_g0.00_ungated"]:
        for ref_k, ref_desc in (
            ("C2_bg", "C2_bg (1-Class S1 + Fair S2)"),
            ("A", "A (1-Stage YOLO12n)"),
            ("B", "B (1-Stage YOLO12s)"),
        ):
            cmp_res = compare_pair(hk, ref_k)
            cmp_res["description"] = f"{hk} vs {ref_desc}"
            pairwise_boot[f"{hk}_vs_{ref_k}"] = cmp_res

    # 5. Oracle GT Cross-Species Diagnostics (`pad=0.25` GT crops before vs after species gating)
    gt_pad_val_manifest = build_or_load_c_ctx_manifests(
        ds_root, pad_ratio=pad_ratio, splits=("val",), resume=resume
    )["val"]
    oracle_cross_species = compute_oracle_cross_species_diagnostics(
        gt_pad_manifest_path=gt_pad_val_manifest,
        val_gt=val_gt,
        c2_hier_cache=hier_cache,
        stage2_c2_bg_cls=s2_c2_cls,
        class_names=class_names,
        class_to_species_idx=cls_to_sp,
        cfg=cfg,
        smoke_test=smoke_test,
        device=dev,
    )

    # 6. Pre-registered Go/No-Go Decision Rule (`H6`) with mandatory RUN-0012 C2_bg split-drift check
    c2_bg_parity_info: Optional[Dict[str, float]] = None
    if not smoke_test:
        c2_bg_parity_info = verify_c2_bg_val_parity_with_run0012(
            float(by_key_row["C2_bg"]["mAP50"]),
            abl_val_json_path=abl_val_p,
        )
        print(
            f"   🛡️ [RUN-0012 Parity Guard] PlantDoc VAL C2_bg mAP@50="
            f"{c2_bg_parity_info['actual_c2_bg_mAP50']*100:.2f}% khớp chuẩn RUN-0012 "
            f"({c2_bg_parity_info['run0012_c2_bg_mAP50']*100:.2f}% ± "
            f"{c2_bg_parity_info['tol']*100:.2f} pp)."
        )

    go_no_go = evaluate_c2_hier_go_no_go_decision(
        by_key_row=by_key_row,
        hier_variant_keys=hier_variant_keys,
        pairwise_boot=pairwise_boot,
        oracle_cross_species=oracle_cross_species,
        c2_bg_parity_info=c2_bg_parity_info,
    )
    best_hier_key = str(go_no_go["best_c2_hier_variant"])

    # Verify all 49 seed=42 checkpoints in full_run on Drive AFTER running!
    if os.path.isfile(full_run_sha256_p) and os.path.isdir(full_run_runs_d):
        ver_post = verify_seed_checkpoints_sha256(full_run_runs_d, full_run_sha256_p)
        print(
            f"🔐 [Post-Check] Xác nhận 100% bất biến SHA-256 cho toàn bộ {ver_post['verified_files']} file "
            f"checkpoint gốc của Bài 1 sau khi chạy C2_hier."
        )

    csv_rows = []
    for r in det_rows:
        sp_m = r["species_mAP50"]
        csv_rows.append(
            {
                "Dataset": ds_name,
                "eval_device": r["eval_device"],
                "Variant": r["key"],
                "Model": r["model"],
                "Params (M)": r["params_M"],
                "GFLOPs (Op)": r["gflops_op_mean"],
                "Lat Op (ms)": r["latency_op_ms"],
                "Species mAP@50 (%)": round(sp_m * 100.0, 2) if sp_m is not None else None,
                "Agn.AP@50 (%)": round(r["agnostic_AP50"] * 100.0, 2),
                "mAP@50 (%)": round(r["mAP50"] * 100.0, 2),
                "Box_Weighted_mAP@50 (%)": round(r["box_weighted_mAP50"] * 100.0, 2),
                "mAP@50 95%CI": f"[{r['map50_ci95_low']*100:.1f}, {r['map50_ci95_high']*100:.1f}]",
                "mAP@50:95 (%)": round(r["mAP50_95"] * 100.0, 2),
                "S1 Loc.Rec@50 (%)": round(r["s1_loc_recall@50"] * 100.0, 2),
                "Loc.Rec@50 (%)": round(r["loc_recall@50"] * 100.0, 2),
                "Matched Macro-F1 (%)": round(r["matched_macro_f1"] * 100.0, 2),
                "E2E F1@0.20 (%)": round(r["e2e_f1"] * 100.0, 2),
                "BestThr (Val)": r["best_op_thr_val"],
                "E2E F1@BestThr (%)": round(r["e2e_f1_best_thr"] * 100.0, 2),
                "Cross-Sp Err@0.20 (%)": round(r["cross_species_err_rate_at_020"] * 100.0, 2),
                "Cross-Sp Err@BestThr (%)": round(r["cross_species_err_rate_at_best_thr"] * 100.0, 2),
                "Cross-Sp Err@S1_0.20 (%)": round(r["cross_species_err_rate_at_sdet_020"] * 100.0, 2),
            }
        )
    df_out = pd.DataFrame(csv_rows)
    df_out.to_csv(out_csv, index=False)

    summary_doc = {
        "schema_version": SCHEMA_VERSION,
        "probe_suite": "H6_c2_hier_species_guided_base_model_go_no_go",
        "smoke_test": bool(smoke_test),
        "seed": int(seed),
        "eval_split": "val",
        "eval_test": False,
        "base_models_only_no_cbam": True,
        "zero_stage2_retraining": True,
        "eval_device": dev,
        "eval_gpu_name": gpu_name,
        "eval_device_label": dev_label,
        "dataset": ds_name,
        "num_eval_images": len(val_gt),
        "species_mapping": {
            "num_disease_classes": 27,
            "num_species": num_species,
            "species_names": species_names,
            "class_to_species_name": mapping["class_to_species_name"],
            "species_to_class_names": mapping["species_to_class_names"],
        },
        "species_dataset_info": sp_ds_info,
        "stage1_species_val_metrics": stage1_species_metrics,
        "oracle_cross_species_diagnostics": oracle_cross_species,
        "detection_results": det_rows,
        "cross_species_error_breakdown": cross_species_by_model,
        "paired_bootstrap_map50": {
            "per_model_ci": boot_ci,
            "pairwise": pairwise_boot,
        },
        "go_no_go_decision": go_no_go,
    }
    atomic_write_json(out_json, summary_doc)

    print("\n📊 KẾT QUẢ THĂM DÒ CỔNG GO/NO-GO H6 — C2_hier (PlantDoc VAL, 100% Base Models):")
    print(df_out.to_string(index=False))
    print(
        f"\n🧭 PHÁN QUYẾT H6 GO/NO-GO: {go_no_go['verdict']} | "
        f"Best={best_hier_key} (mAP@50={go_no_go['best_c2_hier_mAP50_%']:.2f}%, "
        f"Δ vs A={go_no_go['delta_vs_A_YOLO12n_pp']:+.2f} pp [p={go_no_go['p_val_vs_A']:.4g}], "
        f"Δ vs B={go_no_go['delta_vs_B_YOLO12s_pp']:+.2f} pp [p={go_no_go['p_val_vs_B']:.4g}], "
        f"Δ vs C2_bg={go_no_go['delta_vs_C2_bg_pp']:+.2f} pp [p={go_no_go['p_val_vs_C2_bg']:.4g}]) | "
        f"Oracle Cross-Species: {go_no_go['oracle_cross_species_share_before_%']:.2f}% -> "
        f"{go_no_go['oracle_cross_species_share_after_%']:.2f}%."
    )
    print(f"💾 Đã lưu báo cáo tại: {out_json} và {out_csv}")
    return summary_doc


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run standalone H6 Go/No-Go Probe: C2_hier (13-Species YOLO12n + Zero-Retrain C2_bg EffNet-B0) on PlantDoc VAL."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pad-ratio", type=float, default=0.25)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--recompute-eval", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_c2_hier_go_no_go_probe(
        seed=args.seed,
        pad_ratio=args.pad_ratio,
        smoke_test=args.smoke_test,
        eval_test=False,
        resume=not args.no_resume,
        recompute_eval=args.recompute_eval,
    )
