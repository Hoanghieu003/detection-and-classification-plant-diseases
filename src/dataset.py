"""Dataset preparation, leakage auditing (SHA-256 + dHash), crop extraction & PyTorch datasets.

CRITICAL POLICY:
- Train/val/test split logic for PlantDoc, TomatoVillage, and CoffeeLeafCO is preserved
  verbatim from the baseline benchmark to ensure fair comparison with prior literature.
- On PlantDoc, the 10 exact SHA-256 train-test duplicate pairs are recorded in
  `duplicates_train_test.csv` and excluded ONLY in the parallel Clean Test report
  inside `src/eval.py` (never modifying the official training split).
"""

from collections import Counter, defaultdict
import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import zipfile

import cv2
import numpy as np
import pandas as pd
from PIL import Image as PILImage
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms
import yaml

from .config import DATASET_SPLIT_SEED, atomic_write_json

_VALID_IMG_EXTS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class SplitSeedMismatchError(RuntimeError):
    """Raised when a cached dataset split on SSD lacks or mismatches `DATASET_SPLIT_SEED`."""


def compute_split_fingerprints(mc_root: str) -> Dict[str, str]:
    """Compute SHA-256 fingerprint of the sorted image filename + file-content SHA-256 list per split."""
    fingerprints: Dict[str, str] = {}
    for sp in ("train", "val", "test"):
        img_dir = os.path.join(mc_root, "images", sp)
        entries: List[str] = []
        if os.path.isdir(img_dir):
            for fname in sorted(os.listdir(img_dir)):
                p = os.path.join(img_dir, fname)
                if os.path.isfile(p) and os.path.splitext(fname)[1].lower() in _VALID_IMG_EXTS:
                    entries.append(f"{fname}:{compute_sha256(p)}")
        fingerprints[sp] = hashlib.sha256("\n".join(entries).encode("utf-8")).hexdigest()
    return fingerprints


def is_dataset_ready(datasets_dir: str, name: str) -> bool:
    ds_root = os.path.join(datasets_dir, name)
    required = [
        os.path.join(ds_root, "dataset_summary.json"),
        os.path.join(ds_root, "multiclass", "data.yaml"),
        os.path.join(ds_root, "stage1_1class", "data.yaml"),
        os.path.join(ds_root, "stage2_crops", "test_manifest.json"),
        os.path.join(ds_root, "whole_image_cls", "test_manifest.json"),
    ]
    return all(os.path.exists(p) for p in required)


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(img_bgr: np.ndarray) -> int:
    """Compute 64-bit difference perceptual hash (dHash) for near-duplicate detection."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff = (resized[:, 1:] > resized[:, :-1]).flatten()
    val = 0
    for b in diff:
        val = (val << 1) | int(b)
    return val


def audit_split_leakage(mc_root: str, near_hamming_thr: int = 4) -> Dict[str, Any]:
    """Audit exact (SHA-256) and near-duplicate (dHash Hamming <= thr) overlap across splits."""
    split_hashes: Dict[str, List[Tuple[str, str, int]]] = {}
    for sp in ["train", "val", "test"]:
        img_dir = os.path.join(mc_root, "images", sp)
        entries: List[Tuple[str, str, int]] = []
        if os.path.isdir(img_dir):
            for fname in sorted(os.listdir(img_dir)):
                p = os.path.join(img_dir, fname)
                img = cv2.imread(p)
                if img is None:
                    continue
                entries.append((fname, compute_sha256(p), compute_dhash64(img)))
        split_hashes[sp] = entries

    audit: Dict[str, Any] = {"near_hamming_thr": near_hamming_thr, "cross_split": {}}
    for s1, s2 in [("train", "val"), ("train", "test"), ("val", "test")]:
        sh1 = {e[1] for e in split_hashes[s1]}
        sh2 = {e[1] for e in split_hashes[s2]}
        dh1 = [e[2] for e in split_hashes[s1]]
        dh2 = [e[2] for e in split_hashes[s2]]
        dh1_set = set(dh1)
        d0_cnt = sum(1 for h in dh2 if h in dh1_set)
        near_imgs = 0
        for h2 in dh2:
            if any((h1 ^ h2).bit_count() <= near_hamming_thr for h1 in dh1):
                near_imgs += 1
        audit["cross_split"][f"{s1}_vs_{s2}"] = {
            "exact_sha256": len(sh1 & sh2),
            "dhash_eq0_in_second": d0_cnt,
            "dhash_le_thr_in_second": near_imgs,
        }
    return audit


def print_leakage_audit(name: str, audit: Dict[str, Any]) -> None:
    cs = audit["cross_split"]
    thr = audit["near_hamming_thr"]
    parts = []
    for k in ["train_vs_val", "train_vs_test", "val_vs_test"]:
        v = cs[k]
        parts.append(
            f"{k}(sha={v['exact_sha256']}, dhash0={v['dhash_eq0_in_second']}, "
            f"dhash<={thr}={v['dhash_le_thr_in_second']})"
        )
    print(f"   🔍 [{name}] Kiểm tra trùng ảnh (SHA-256 + dHash): " + " | ".join(parts))


def export_train_test_duplicates_csv(
    mc_root: str,
    dataset_name: str,
    out_csv: str,
    orig_name_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    """Find exact SHA-256 train-test duplicate pairs and write them to CSV."""
    train_by_sha: Dict[str, List[str]] = defaultdict(list)
    train_dir = os.path.join(mc_root, "images", "train")
    test_dir = os.path.join(mc_root, "images", "test")

    for fname in sorted(os.listdir(train_dir)):
        p = os.path.join(train_dir, fname)
        if os.path.isfile(p):
            train_by_sha[compute_sha256(p)].append(f"images/train/{fname}")

    rows: List[Dict[str, str]] = []
    for fname in sorted(os.listdir(test_dir)):
        p = os.path.join(test_dir, fname)
        if not os.path.isfile(p):
            continue
        sha = compute_sha256(p)
        if sha in train_by_sha:
            test_rel = f"images/test/{fname}"
            for train_rel in train_by_sha[sha]:
                rows.append(
                    {
                        "dataset": dataset_name,
                        "train_path": train_rel,
                        "test_path": test_rel,
                        "train_orig_filenames": (orig_name_map or {}).get(train_rel, os.path.basename(train_rel)),
                        "test_orig_filenames": (orig_name_map or {}).get(test_rel, os.path.basename(test_rel)),
                        "sha256": sha,
                    }
                )

    parent = os.path.dirname(out_csv)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fieldnames = [
        "dataset",
        "train_path",
        "test_path",
        "train_orig_filenames",
        "test_orig_filenames",
        "sha256",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def load_duplicate_test_exclusions(
    duplicates_csv: Optional[str],
    dataset_name: str,
) -> Dict[str, Any]:
    """Load exact train-test duplicate entries for a given dataset from `duplicates_train_test.csv`.

    Returns sets of relative `test_path`, `test_basename`, and `sha256` hashes so `eval.py`
    can reliably construct the Clean Test subset without altering the training split.
    """
    result: Dict[str, Any] = {
        "csv_path": duplicates_csv,
        "dataset": dataset_name,
        "test_paths": set(),
        "test_basenames": set(),
        "sha256s": set(),
        "rows": [],
    }
    if not duplicates_csv or not os.path.exists(duplicates_csv):
        return result

    with open(duplicates_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_ds = (row.get("dataset") or "").strip()
            if row_ds and row_ds.lower() != dataset_name.strip().lower():
                continue
            test_path = (row.get("test_path") or "").strip().replace("\\", "/")
            sha = (row.get("sha256") or "").strip().lower()
            if test_path:
                result["test_paths"].add(test_path)
                result["test_basenames"].add(os.path.basename(test_path))
            if sha:
                result["sha256s"].add(sha)
            result["rows"].append(row)
    return result


def load_cached_dataset_stats(
    datasets_dir: str,
    name: str,
    expected_split_seed: int = DATASET_SPLIT_SEED,
    strict: bool = True,
    verify_fingerprints: bool = True,
) -> Dict[str, Any]:
    """Load and validate cached `dataset_summary.json` on local SSD.

    P0-0 guarantee: Strictly enforces `split_seed == DATASET_SPLIT_SEED` (`42`) and `expected_split_seed == 42`.
    Never returns cached stats from a different or missing `split_seed` (raises `SplitSeedMismatchError`,
    which is a `RuntimeError`).
    """
    ds_root = os.path.join(datasets_dir, name)
    summary_p = os.path.join(ds_root, "dataset_summary.json")
    with open(summary_p, "r", encoding="utf-8") as f:
        stats = json.load(f)

    if int(expected_split_seed) != DATASET_SPLIT_SEED:
        msg = (
            f"[{name}] Yêu cầu expected_split_seed={expected_split_seed} != "
            f"DATASET_SPLIT_SEED={DATASET_SPLIT_SEED} (cấm dùng split của seed khác 42)!"
        )
        print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
        raise SplitSeedMismatchError(msg)

    raw_split_seed = stats.get("split_seed")
    if raw_split_seed is None:
        msg = (
            f"[{name}] {summary_p} thiếu trường 'split_seed' (yêu cầu DATASET_SPLIT_SEED="
            f"{DATASET_SPLIT_SEED}) — từ chối tái sử dụng split chưa xác thực!"
        )
        print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
        raise SplitSeedMismatchError(msg)

    try:
        cached_split_seed = int(raw_split_seed)
    except (TypeError, ValueError) as e:
        msg = f"[{name}] Trường 'split_seed' không hợp lệ trong {summary_p}: {raw_split_seed!r}"
        print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
        raise SplitSeedMismatchError(msg) from e

    if cached_split_seed != DATASET_SPLIT_SEED or cached_split_seed != int(expected_split_seed):
        msg = (
            f"[{name}] Lệch split_seed trong {summary_p}: cached split_seed={cached_split_seed} != "
            f"DATASET_SPLIT_SEED={DATASET_SPLIT_SEED} — tuyệt đối không tái sử dụng split của seed khác!"
        )
        print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
        raise SplitSeedMismatchError(msg)

    mc_root = os.path.join(ds_root, "multiclass")
    updated_summary = False
    if os.path.isdir(mc_root):
        cached_fps = stats.get("split_fingerprints")
        if not isinstance(cached_fps, dict) or not all(
            sp in cached_fps for sp in ("train", "val", "test")
        ):
            stats["split_fingerprints"] = compute_split_fingerprints(mc_root)
            updated_summary = True
        elif verify_fingerprints:
            actual_fps = compute_split_fingerprints(mc_root)
            for sp in ("train", "val", "test"):
                if cached_fps.get(sp) != actual_fps.get(sp):
                    msg = (
                        f"[{name}] Lệch SHA-256 split_fingerprints[{sp!r}] tại {mc_root}: "
                        f"summary={str(cached_fps.get(sp))[:12]}... != disk={actual_fps.get(sp, '')[:12]}...!"
                    )
                    print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
                    raise SplitSeedMismatchError(msg)

    if "leakage_audit" not in stats and os.path.isdir(mc_root):
        stats["leakage_audit"] = audit_split_leakage(mc_root)
        updated_summary = True
    if updated_summary:
        atomic_write_json(summary_p, stats)

    print(
        f"⏭️ [{name}] Đã chuẩn hóa sẵn trên SSD cục bộ (RESUME=True, split_seed={cached_split_seed}) "
        f"— bỏ qua bước tạo lại."
    )
    for sp, st in stats["splits"].items():
        print(
            f"   • {sp:5s}: {st['images']:4d} imgs ({st['background_only_images']:3d} bg) | "
            f"{st['boxes']:5d} boxes | {st['stage2_crops']:5d} crops | "
            f"{st['single_disease_images']:4d} single-cls imgs | {st['present_classes']}/{stats['num_classes']} classes"
        )
    if "leakage_audit" in stats:
        print_leakage_audit(name, stats["leakage_audit"])
    return stats


def _try_resume_cached_benchmark(
    datasets_dir: str,
    name: str,
    seed: int = DATASET_SPLIT_SEED,
    resume: bool = True,
    force_rebuild: bool = False,
    strict: bool = False,
) -> Optional[Dict[str, Any]]:
    """Validate cached SSD dataset split; auto-trigger rebuild on `split_seed != 42` (or raise if `strict=True`)."""
    if int(seed) != DATASET_SPLIT_SEED:
        msg = (
            f"[{name}] Nhận split seed={seed} != DATASET_SPLIT_SEED={DATASET_SPLIT_SEED} "
            f"(split dữ liệu phải khóa cố định ở seed={DATASET_SPLIT_SEED})."
        )
        print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
        if strict:
            raise SplitSeedMismatchError(msg)

    if not resume or force_rebuild:
        return None

    ds_root = os.path.join(datasets_dir, name)
    summary_p = os.path.join(ds_root, "dataset_summary.json")
    if not is_dataset_ready(datasets_dir, name):
        if os.path.isfile(summary_p):
            try:
                with open(summary_p, "r", encoding="utf-8") as f:
                    partial_stats = json.load(f)
            except Exception as e:
                if strict:
                    raise RuntimeError(f"Corrupt dataset_summary.json at {summary_p}: {e}") from e
                partial_stats = {}
            p_seed = partial_stats.get("split_seed")
            if p_seed is None or int(p_seed) != DATASET_SPLIT_SEED or int(p_seed) != int(seed):
                msg = (
                    f"[{name}] Phát hiện {summary_p} (chưa hoàn chỉnh) có split_seed={p_seed!r} "
                    f"!= DATASET_SPLIT_SEED={DATASET_SPLIT_SEED}."
                )
                print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
                if strict:
                    raise SplitSeedMismatchError(msg)
        return None

    try:
        return load_cached_dataset_stats(
            datasets_dir,
            name,
            expected_split_seed=int(seed),
            strict=True,
        )
    except SplitSeedMismatchError as err:
        if strict:
            raise
        print(
            f"⚠️ [P0-0 SPLIT-SEED GUARD] {err} -> Tự động bật force_rebuild=True để tạo lại "
            f"[{name}] theo seed={seed}!"
        )
        return None


def stratified_image_split(
    image_records: List[Dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = DATASET_SPLIT_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Image-level stratified split by rarest class in image (prevents crop leakage across splits)."""
    cls_freq = Counter()
    for rec in image_records:
        for box in rec["boxes"]:
            cls_freq[box[0]] += 1

    strat_labels = []
    for rec in image_records:
        if not rec["boxes"]:
            strat_labels.append(-1)
        else:
            rarest = min((b[0] for b in rec["boxes"]), key=lambda c: cls_freq[c])
            strat_labels.append(rarest)

    label_counts = Counter(strat_labels)
    safe_labels = [lbl if label_counts[lbl] >= 2 else -2 for lbl in strat_labels]
    if Counter(safe_labels).get(-2, 0) < 2:
        safe_labels = [lbl if label_counts[lbl] >= 2 else strat_labels[0] for lbl in strat_labels]

    idx = np.arange(len(image_records))
    try:
        tr_idx, va_idx = train_test_split(
            idx, test_size=val_ratio, random_state=seed, stratify=safe_labels
        )
    except ValueError:
        tr_idx, va_idx = train_test_split(idx, test_size=val_ratio, random_state=seed)

    return [image_records[i] for i in tr_idx], [image_records[i] for i in va_idx]


def build_standardized_benchmark(
    datasets_dir: str,
    name: str,
    class_names: List[str],
    splits_records: Dict[str, List[Dict[str, Any]]],
    pad_ratio: float = 0.08,
    min_crop_px: int = 16,
    split_seed: int = DATASET_SPLIT_SEED,
) -> Dict[str, Any]:
    """Build unified directory structure for 1-Stage, Stage 1 (1-class), Stage 2 crops & Whole-Image."""
    ds_root = os.path.join(datasets_dir, name)
    if os.path.exists(ds_root):
        shutil.rmtree(ds_root)

    mc_root = os.path.join(ds_root, "multiclass")
    s1_root = os.path.join(ds_root, "stage1_1class")
    s2_root = os.path.join(ds_root, "stage2_crops")
    wi_root = os.path.join(ds_root, "whole_image_cls")

    split_paths = {
        sp: {os.path.realpath(r["img_path"]) for r in recs}
        for sp, recs in splits_records.items()
    }
    assert len(split_paths["train"] & split_paths["val"]) == 0, f"[{name}] Data leakage train/val!"
    assert len(split_paths["train"] & split_paths["test"]) == 0, f"[{name}] Data leakage train/test!"
    assert len(split_paths["val"] & split_paths["test"]) == 0, f"[{name}] Data leakage val/test!"

    stats: Dict[str, Any] = {
        "dataset": name,
        "split_seed": int(split_seed),
        "num_classes": len(class_names),
        "class_names": class_names,
        "splits": {},
    }

    for split in ["train", "val", "test"]:
        recs = splits_records[split]
        mc_img_dir = os.path.join(mc_root, "images", split)
        mc_lbl_dir = os.path.join(mc_root, "labels", split)
        s1_img_dir = os.path.join(s1_root, "images", split)
        s1_lbl_dir = os.path.join(s1_root, "labels", split)
        os.makedirs(mc_img_dir, exist_ok=True)
        os.makedirs(mc_lbl_dir, exist_ok=True)
        os.makedirs(s1_img_dir, exist_ok=True)
        os.makedirs(s1_lbl_dir, exist_ok=True)

        n_imgs, n_bg_imgs, n_boxes, n_crops, n_wi = 0, 0, 0, 0, 0
        cls_box_counts = Counter()
        crop_manifest = []
        wi_manifest = []

        for i, rec in enumerate(recs):
            src_img = rec["img_path"]
            img = cv2.imread(src_img)
            if img is None:
                continue
            h, w = img.shape[:2]
            if h < 16 or w < 16:
                continue

            ext = os.path.splitext(src_img)[1].lower()
            if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
                ext = ".jpg"
            stem = f"{name}_{split}_{i:05d}"
            dst_mc_img = os.path.join(mc_img_dir, stem + ext)
            dst_s1_img = os.path.join(s1_img_dir, stem + ext)

            shutil.copy2(src_img, dst_mc_img)
            os.symlink(dst_mc_img, dst_s1_img)
            n_imgs += 1

            mc_lines, s1_lines = [], []
            valid_boxes = []
            for (cid, x1, y1, x2, y2) in rec["boxes"]:
                if cid < 0 or cid >= len(class_names):
                    continue
                x1c, y1c = max(0.0, min(float(w), x1)), max(0.0, min(float(h), y1))
                x2c, y2c = max(0.0, min(float(w), x2)), max(0.0, min(float(h), y2))
                bw, bh = x2c - x1c, y2c - y1c
                if bw < 4.0 or bh < 4.0:
                    continue
                cx = (x1c + x2c) / 2.0 / w
                cy = (y1c + y2c) / 2.0 / h
                nw = bw / w
                nh = bh / h
                mc_lines.append(f"{cid} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                s1_lines.append(f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                valid_boxes.append((cid, x1c, y1c, x2c, y2c))
                cls_box_counts[cid] += 1
                n_boxes += 1

            if len(valid_boxes) == 0:
                n_bg_imgs += 1

            with open(os.path.join(mc_lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(mc_lines))
            with open(os.path.join(s1_lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
                f.write("\n".join(s1_lines))

            for b_idx, (cid, x1c, y1c, x2c, y2c) in enumerate(valid_boxes):
                bw, bh = x2c - x1c, y2c - y1c
                px, py = bw * pad_ratio, bh * pad_ratio
                cx1 = max(0, int(round(x1c - px)))
                cy1 = max(0, int(round(y1c - py)))
                cx2 = min(w, int(round(x2c + px)))
                cy2 = min(h, int(round(y2c + py)))
                crop = img[cy1:cy2, cx1:cx2]
                if crop.shape[0] >= min_crop_px and crop.shape[1] >= min_crop_px:
                    cls_dir = os.path.join(s2_root, split, f"{cid:02d}_{class_names[cid]}")
                    os.makedirs(cls_dir, exist_ok=True)
                    crop_path = os.path.join(cls_dir, f"{stem}_b{b_idx:03d}.jpg")
                    cv2.imwrite(crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    crop_manifest.append(
                        {
                            "path": crop_path,
                            "label": cid,
                            "source_image": dst_mc_img,
                            "box": [x1c, y1c, x2c, y2c],
                        }
                    )
                    n_crops += 1

            unique_cids = sorted(set(b[0] for b in valid_boxes))
            if len(unique_cids) == 1:
                cid = unique_cids[0]
                wi_manifest.append(
                    {"path": dst_mc_img, "label": cid, "num_boxes": len(valid_boxes)}
                )
                n_wi += 1

        os.makedirs(s2_root, exist_ok=True)
        os.makedirs(wi_root, exist_ok=True)
        with open(os.path.join(s2_root, f"{split}_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(crop_manifest, f)
        with open(os.path.join(wi_root, f"{split}_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(wi_manifest, f)

        stats["splits"][split] = {
            "images": n_imgs,
            "background_only_images": n_bg_imgs,
            "boxes": n_boxes,
            "stage2_crops": n_crops,
            "single_disease_images": n_wi,
            "present_classes": len(cls_box_counts),
        }

    mc_yaml = {
        "path": mc_root,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": {i: c for i, c in enumerate(class_names)},
    }
    with open(os.path.join(mc_root, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(mc_yaml, f, sort_keys=False)

    s1_yaml = {
        "path": s1_root,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": {0: "plant_region"},
    }
    with open(os.path.join(s1_root, "data.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(s1_yaml, f, sort_keys=False)

    stats["split_fingerprints"] = compute_split_fingerprints(mc_root)
    stats["leakage_audit"] = audit_split_leakage(mc_root)
    atomic_write_json(os.path.join(ds_root, "dataset_summary.json"), stats)

    print(
        f"\n✅ [{name}] Chuẩn hóa xong (split_seed={int(split_seed)}; không chèn ảnh đen giả; "
        f"kiểm tra trùng ảnh bằng SHA-256 + dHash):"
    )
    for sp, st in stats["splits"].items():
        print(
            f"   • {sp:5s}: {st['images']:4d} imgs ({st['background_only_images']:3d} bg) | "
            f"{st['boxes']:5d} boxes | {st['stage2_crops']:5d} crops | "
            f"{st['single_disease_images']:4d} single-cls imgs | {st['present_classes']}/{len(class_names)} classes"
        )
    print_leakage_audit(name, stats["leakage_audit"])
    return stats


def prepare_plantdoc(
    datasets_dir: str,
    raw_dir: str,
    seed: int = DATASET_SPLIT_SEED,
    resume: bool = True,
    force_rebuild: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """Prepare PlantDoc (Singh et al., ACM IKDD CoDS-COMAD 2020) preserving original TRAIN/TEST split."""
    cached = _try_resume_cached_benchmark(
        datasets_dir,
        "PlantDoc",
        seed=seed,
        resume=resume,
        force_rebuild=force_rebuild,
        strict=strict,
    )
    if cached is not None:
        return cached

    repo_dir = os.path.join(raw_dir, "PlantDoc-Object-Detection-Dataset")
    if not os.path.exists(repo_dir):
        print("📦 [1/3] Đang tải PlantDoc (Official GitHub: pratikkayal/PlantDoc-Object-Detection-Dataset)...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "-q",
                "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git",
                repo_dir,
            ],
            check=True,
        )

    train_df = pd.read_csv(os.path.join(repo_dir, "train_labels.csv"))
    test_df = pd.read_csv(os.path.join(repo_dir, "test_labels.csv"))

    def parse_split(df, folder, class_to_id=None):
        by_img = defaultdict(list)
        for _, row in df.iterrows():
            fname = str(row["filename"])
            img_path = os.path.join(repo_dir, folder, fname)
            if not os.path.exists(img_path):
                continue
            cname = str(row["class"]).strip()
            if class_to_id is not None and cname not in class_to_id:
                continue
            x1, y1, x2, y2 = (
                float(row["xmin"]),
                float(row["ymin"]),
                float(row["xmax"]),
                float(row["ymax"]),
            )
            if x2 > x1 and y2 > y1:
                by_img[img_path].append((cname, x1, y1, x2, y2))
        return by_img

    raw_train = parse_split(train_df, "TRAIN")
    raw_test_all = parse_split(test_df, "TEST")
    train_cls_counts = Counter(b[0] for boxes in raw_train.values() for b in boxes)
    test_cls_counts = Counter(b[0] for boxes in raw_test_all.values() for b in boxes)
    valid_classes = sorted(
        [c for c, cnt in train_cls_counts.items() if cnt >= 5 and test_cls_counts.get(c, 0) >= 1]
    )
    clean_names = [c.replace(" ", "_").replace("/", "_") for c in valid_classes]
    cls_to_id = {c: i for i, c in enumerate(valid_classes)}

    raw_test = parse_split(test_df, "TEST", class_to_id=cls_to_id)

    train_all_recs = [
        {
            "img_path": p,
            "boxes": [(cls_to_id[b[0]], b[1], b[2], b[3], b[4]) for b in bs if b[0] in cls_to_id],
        }
        for p, bs in sorted(raw_train.items())
    ]
    train_all_recs = [r for r in train_all_recs if len(r["boxes"]) > 0]
    test_recs = [
        {
            "img_path": p,
            "boxes": [(cls_to_id[b[0]], b[1], b[2], b[3], b[4]) for b in bs if b[0] in cls_to_id],
        }
        for p, bs in sorted(raw_test.items())
    ]
    test_recs = [r for r in test_recs if len(r["boxes"]) > 0]

    train_recs, val_recs = stratified_image_split(train_all_recs, val_ratio=0.15, seed=seed)
    return build_standardized_benchmark(
        datasets_dir,
        "PlantDoc",
        clean_names,
        {"train": train_recs, "val": val_recs, "test": test_recs},
        split_seed=int(seed),
    )


def prepare_tomato_village(
    datasets_dir: str,
    raw_dir: str,
    seed: int = DATASET_SPLIT_SEED,
    resume: bool = True,
    force_rebuild: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """Prepare Tomato-Village Variant-c removing offline `_aug*` copies before 70/15/15 split."""
    cached = _try_resume_cached_benchmark(
        datasets_dir,
        "TomatoVillage",
        seed=seed,
        resume=resume,
        force_rebuild=force_rebuild,
        strict=strict,
    )
    if cached is not None:
        return cached

    repo_dir = os.path.join(raw_dir, "Tomato-Village")
    if not os.path.exists(repo_dir):
        print("📦 [2/3] Đang tải Tomato-Village Variant-c (Official GitHub sparse checkout)...")
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "--filter=blob:none",
                "--sparse",
                "-q",
                "https://github.com/mamta-joshi-gehlot/Tomato-Village.git",
                repo_dir,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", repo_dir, "sparse-checkout", "set", "Variant-c(Object Detection)"],
            check=True,
        )

    vc_dir = os.path.join(repo_dir, "Variant-c(Object Detection)")
    raw_id_to_name = {
        0: "Early_blight",
        1: "Healthy",
        2: "Late_blight",
        3: "Leaf_Miner",
        4: "Magnesium_Deficiency",
        5: "Nitrogen_Deficiency",
        6: "Potassium_Deficiency",
        7: "Spotted_Wilt_Virus",
    }

    all_orig_recs = []
    seen_stems = set()
    active_raw_ids = set()
    for split_dir in ["train", "val"]:
        img_dir = os.path.join(vc_dir, split_dir, "images")
        lbl_dir = os.path.join(vc_dir, split_dir, "yolo")
        for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
            fname = os.path.basename(img_path)
            if "_aug" in fname.lower():
                continue
            if os.path.splitext(fname)[1].lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            stem = os.path.splitext(fname)[0]
            if stem in seen_stems:
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            boxes = []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cid = int(float(parts[0]))
                            cx, cy, bw, bh = map(float, parts[1:5])
                            if cid in raw_id_to_name and bw > 0 and bh > 0:
                                boxes.append(
                                    (
                                        cid,
                                        (cx - bw / 2) * w,
                                        (cy - bh / 2) * h,
                                        (cx + bw / 2) * w,
                                        (cy + bh / 2) * h,
                                    )
                                )
                                active_raw_ids.add(cid)
            if boxes:
                seen_stems.add(stem)
                all_orig_recs.append({"img_path": img_path, "boxes": boxes})

    sorted_active = sorted(active_raw_ids)
    remap = {old_id: new_id for new_id, old_id in enumerate(sorted_active)}
    class_names = [raw_id_to_name[old_id] for old_id in sorted_active]
    for rec in all_orig_recs:
        rec["boxes"] = [(remap[b[0]], b[1], b[2], b[3], b[4]) for b in rec["boxes"]]

    print(
        f"   🧹 Tomato-Village: Đã lọc giữ {len(all_orig_recs)} ảnh gốc duy nhất "
        f"(loại bỏ toàn bộ _aug* gây leakage), {len(class_names)} lớp hoạt động."
    )
    train_val_recs, test_recs = stratified_image_split(all_orig_recs, val_ratio=0.15, seed=seed)
    train_recs, val_recs = stratified_image_split(train_val_recs, val_ratio=0.15 / 0.85, seed=seed)
    return build_standardized_benchmark(
        datasets_dir,
        "TomatoVillage",
        class_names,
        {"train": train_recs, "val": val_recs, "test": test_recs},
        split_seed=int(seed),
    )


def prepare_coffeeleaf_co(
    datasets_dir: str,
    raw_dir: str,
    seed: int = DATASET_SPLIT_SEED,
    resume: bool = True,
    force_rebuild: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """Prepare CoffeeLeaf-CO / DECAFIA v2.1.0 preserving official grouped splits."""
    cached = _try_resume_cached_benchmark(
        datasets_dir,
        "CoffeeLeafCO",
        seed=seed,
        resume=resume,
        force_rebuild=force_rebuild,
        strict=strict,
    )
    if cached is not None:
        return cached

    extract_dir = os.path.join(raw_dir, "CoffeeLeaf-CO")
    zip_path = os.path.join(raw_dir, "CoffeeLeaf-CO_v2.1.0_data.zip")
    if not os.path.exists(extract_dir):
        if not os.path.exists(zip_path):
            drive_cached_zip = "/content/drive/MyDrive/two_stage_benchmark/datasets/CoffeeLeaf-CO_v2.1.0_data.zip"
            if os.path.exists(drive_cached_zip):
                print("📦 [3/3] Sao chép CoffeeLeaf-CO_v2.1.0_data.zip từ Google Drive cache sang SSD cục bộ...")
                os.makedirs(raw_dir, exist_ok=True)
                shutil.copy2(drive_cached_zip, zip_path)
            else:
                print("📦 [3/3] Đang tải CoffeeLeaf-CO v2.1.0 từ Zenodo (167 MB, có split theo nhóm chống leakage)...")
                subprocess.run(
                    [
                        "curl",
                        "-sL",
                        "-o",
                        zip_path,
                        "https://zenodo.org/records/24691602/files/CoffeeLeaf-CO_v2.1.0_data.zip?download=1",
                    ],
                    check=True,
                )
        os.makedirs(extract_dir, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    root_candidates = glob.glob(os.path.join(extract_dir, "**/train.txt"), recursive=True)
    assert len(root_candidates) > 0, "Không tìm thấy train.txt trong CoffeeLeaf-CO!"
    co_root = os.path.dirname(root_candidates[0])
    class_names = ["Roya_Rust", "Coco_Weevil", "Minador_LeafMiner"]

    def load_split_txt(txt_name):
        recs = []
        with open(os.path.join(co_root, txt_name), "r", encoding="utf-8") as f:
            entries = [line.strip() for line in f if line.strip()]
        for entry in entries:
            rel = entry.lstrip("./")
            img_path = os.path.join(co_root, rel)
            if not os.path.exists(img_path):
                img_path = os.path.join(co_root, "images", os.path.basename(entry))
            if not os.path.exists(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(co_root, "labels", stem + ".txt")
            boxes = []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            cid = int(float(parts[0]))
                            cx, cy, bw, bh = map(float, parts[1:5])
                            if 0 <= cid < len(class_names) and bw > 0 and bh > 0:
                                boxes.append(
                                    (
                                        cid,
                                        (cx - bw / 2) * w,
                                        (cy - bh / 2) * h,
                                        (cx + bw / 2) * w,
                                        (cy + bh / 2) * h,
                                    )
                                )
            recs.append({"img_path": img_path, "boxes": boxes})
        return recs

    splits = {
        "train": load_split_txt("train.txt"),
        "val": load_split_txt("val.txt"),
        "test": load_split_txt("test.txt"),
    }
    return build_standardized_benchmark(
        datasets_dir, "CoffeeLeafCO", class_names, splits, split_seed=int(seed)
    )


def prepare_fieldplant(
    datasets_dir: str,
    raw_dir: str,
    api_key: str,
    seed: int = DATASET_SPLIT_SEED,
    resume: bool = True,
    force_rebuild: bool = False,
    strict: bool = False,
) -> Dict[str, Any]:
    """Optional FieldPlant (IEEE Access 2023) preparation via Roboflow (API key never logged)."""
    cached = _try_resume_cached_benchmark(
        datasets_dir,
        "FieldPlant",
        seed=seed,
        resume=resume,
        force_rebuild=force_rebuild,
        strict=strict,
    )
    if cached is not None:
        return cached

    import roboflow

    rf = roboflow.Roboflow(api_key=api_key)
    fp_ds = (
        rf.workspace("plant-disease-detection")
        .project("fieldplant")
        .version(11)
        .download("yolov8", location=os.path.join(raw_dir, "FieldPlant"))
    )
    with open(os.path.join(fp_ds.location, "data.yaml"), "r", encoding="utf-8") as f:
        fp_cfg = yaml.safe_load(f)
    fp_names = [str(c).replace(" ", "_").replace("/", "_") for c in fp_cfg["names"]]

    def load_rf_split(split_name):
        img_dir = os.path.join(fp_ds.location, split_name, "images")
        lbl_dir = os.path.join(fp_ds.location, split_name, "labels")
        recs = []
        for img_path in sorted(glob.glob(os.path.join(img_dir, "*"))):
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            stem = os.path.splitext(os.path.basename(img_path))[0]
            lbl_path = os.path.join(lbl_dir, stem + ".txt")
            boxes = []
            if os.path.exists(lbl_path):
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    for line in lf:
                        p = line.strip().split()
                        if len(p) >= 5:
                            cid = int(float(p[0]))
                            cx, cy, bw, bh = map(float, p[1:5])
                            boxes.append(
                                (
                                    cid,
                                    (cx - bw / 2) * w,
                                    (cy - bh / 2) * h,
                                    (cx + bw / 2) * w,
                                    (cy + bh / 2) * h,
                                )
                            )
            if boxes:
                recs.append({"img_path": img_path, "boxes": boxes})
        return recs

    return build_standardized_benchmark(
        datasets_dir,
        "FieldPlant",
        fp_names,
        {
            "train": load_rf_split("train"),
            "val": load_rf_split("valid"),
            "test": load_rf_split("test"),
        },
        split_seed=int(seed),
    )


def prepare_all_benchmarks(
    datasets_dir: str,
    raw_dir: str,
    seed: int = DATASET_SPLIT_SEED,
    resume: bool = True,
    force_rebuild: bool = False,
    enable_fieldplant: bool = False,
    roboflow_api_key: Optional[str] = None,
    strict: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """Prepare the 3 core peer-reviewed benchmarks (plus optional FieldPlant) locked to `DATASET_SPLIT_SEED`."""
    if int(seed) != DATASET_SPLIT_SEED:
        msg = (
            f"prepare_all_benchmarks nhận seed={seed} != DATASET_SPLIT_SEED={DATASET_SPLIT_SEED}! "
            f"Seed chia dữ liệu luôn cố định ở {DATASET_SPLIT_SEED}."
        )
        print(f"⚠️ [P0-0 SPLIT-SEED GUARD] {msg}")
        if strict:
            raise SplitSeedMismatchError(msg)
    os.makedirs(raw_dir, exist_ok=True)
    stats = {
        "PlantDoc": prepare_plantdoc(
            datasets_dir,
            raw_dir,
            seed=seed,
            resume=resume,
            force_rebuild=force_rebuild,
            strict=strict,
        ),
        "TomatoVillage": prepare_tomato_village(
            datasets_dir,
            raw_dir,
            seed=seed,
            resume=resume,
            force_rebuild=force_rebuild,
            strict=strict,
        ),
        "CoffeeLeafCO": prepare_coffeeleaf_co(
            datasets_dir,
            raw_dir,
            seed=seed,
            resume=resume,
            force_rebuild=force_rebuild,
            strict=strict,
        ),
    }
    if enable_fieldplant:
        if not roboflow_api_key:
            raise ValueError("ENABLE_FIELDPLANT=True nhưng chưa cung cấp roboflow_api_key.")
        stats["FieldPlant"] = prepare_fieldplant(
            datasets_dir,
            raw_dir,
            api_key=roboflow_api_key,
            seed=seed,
            resume=resume,
            force_rebuild=force_rebuild,
            strict=strict,
        )
    print("\n🎉 HOÀN TẤT CHUẨN BỊ TOÀN BỘ BỘ DỮ LIỆU UY TÍN!")
    return stats


class ManifestImageDataset(Dataset):
    """PyTorch Dataset backed by a JSON manifest with optional class-balanced subsampling."""

    def __init__(
        self,
        manifest_path: str,
        transform=None,
        max_items: Optional[int] = None,
        seed: int = 42,
        allowed_sources: Optional[Set[str]] = None,
    ):
        with open(manifest_path, "r", encoding="utf-8") as f:
            items = json.load(f)
        if allowed_sources is not None:
            items = [it for it in items if it.get("source_image", it.get("path")) in allowed_sources]
        if max_items is not None and len(items) > max_items:
            rng = np.random.default_rng(seed)
            by_cls = defaultdict(list)
            for it in items:
                by_cls[int(it["label"])].append(it)
            selected = []
            cids = sorted(by_cls.keys())
            per_cls = max(1, max_items // max(1, len(cids)))
            leftover = []
            for c in cids:
                arr = list(by_cls[c])
                rng.shuffle(arr)
                selected.extend(arr[:per_cls])
                leftover.extend(arr[per_cls:])
            if len(selected) < max_items and leftover:
                rng.shuffle(leftover)
                selected.extend(leftover[: max_items - len(selected)])
            items = selected[:max_items]
        self.items = items
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        it = self.items[idx]
        img = PILImage.open(it["path"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, int(it["label"])


def get_cls_transforms(imgsz: int = 224):
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(imgsz, scale=(0.75, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.2),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((imgsz, imgsz)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return train_tf, eval_tf


def load_gt_records(
    mc_root: str,
    split: str = "test",
    max_imgs: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Read ground-truth bounding boxes & labels from standardized YOLO multiclass directory."""
    img_dir = os.path.join(mc_root, "images", split)
    lbl_dir = os.path.join(mc_root, "labels", split)
    records: List[Dict[str, Any]] = []

    for idx, fname in enumerate(sorted(os.listdir(img_dir))):
        if os.path.splitext(fname)[1].lower() not in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
            continue
        img_path = os.path.join(img_dir, fname)
        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(lbl_dir, stem + ".txt")
        boxes, labels = [], []
        if os.path.exists(lbl_path):
            with open(lbl_path, "r", encoding="utf-8") as f:
                for line in f:
                    p = line.strip().split()
                    if len(p) >= 5:
                        cid = int(float(p[0]))
                        cx, cy, bw, bh = map(float, p[1:5])
                        x1 = max(0.0, (cx - bw / 2.0) * w)
                        y1 = max(0.0, (cy - bh / 2.0) * h)
                        x2 = min(float(w), (cx + bw / 2.0) * w)
                        y2 = min(float(h), (cy + bh / 2.0) * h)
                        if x2 > x1 + 1 and y2 > y1 + 1:
                            boxes.append([x1, y1, x2, y2])
                            labels.append(cid)
        records.append(
            {
                "image_id": idx + 1,
                "img_path": img_path,
                "rel_path": f"images/{split}/{fname}",
                "width": w,
                "height": h,
                "boxes": np.array(boxes, dtype=np.float32).reshape(-1, 4),
                "labels": np.array(labels, dtype=np.int64),
            }
        )

    if max_imgs is not None and len(records) > max_imgs:
        rng = np.random.default_rng(seed)
        pos = [r for r in records if len(r["boxes"]) > 0]
        bg = [r for r in records if len(r["boxes"]) == 0]
        rng.shuffle(pos)
        rng.shuffle(bg)
        n_bg = min(len(bg), int(round(max_imgs * len(bg) / len(records))))
        n_pos = min(len(pos), max_imgs - n_bg)
        records = pos[:n_pos] + bg[:n_bg]
        records.sort(key=lambda r: r["image_id"])
    return records
