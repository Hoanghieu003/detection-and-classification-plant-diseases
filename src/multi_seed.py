"""Multi-seed runner (`A, B, C, C2_bg, W, E`), stratified/hierarchical bootstrap & one-shot TEST guard."""

import argparse
from datetime import datetime, timezone
import json
import os
import subprocess
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import torch

from .config import (
    DATASET_SPLIT_SEED,
    DEFAULT_DRIVE_PROJECT_DIR,
    DEFAULT_LOCAL_WORK_DIR,
    WorkspacePaths,
    atomic_write_json,
    build_default_cfg,
    build_workspace_paths,
    set_seed,
)
from .dataset import compute_sha256, prepare_all_benchmarks
from .eval import run_full_benchmark_experiment
from .stage2_ablation import (
    evaluate_stage2_locked_test_for_dataset,
    extract_locked_seed_cfg_from_val_json,
    run_stage2_ablation_for_dataset,
)

PROTECTED_ROOT_SEED: int = 42
RUN0012_VAL_MAP50_PARITY_TOL: float = 1e-3
DEFAULT_SEEDS: Tuple[int, ...] = (42, 123, 2026)
ALL_BENCHMARK_DATASETS: Tuple[str, ...] = ("PlantDoc", "TomatoVillage", "CoffeeLeafCO")
LOCKED_DETECTION_KEYS: Tuple[str, ...] = ("A", "B", "C", "C2_bg")

LEGACY_MODEL_NAME_TO_KEY: Dict[str, str] = {
    "1-Stage YOLO12n": "A",
    "A: 1-Stage YOLO12n": "A",
    "1-Stage YOLO12s": "B",
    "B: 1-Stage YOLO12s": "B",
    "2-Stage (YOLO12n + EffNet-B0)": "C",
    "C: 2-Stage Naive (pad=0.08, Resize)": "C",
    "C2_bg: 2-Stage Fair + S1 Proposals + (C+1) Background": "C2_bg",
    "C_ctx: 2-Stage Fair (Letterbox, pad=0.25, CB+LA, EMA)": "C_ctx",
}

AGG_METRIC_KEYS: Tuple[str, ...] = (
    "mAP50",
    "box_weighted_mAP50",
    "mAP50_95",
    "agnostic_AP50",
    "s1_loc_recall@50",
    "loc_recall@50",
    "matched_top1_acc",
    "s1_matched_macro_f1",
    "matched_macro_f1",
    "e2e_gt_correct_rate",
    "e2e_f1",
    "best_op_thr_val",
    "e2e_f1_best_thr",
    "neg_fp_per_img",
    "neg_false_alarm_rate",
    "neg_fp_per_img_best_thr",
    "neg_false_alarm_rate_best_thr",
)

RAW_COUNT_METRIC_KEYS = frozenset({"neg_fp_per_img", "neg_fp_per_img_best_thr"})
RAW_THR_METRIC_KEYS = frozenset({"best_op_thr_val"})

PAIRWISE_COMPARISON_ORDER: Tuple[str, ...] = (
    "C2_bg_vs_B",
    "C2_bg_vs_A",
    "C2_bg_vs_C",
    "C_vs_B",
    "C_vs_A",
    "A_vs_B",
    "2stage_vs_1stage_s",
    "2stage_vs_1stage_n",
    "1stage_n_vs_1stage_s",
)


# ------------------------------------------------------------------------------
# 1. STRICT SEED CHECKPOINT VALIDATION & SEED=42 SHA-256 PROTECTION (P0-4, P1-5)
# ------------------------------------------------------------------------------
def _has_completed_seed_checkpoints(
    ds_runs_dir: str,
    cfg: Dict[str, Any],
    seed: int,
    require_c2_bg: bool = True,
) -> bool:
    """Verify whether `ds_runs_dir` holds completed YOLO, baseline Classifier & `C2_bg` checkpoints.

    P0-4 & P1-5 invariant: Never swallows corrupt files or seed mismatches (`except: return False`
    is strictly banned). Returns `False` ONLY when a checkpoint file does not yet exist or its
    `completed` flag is explicitly `False`; raises `RuntimeError` if an existing file is corrupt
    or belongs to a different `seed`.
    """
    if not os.path.isdir(ds_runs_dir):
        return False

    for yolo_sub in ("1stage_yolo12n", "1stage_yolo12s", "stage1_1class_yolo12n"):
        done_p = os.path.join(ds_runs_dir, yolo_sub, ".done.json")
        best_p = os.path.join(ds_runs_dir, yolo_sub, "weights", "best.pt")
        if not (os.path.exists(done_p) and os.path.exists(best_p)):
            return False
        try:
            with open(done_p, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            raise RuntimeError(f"Corrupt YOLO .done.json at {done_p}: {e}") from e

        meta_seed = meta.get("seed")
        if meta_seed is None or int(meta_seed) != int(seed):
            raise RuntimeError(
                f"Seed mismatch in {done_p}: checkpoint seed={meta_seed} != requested seed={seed}."
            )
        if not meta.get("completed", False):
            return False
        if (
            int(meta.get("epochs", -1)) != int(cfg["det_epochs"])
            or abs(float(meta.get("fraction", -1.0)) - float(cfg["det_fraction"])) > 1e-6
        ):
            return False

    cls_prefixes = ["stage2_cls", "whole_image_cls"]
    if require_c2_bg:
        cls_prefixes.append("stage2_c2_bg")

    for cls_prefix in cls_prefixes:
        best_p = os.path.join(ds_runs_dir, f"{cls_prefix}_best.pt")
        last_p = os.path.join(ds_runs_dir, f"{cls_prefix}_last.pt")
        if not (os.path.exists(best_p) and os.path.exists(last_p)):
            return False
        try:
            st = torch.load(last_p, map_location="cpu", weights_only=False)
            bt = torch.load(best_p, map_location="cpu", weights_only=False)
        except Exception as e:
            raise RuntimeError(
                f"Corrupt classifier checkpoint ({cls_prefix}) in {ds_runs_dir}: {e}"
            ) from e

        for p_lbl, obj in ((last_p, st), (best_p, bt)):
            obj_seed = obj.get("seed")
            if obj_seed is None or int(obj_seed) != int(seed):
                raise RuntimeError(
                    f"Seed mismatch in {p_lbl}: checkpoint seed={obj_seed} != requested seed={seed}."
                )
        if cls_prefix == "stage2_c2_bg":
            if st.get("variant_tag") != "C2_bg" or bt.get("variant_tag") != "C2_bg":
                raise RuntimeError(
                    f"Variant tag mismatch for {cls_prefix} in {ds_runs_dir}: "
                    f"last={st.get('variant_tag')!r}, best={bt.get('variant_tag')!r}."
                )
        if not st.get("completed", False):
            return False
        if int(st.get("target_epochs", -1)) != int(cfg["cls_epochs"]):
            return False

    return True


def snapshot_seed_checkpoints_sha256(
    runs_dir: str,
    datasets: Sequence[str] = ALL_BENCHMARK_DATASETS,
    seed: int = PROTECTED_ROOT_SEED,
    out_json: Optional[str] = None,
) -> Dict[str, Any]:
    """Capture cryptographic SHA-256 hashes of all completed `seed=42` checkpoints on Drive."""
    rel_files_required = (
        os.path.join("1stage_yolo12n", ".done.json"),
        os.path.join("1stage_yolo12n", "weights", "best.pt"),
        os.path.join("1stage_yolo12n", "weights", "last.pt"),
        os.path.join("1stage_yolo12s", ".done.json"),
        os.path.join("1stage_yolo12s", "weights", "best.pt"),
        os.path.join("1stage_yolo12s", "weights", "last.pt"),
        os.path.join("stage1_1class_yolo12n", ".done.json"),
        os.path.join("stage1_1class_yolo12n", "weights", "best.pt"),
        os.path.join("stage1_1class_yolo12n", "weights", "last.pt"),
        "stage2_cls_best.pt",
        "stage2_cls_last.pt",
        "whole_image_cls_best.pt",
        "whole_image_cls_last.pt",
        "stage2_c2_bg_best.pt",
        "stage2_c2_bg_last.pt",
    )
    rel_files_optional = (
        "stage2_c_ctx_best.pt",
        "stage2_c_ctx_last.pt",
    )

    by_dataset: Dict[str, Dict[str, Dict[str, Any]]] = {}
    total_files = 0
    for ds in datasets:
        ds_dir = os.path.join(runs_dir, ds)
        if not os.path.isdir(ds_dir):
            raise FileNotFoundError(f"Missing dataset runs directory: {ds_dir}")
        ds_map: Dict[str, Dict[str, Any]] = {}
        for rel_p in rel_files_required:
            fp = os.path.join(ds_dir, rel_p)
            if not os.path.isfile(fp):
                raise FileNotFoundError(
                    f"Missing required seed={seed} checkpoint file for {ds}: {fp}"
                )
            rel_norm = rel_p.replace("\\", "/")
            ds_map[rel_norm] = {
                "sha256": compute_sha256(fp),
                "size_bytes": int(os.path.getsize(fp)),
            }
            total_files += 1
        for rel_p in rel_files_optional:
            fp = os.path.join(ds_dir, rel_p)
            if os.path.isfile(fp):
                rel_norm = rel_p.replace("\\", "/")
                ds_map[rel_norm] = {
                    "sha256": compute_sha256(fp),
                    "size_bytes": int(os.path.getsize(fp)),
                }
                total_files += 1
        by_dataset[ds] = ds_map

    manifest = {
        "protected_seed": int(seed),
        "runs_dir": os.path.abspath(runs_dir),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_files": total_files,
        "datasets": by_dataset,
    }
    if out_json:
        atomic_write_json(out_json, manifest)
    return manifest


def verify_seed_checkpoints_sha256(
    runs_dir: str,
    manifest_or_path: Union[str, Dict[str, Any]],
    datasets: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Verify every recorded checkpoint SHA-256 matches `manifest_or_path`; raise `RuntimeError` on drift."""
    if isinstance(manifest_or_path, str):
        if not os.path.isfile(manifest_or_path):
            raise FileNotFoundError(f"Missing seed checkpoint SHA-256 manifest: {manifest_or_path}")
        with open(manifest_or_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    else:
        manifest = manifest_or_path

    ds_dict = manifest.get("datasets", {})
    target_datasets = list(datasets) if datasets is not None else list(ds_dict.keys())
    verified_count = 0

    for ds in target_datasets:
        if ds not in ds_dict:
            raise KeyError(f"Dataset {ds!r} not found in seed SHA-256 manifest.")
        for rel_p, exp_info in ds_dict[ds].items():
            fp = os.path.join(runs_dir, ds, rel_p)
            if not os.path.isfile(fp):
                raise RuntimeError(
                    f"PROTECTED SEED INTEGRITY VIOLATION: Missing checkpoint {fp}!"
                )
            actual_size = int(os.path.getsize(fp))
            if actual_size != int(exp_info["size_bytes"]):
                raise RuntimeError(
                    f"PROTECTED SEED INTEGRITY VIOLATION: Size changed for {fp}: "
                    f"expected={exp_info['size_bytes']}, actual={actual_size}!"
                )
            actual_sha = compute_sha256(fp)
            if actual_sha != exp_info["sha256"]:
                raise RuntimeError(
                    f"PROTECTED SEED INTEGRITY VIOLATION: SHA-256 changed for {fp}: "
                    f"expected={exp_info['sha256']}, actual={actual_sha}!"
                )
            verified_count += 1

    return {"verified_datasets": target_datasets, "verified_files": verified_count}


def verify_seed42_val_against_run0012_reference(
    ds_name: str,
    eval_summary: Dict[str, Any],
    reference_reports_dir: str,
    keys: Sequence[str] = LOCKED_DETECTION_KEYS,
    tol: float = RUN0012_VAL_MAP50_PARITY_TOL,
) -> Dict[str, Dict[str, float]]:
    """Verify `seed=42` full-run VAL `mAP@50` for `{A, B, C, C2_bg}` matches `RUN-0012` within `tol` (`1e-3` = 0.1 pp).

    Raises `RuntimeError` immediately if any model deviates by more than `tol`, blocking split-seed drift (`P0-0`).
    """
    ref_path = os.path.join(reference_reports_dir, f"{ds_name}_stage2_ablation_val.json")
    if not os.path.isfile(ref_path):
        raise RuntimeError(
            f"[P0-0 SPLIT-DRIFT GUARD] Missing canonical RUN-0012 reference VAL report for "
            f"{ds_name} seed=42 parity check: {ref_path}"
        )
    try:
        with open(ref_path, "r", encoding="utf-8") as f:
            ref_obj = json.load(f)
    except Exception as e:
        raise RuntimeError(
            f"[P0-0 SPLIT-DRIFT GUARD] Corrupt RUN-0012 reference VAL report at {ref_path}: {e}"
        ) from e

    if (
        ref_obj.get("eval_split") != "val"
        or bool(ref_obj.get("eval_test", False))
        or bool(ref_obj.get("smoke_test", False))
    ):
        raise RuntimeError(
            f"[P0-0 SPLIT-DRIFT GUARD] Invalid reference report metadata in {ref_path}: "
            f"eval_split={ref_obj.get('eval_split')!r}, eval_test={ref_obj.get('eval_test')!r}, "
            f"smoke_test={ref_obj.get('smoke_test')!r}."
        )
    if int(ref_obj.get("seed", -1)) != PROTECTED_ROOT_SEED:
        raise RuntimeError(
            f"[P0-0 SPLIT-DRIFT GUARD] Reference report {ref_path} has seed={ref_obj.get('seed')} "
            f"!= {PROTECTED_ROOT_SEED}!"
        )

    ref_by_key = {_resolve_model_key(r): r for r in ref_obj.get("detection_results", [])}
    cur_by_key = {_resolve_model_key(r): r for r in eval_summary.get("detection_results", [])}

    checked: Dict[str, Dict[str, float]] = {}
    drifts: List[str] = []
    for k in keys:
        if k not in ref_by_key:
            raise RuntimeError(
                f"[P0-0 SPLIT-DRIFT GUARD] Missing model {k!r} in RUN-0012 reference {ref_path}!"
            )
        if k not in cur_by_key:
            raise RuntimeError(
                f"[P0-0 SPLIT-DRIFT GUARD] Missing model {k!r} in evaluated seed=42 VAL summary for {ds_name}!"
            )
        cur_v = float(cur_by_key[k]["mAP50"])
        ref_v = float(ref_by_key[k]["mAP50"])
        diff = abs(cur_v - ref_v)
        checked[k] = {
            "current_mAP50": cur_v,
            "run0012_mAP50": ref_v,
            "abs_diff": diff,
        }
        if diff > float(tol):
            drifts.append(
                f"{k}: actual={cur_v * 100:.2f}% vs RUN-0012={ref_v * 100:.2f}% "
                f"(|Δ|={diff * 100:.3f} pp > {float(tol) * 100:.2f} pp)"
            )

    if drifts:
        raise RuntimeError(
            f"[P0-0 SPLIT-DRIFT GUARD] {ds_name} seed=42 VAL mAP@50 drifted from canonical RUN-0012 "
            f"({ref_path}): {'; '.join(drifts)}! Suspected split-seed leakage or dataset drift."
        )
    print(
        f"   🛡️ [RUN-0012 Parity Guard] {ds_name} seed=42 VAL khớp chuẩn RUN-0012 "
        f"(<= {float(tol) * 100:.2f} pp) trên toàn bộ {list(keys)}."
    )
    return checked


def _try_reuse_root_report_json(
    ds_name: str,
    seed: int,
    eval_split: str,
    smoke_test: bool,
    cfg: Dict[str, Any],
    root_paths: WorkspacePaths,
    seed_paths: WorkspacePaths,
) -> None:
    """Copy root `seed=42` baseline VAL JSON into `seed_42/reports/` (P0-4: strict parse, no silent pass)."""
    if eval_split != "val" or int(seed) != PROTECTED_ROOT_SEED:
        return
    dst_json = os.path.join(seed_paths.reports_dir, f"{ds_name}_results_{eval_split}.json")
    src_json = os.path.join(root_paths.reports_dir, f"{ds_name}_results_{eval_split}.json")
    if os.path.exists(dst_json) or not os.path.exists(src_json):
        return

    try:
        with open(src_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
    except Exception as e:
        raise RuntimeError(
            f"Corrupt root baseline report JSON at {src_json} (refusing silent ignore): {e}"
        ) from e

    pb = cached.get("paired_bootstrap_map50", {})
    det0 = (cached.get("detection_results") or [{}])[0]
    has_p1_fields = (
        bool(cached.get("eval_device_label"))
        and ("1stage_n_vs_1stage_s" in pb)
        and ("box_weighted_mAP50" in det0)
        and ("num_neg_images" in det0)
    )
    if (
        cached.get("smoke_test") == bool(smoke_test)
        and cached.get("eval_split") == "val"
        and not bool(cached.get("eval_test", False))
        and int(cached.get("seed", -1)) == int(seed)
        and cached.get("eval_protocol", {}).get("topk_per_box") == cfg["topk_per_box"]
        and cached.get("eval_protocol", {}).get("eval_conf_thr") == cfg["eval_conf_thr"]
        and has_p1_fields
    ):
        os.makedirs(seed_paths.reports_dir, exist_ok=True)
        atomic_write_json(dst_json, cached)
        print(
            f"   📄 [Multi-Seed Reuse] Đã kế thừa báo cáo baseline JSON seed={seed} từ {src_json}."
        )


def prepare_seed_paths_with_root_reuse(
    ds_name: str,
    seed: int,
    cfg: Dict[str, Any],
    root_paths: WorkspacePaths,
    seed_paths: WorkspacePaths,
    resume: bool = True,
    require_c2_bg: bool = True,
) -> WorkspacePaths:
    """Reuse completed `seed=42` checkpoints (including `stage2_c2_bg_best.pt`) without retraining."""
    if not resume or int(seed) != PROTECTED_ROOT_SEED:
        return seed_paths

    seed_ds_dir = os.path.join(seed_paths.runs_dir, ds_name)
    if _has_completed_seed_checkpoints(seed_ds_dir, cfg, seed, require_c2_bg=require_c2_bg):
        return seed_paths

    root_ds_dir = os.path.join(root_paths.runs_dir, ds_name)
    if not _has_completed_seed_checkpoints(root_ds_dir, cfg, seed, require_c2_bg=require_c2_bg):
        return seed_paths

    os.makedirs(seed_ds_dir, exist_ok=True)
    symlink_ok = True
    created_links: List[str] = []
    for entry in sorted(os.listdir(root_ds_dir)):
        src_entry = os.path.join(root_ds_dir, entry)
        dst_entry = os.path.join(seed_ds_dir, entry)
        if os.path.exists(dst_entry) or os.path.islink(dst_entry):
            continue
        try:
            os.symlink(src_entry, dst_entry)
            created_links.append(dst_entry)
        except OSError:
            symlink_ok = False
            break

    if symlink_ok and _has_completed_seed_checkpoints(
        seed_ds_dir, cfg, seed, require_c2_bg=require_c2_bg
    ):
        print(
            f"   🔗 [Multi-Seed Reuse] Đã liên kết toàn bộ checkpoint seed={seed} (bao gồm C2_bg) từ "
            f"{root_ds_dir} -> {seed_ds_dir} (không train lại!)."
        )
        return seed_paths

    # Roll back partial symlinks (if any) and reference `root_paths.runs_dir` directly on Drive FUSE
    for lnk in created_links:
        if os.path.islink(lnk):
            try:
                os.unlink(lnk)
            except OSError:
                pass
    print(
        f"   ♻️ [Multi-Seed Reuse] Tái sử dụng trực tiếp checkpoint seed={seed} (bao gồm C2_bg) tại "
        f"{root_ds_dir} (chế độ đọc an toàn trên Google Drive FUSE)."
    )
    return WorkspacePaths(
        base_dir=seed_paths.base_dir,
        datasets_dir=seed_paths.datasets_dir,
        raw_dir=seed_paths.raw_dir,
        persist_dir=seed_paths.persist_dir,
        runs_dir=root_paths.runs_dir,
        reports_dir=seed_paths.reports_dir,
        drive_project_dir=seed_paths.drive_project_dir,
        duplicates_csv=seed_paths.duplicates_csv,
        drive_mounted=seed_paths.drive_mounted,
    )


# ------------------------------------------------------------------------------
# 2. EXPLICIT-KEY AGGREGATION, STRATIFIED/HIERARCHICAL BOOTSTRAP & HOLM (P0-1, P1-6, P1-7)
# ------------------------------------------------------------------------------
def _resolve_model_key(row: Dict[str, Any]) -> str:
    """Resolve explicit canonical model key (`A`, `B`, `C`, `C2_bg`, `C_ctx`) or raise `KeyError`."""
    if "key" in row and row["key"]:
        return str(row["key"])
    m_name = str(row.get("model", ""))
    if m_name in LEGACY_MODEL_NAME_TO_KEY:
        return LEGACY_MODEL_NAME_TO_KEY[m_name]
    raise KeyError(
        f"Missing explicit model key and unrecognized model name {m_name!r} in row: {row}"
    )


def _format_mean_std(metric_key: str, mean_v: float, std_v: float) -> str:
    if metric_key in RAW_COUNT_METRIC_KEYS:
        return f"{mean_v:.4f} ± {std_v:.4f}"
    if metric_key in RAW_THR_METRIC_KEYS:
        return f"{mean_v:.3f} ± {std_v:.3f}"
    return f"{mean_v * 100:.2f} ± {std_v * 100:.2f}"


def _aggregate_detection_lists(
    det_lists_by_seed: List[List[Dict[str, Any]]],
    metric_keys: Sequence[str] = AGG_METRIC_KEYS,
    expected_keys: Optional[Sequence[str]] = None,
    filter_to_expected_keys: bool = False,
) -> List[Dict[str, Any]]:
    """Aggregate metrics strictly by explicit model key (`assert` identical keys, order & names)."""
    if not det_lists_by_seed:
        return []

    parsed_by_seed: List[Tuple[List[str], Dict[str, Dict[str, Any]]]] = []
    for s_idx, dl in enumerate(det_lists_by_seed):
        keys_s: List[str] = []
        by_key_s: Dict[str, Dict[str, Any]] = {}
        for row in dl:
            k = _resolve_model_key(row)
            if k in by_key_s:
                raise AssertionError(f"Duplicate model key {k!r} in seed index {s_idx}!")
            if filter_to_expected_keys and expected_keys is not None and k not in expected_keys:
                continue
            keys_s.append(k)
            by_key_s[k] = row
        if expected_keys is not None:
            assert tuple(keys_s) == tuple(expected_keys), (
                f"Model key/order mismatch in seed index {s_idx}: "
                f"got {keys_s}, expected {list(expected_keys)}!"
            )
        parsed_by_seed.append((keys_s, by_key_s))

    ref_keys, ref_by_key = parsed_by_seed[0]
    for s_idx, (keys_s, by_key_s) in enumerate(parsed_by_seed[1:], start=1):
        assert keys_s == ref_keys, (
            f"Model key/order mismatch across seeds (seed_0={ref_keys} vs seed_{s_idx}={keys_s})!"
        )
        for k in ref_keys:
            assert by_key_s[k]["model"] == ref_by_key[k]["model"], (
                f"Model display name mismatch for key={k!r} across seeds: "
                f"{ref_by_key[k]['model']!r} vs {by_key_s[k]['model']!r}!"
            )

    agg_rows: List[Dict[str, Any]] = []
    n_seeds = len(parsed_by_seed)
    for k in ref_keys:
        model_name = ref_by_key[k]["model"]
        row_agg: Dict[str, Any] = {
            "key": k,
            "model": model_name,
            "num_seeds": n_seeds,
        }
        for mk in metric_keys:
            raw_vals = [by_key_s[k].get(mk) for _, by_key_s in parsed_by_seed]
            if any(v is None for v in raw_vals):
                row_agg[f"{mk}_mean"] = None
                row_agg[f"{mk}_std"] = None
                row_agg[f"{mk}_pct"] = None
                continue
            vals = np.array(raw_vals, dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
            row_agg[f"{mk}_mean"] = mean_v
            row_agg[f"{mk}_std"] = std_v
            row_agg[f"{mk}_pct"] = _format_mean_std(mk, mean_v, std_v)
            row_agg[f"{mk}_per_seed"] = [round(float(v), 6) for v in vals]

        # Aggregate Oracle GT Crop Classification (E) if attached to this 2-Stage variant (`C`, `C2_bg`)
        orc_accs = [
            (by_key_s[k].get("oracle_gt_crop_cls") or {}).get("top1_acc")
            for _, by_key_s in parsed_by_seed
        ]
        orc_f1s = [
            (by_key_s[k].get("oracle_gt_crop_cls") or {}).get("macro_f1")
            for _, by_key_s in parsed_by_seed
        ]
        if all(v is not None for v in orc_accs) and all(v is not None for v in orc_f1s):
            acc_arr = np.array(orc_accs, dtype=np.float64)
            f1_arr = np.array(orc_f1s, dtype=np.float64)
            acc_m, acc_s = float(np.mean(acc_arr)), (float(np.std(acc_arr, ddof=1)) if n_seeds >= 2 else 0.0)
            f1_m, f1_s = float(np.mean(f1_arr)), (float(np.std(f1_arr, ddof=1)) if n_seeds >= 2 else 0.0)
            row_agg["oracle_gt_acc_mean"] = acc_m
            row_agg["oracle_gt_acc_std"] = acc_s
            row_agg["oracle_gt_acc_pct"] = f"{acc_m * 100:.2f} ± {acc_s * 100:.2f}"
            row_agg["oracle_gt_macro_f1_mean"] = f1_m
            row_agg["oracle_gt_macro_f1_std"] = f1_s
            row_agg["oracle_gt_macro_f1_pct"] = f"{f1_m * 100:.2f} ± {f1_s * 100:.2f}"
        agg_rows.append(row_agg)

    return agg_rows


def _extract_pairwise_boot_entry(
    pb_container: Dict[str, Any], comp_key: str
) -> Optional[Dict[str, Any]]:
    pw = pb_container.get("pairwise")
    if isinstance(pw, dict) and comp_key in pw:
        return pw[comp_key]
    if comp_key in pb_container and isinstance(pb_container[comp_key], dict):
        return pb_container[comp_key]
    return None


def _load_seed_boot_replicates_if_available(
    seed_summary: Dict[str, Any],
    clean_subset: bool = False,
) -> Optional[Dict[str, np.ndarray]]:
    """Load per-seed paired image-bootstrap replicate matrix (`model -> [n_boot]`) if present."""
    mem_key = "clean_boot_replicates_map50" if clean_subset else "boot_replicates_map50"
    if isinstance(seed_summary.get(mem_key), dict):
        return {
            k: np.asarray(v, dtype=np.float64) for k, v in seed_summary[mem_key].items()
        }
    reports_dir = seed_summary.get("_reports_dir")
    if not reports_dir:
        return None
    if clean_subset:
        clean_obj = seed_summary.get("clean_test_evaluation") or {}
        npz_name = clean_obj.get("boot_replicates_npz")
    else:
        npz_name = seed_summary.get("boot_replicates_npz")
    if not npz_name:
        return None
    npz_path = os.path.join(str(reports_dir), str(npz_name))
    if not os.path.isfile(npz_path):
        return None
    with np.load(npz_path) as data:
        return {k: np.asarray(data[k], dtype=np.float64) for k in data.files}


def _compute_two_level_seed_image_bootstrap(
    per_seed_entries: List[Dict[str, Any]],
    per_seed_delta_replicates: Optional[List[np.ndarray]],
    n_boot: int = 5000,
    rng_seed: int = 202600,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute BOTH Stratified (`fixed seeds -> resample images`) & Hierarchical (`seed -> image`) bootstrap."""
    n_seeds = len(per_seed_entries)
    rng = np.random.default_rng(rng_seed)

    if per_seed_delta_replicates is not None and len(per_seed_delta_replicates) == n_seeds:
        rep_source = "exact_image_replicates"
        delta_pools = [np.asarray(arr, dtype=np.float64).reshape(-1) for arr in per_seed_delta_replicates]
        strat_draws = np.zeros(n_boot, dtype=np.float64)
        for s in range(n_seeds):
            pool_s = delta_pools[s]
            idx_b = rng.integers(0, len(pool_s), size=n_boot)
            strat_draws += pool_s[idx_b]
        strat_draws /= float(n_seeds)

        hier_draws = np.zeros(n_boot, dtype=np.float64)
        seed_choices = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        for k in range(n_seeds):
            chosen_s = seed_choices[:, k]
            for s in range(n_seeds):
                mask = chosen_s == s
                cnt = int(np.sum(mask))
                if cnt > 0:
                    pool_s = delta_pools[s]
                    hier_draws[mask] += pool_s[rng.integers(0, len(pool_s), size=cnt)]
        hier_draws /= float(n_seeds)
    else:
        rep_source = "normal_approx_from_boot_std"
        means = np.array([float(e["delta_obs"]) for e in per_seed_entries], dtype=np.float64)
        stds = np.array(
            [
                float(
                    e.get(
                        "boot_std",
                        max(1e-9, (float(e["ci95_high"]) - float(e["ci95_low"])) / 3.919928),
                    )
                )
                for e in per_seed_entries
            ],
            dtype=np.float64,
        )
        noise_strat = rng.normal(loc=0.0, scale=1.0, size=(n_boot, n_seeds))
        strat_draws = np.mean(means[None, :] + noise_strat * stds[None, :], axis=1)

        seed_choices = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
        noise_hier = rng.normal(loc=0.0, scale=1.0, size=(n_boot, n_seeds))
        hier_draws = np.mean(means[seed_choices] + noise_hier * stds[seed_choices], axis=1)

    def _summarize(draws: np.ndarray, obs_mean_delta: float) -> Dict[str, Any]:
        p_le0 = (1.0 + float(np.sum(draws <= 0.0))) / (n_boot + 1.0)
        p_ge0 = (1.0 + float(np.sum(draws >= 0.0))) / (n_boot + 1.0)
        p_two = float(min(1.0, 2.0 * min(p_le0, p_ge0)))
        return {
            "n_boot": int(n_boot),
            "replicate_source": rep_source,
            "delta_obs_mean": obs_mean_delta,
            "delta_obs_mean_pp": round(obs_mean_delta * 100.0, 3),
            "boot_mean_pp": round(float(np.mean(draws)) * 100.0, 3),
            "boot_std_pp": round(float(np.std(draws, ddof=1)) * 100.0, 3),
            "ci95_low_pp": round(float(np.percentile(draws, 2.5)) * 100.0, 3),
            "ci95_high_pp": round(float(np.percentile(draws, 97.5)) * 100.0, 3),
            "ci95_pp_str": (
                f"[{float(np.percentile(draws, 2.5)) * 100:+.2f}, "
                f"{float(np.percentile(draws, 97.5)) * 100:+.2f}]"
            ),
            "p_value": p_two,
            "prob_lhs_better": float(np.mean(draws > 0.0)),
        }

    obs_mean = float(np.mean([float(e["delta_obs"]) for e in per_seed_entries]))
    return _summarize(strat_draws, obs_mean), _summarize(hier_draws, obs_mean)


def _aggregate_pairwise_deltas(
    pb_containers: List[Dict[str, Any]],
    seeds: List[int],
    boot_rep_list: List[Optional[Dict[str, np.ndarray]]],
    n_two_level_boot: int = 5000,
) -> Dict[str, Dict[str, Any]]:
    """Aggregate pairwise `mAP@50` comparisons with per-seed bootstrap, `k/S` sign consistency & 2-level bootstrap."""
    # Discover all comparison keys present across all seeds in canonical order
    discovered_keys: List[str] = []
    for cand in PAIRWISE_COMPARISON_ORDER:
        if all(_extract_pairwise_boot_entry(pb, cand) is not None for pb in pb_containers):
            discovered_keys.append(cand)
    first_pw = pb_containers[0].get("pairwise", {})
    if isinstance(first_pw, dict):
        for extra_k in first_pw:
            if extra_k not in discovered_keys and all(
                _extract_pairwise_boot_entry(pb, extra_k) is not None for pb in pb_containers
            ):
                discovered_keys.append(extra_k)

    delta_stats: Dict[str, Dict[str, Any]] = {}
    n_seeds = len(seeds)

    for idx_k, comp_key in enumerate(discovered_keys):
        entries = [_extract_pairwise_boot_entry(pb, comp_key) for pb in pb_containers]
        assert all(e is not None for e in entries)
        typed_entries = [e for e in entries if e is not None]

        deltas = np.array([float(e["delta_obs"]) for e in typed_entries], dtype=np.float64)
        mean_d = float(np.mean(deltas))
        std_d = float(np.std(deltas, ddof=1)) if len(deltas) >= 2 else 0.0

        num_pos = int(np.sum(deltas > 0.0))
        num_neg = int(np.sum(deltas < 0.0))
        num_zero = int(n_seeds - num_pos - num_neg)
        if mean_d > 0.0:
            dom_sign, same_cnt = "+", num_pos
        elif mean_d < 0.0:
            dom_sign, same_cnt = "-", num_neg
        else:
            dom_sign, same_cnt = "0", num_zero

        per_seed_boot = [
            {
                "seed": int(sd),
                "delta_obs_pp": round(float(e["delta_obs"]) * 100.0, 2),
                "ci95_low_pp": round(float(e["ci95_low"]) * 100.0, 2),
                "ci95_high_pp": round(float(e["ci95_high"]) * 100.0, 2),
                "ci95_pp_str": f"[{float(e['ci95_low'])*100:+.2f}, {float(e['ci95_high'])*100:+.2f}]",
                "p_value": float(e["p_value"]),
                "prob_lhs_better": float(e["prob_b_better"]),
            }
            for sd, e in zip(seeds, typed_entries)
        ]

        # Extract exact paired replicate differences `boot_lhs - boot_rhs` when available
        delta_reps: Optional[List[np.ndarray]] = None
        if "_vs_" in comp_key and all(br is not None for br in boot_rep_list):
            lhs_k, rhs_k = comp_key.split("_vs_", 1)
            if all((lhs_k in br and rhs_k in br) for br in boot_rep_list if br is not None):
                delta_reps = [
                    br[lhs_k] - br[rhs_k] for br in boot_rep_list if br is not None
                ]

        strat_boot, hier_boot = _compute_two_level_seed_image_bootstrap(
            typed_entries,
            delta_reps,
            n_boot=n_two_level_boot,
            rng_seed=202600 + idx_k * 17,
        )

        delta_stats[comp_key] = {
            "description": typed_entries[0].get("description", comp_key),
            "delta_map50_mean": mean_d,
            "delta_map50_std": std_d,
            "delta_map50_pp": f"{mean_d * 100:+.2f} ± {std_d * 100:.2f}",
            "per_seed_deltas_pp": [round(float(d) * 100.0, 2) for d in deltas],
            "sign_consistency": {
                "num_pos": num_pos,
                "num_neg": num_neg,
                "num_zero": num_zero,
                "dominant_sign": dom_sign,
                "same_sign_count": same_cnt,
                "num_seeds": n_seeds,
                "same_sign_ratio": f"{same_cnt}/{n_seeds}",
                "all_seeds_same_sign": bool(same_cnt == n_seeds and dom_sign != "0"),
            },
            "per_seed_bootstrap": per_seed_boot,
            "stratified_seed_image_bootstrap": strat_boot,
            "hierarchical_seed_image_bootstrap": hier_boot,
        }
    return delta_stats


def holm_bonferroni_adjust(
    p_values: Dict[str, float],
    alpha: float = 0.05,
) -> Dict[str, Dict[str, Any]]:
    """Apply Holm (1979) step-down multiple-testing adjustment across `M` dataset hypotheses."""
    if not p_values:
        return {}
    items = sorted(
        [(str(k), float(np.clip(v, 0.0, 1.0))) for k, v in p_values.items()],
        key=lambda kv: (kv[1], kv[0]),
    )
    m_total = len(items)
    adjusted_sorted: List[Tuple[str, float, int, int, float]] = []
    running_max = 0.0
    for rank_0, (label, p_raw) in enumerate(items):
        mult = m_total - rank_0
        p_adj = min(1.0, max(running_max, mult * p_raw))
        running_max = p_adj
        adjusted_sorted.append((label, p_raw, rank_0 + 1, mult, p_adj))

    out: Dict[str, Dict[str, Any]] = {}
    for label, p_raw, rank_1, mult, p_adj in adjusted_sorted:
        out[label] = {
            "raw_p_value": p_raw,
            "holm_rank": rank_1,
            "num_hypotheses": m_total,
            "holm_multiplier": mult,
            "holm_adjusted_p_value": p_adj,
            "alpha": float(alpha),
            "significant_holm": bool(p_adj < float(alpha)),
        }
    return {k: out[k] for k in p_values}


def compute_cross_dataset_holm_summary(
    dataset_aggregates: Dict[str, Dict[str, Any]],
    alpha: float = 0.05,
    out_dir: Optional[str] = None,
    eval_split: str = "val",
) -> Dict[str, Any]:
    """Compute 3-dataset Holm-Bonferroni family-wise correction & evaluate `requirement.md §6` criterion."""
    ds_names = list(dataset_aggregates.keys())
    if not ds_names:
        return {}

    common_comps: List[str] = []
    for cand in PAIRWISE_COMPARISON_ORDER:
        if all(cand in dataset_aggregates[ds].get("official_deltas_map50", {}) for ds in ds_names):
            common_comps.append(cand)

    comparisons_out: Dict[str, Any] = {}
    csv_rows: List[Dict[str, Any]] = []

    for comp in common_comps:
        raw_strat = {
            ds: float(
                dataset_aggregates[ds]["official_deltas_map50"][comp][
                    "stratified_seed_image_bootstrap"
                ]["p_value"]
            )
            for ds in ds_names
        }
        raw_hier = {
            ds: float(
                dataset_aggregates[ds]["official_deltas_map50"][comp][
                    "hierarchical_seed_image_bootstrap"
                ]["p_value"]
            )
            for ds in ds_names
        }
        holm_strat = holm_bonferroni_adjust(raw_strat, alpha=alpha)
        holm_hier = holm_bonferroni_adjust(raw_hier, alpha=alpha)

        per_ds: Dict[str, Any] = {}
        for ds in ds_names:
            d_entry = dataset_aggregates[ds]["official_deltas_map50"][comp]
            st_b = d_entry["stratified_seed_image_bootstrap"]
            hi_b = d_entry["hierarchical_seed_image_bootstrap"]
            sc = d_entry["sign_consistency"]
            per_ds[ds] = {
                "delta_map50_pp": d_entry["delta_map50_pp"],
                "delta_mean_pp": round(float(d_entry["delta_map50_mean"]) * 100.0, 2),
                "sign_consistency": sc["same_sign_ratio"],
                "stratified_ci95_pp": st_b["ci95_pp_str"],
                "stratified_raw_p": st_b["p_value"],
                "stratified_holm_p": holm_strat[ds]["holm_adjusted_p_value"],
                "stratified_significant_holm": holm_strat[ds]["significant_holm"],
                "hierarchical_ci95_pp": hi_b["ci95_pp_str"],
                "hierarchical_raw_p": hi_b["p_value"],
                "hierarchical_holm_p": holm_hier[ds]["holm_adjusted_p_value"],
                "hierarchical_significant_holm": holm_hier[ds]["significant_holm"],
            }
            csv_rows.append(
                {
                    "Eval_Split": eval_split.upper(),
                    "Comparison": comp,
                    "Description": d_entry.get("description", comp),
                    "Dataset": ds,
                    "Delta mAP@50 (pp)": d_entry["delta_map50_pp"],
                    "Seed Sign (k/S)": sc["same_sign_ratio"],
                    "Stratified 95% CI (pp)": st_b["ci95_pp_str"],
                    "Stratified p (raw)": round(st_b["p_value"], 5),
                    "Stratified p (Holm)": round(holm_strat[ds]["holm_adjusted_p_value"], 5),
                    "Sig Holm (Strat)": holm_strat[ds]["significant_holm"],
                    "Hierarchical 95% CI (pp)": hi_b["ci95_pp_str"],
                    "Hierarchical p (raw)": round(hi_b["p_value"], 5),
                    "Hierarchical p (Holm)": round(holm_hier[ds]["holm_adjusted_p_value"], 5),
                    "Sig Holm (Hier)": holm_hier[ds]["significant_holm"],
                }
            )
        comparisons_out[comp] = per_ds

    # Evaluate pre-registered Decision Criterion (`requirement.md §6`) on primary `C2_bg_vs_B`
    decision_h5: Optional[Dict[str, Any]] = None
    if "C2_bg_vs_B" in comparisons_out:
        datasets_ge_3pp_sig = []
        datasets_significantly_worse = []
        for ds in ds_names:
            d_entry = dataset_aggregates[ds]["official_deltas_map50"]["C2_bg_vs_B"]
            st_b = d_entry["stratified_seed_image_bootstrap"]
            mean_pp = float(d_entry["delta_map50_mean"]) * 100.0
            holm_sig = comparisons_out["C2_bg_vs_B"][ds]["stratified_significant_holm"]
            if mean_pp >= 3.0 and float(st_b["ci95_low_pp"]) > 0.0 and holm_sig:
                datasets_ge_3pp_sig.append(ds)
            if mean_pp < 0.0 and float(st_b["ci95_high_pp"]) < 0.0 and holm_sig:
                datasets_significantly_worse.append(ds)
        contributes = (len(datasets_ge_3pp_sig) >= 2) and (len(datasets_significantly_worse) == 0)
        decision_h5 = {
            "primary_comparison": "C2_bg_vs_B",
            "criterion": ">= +3.0 pp mAP@50 (95% CI > 0, Holm p < 0.05) on >= 2 datasets and not significantly worse on remaining dataset",
            "datasets_meeting_plus3pp": datasets_ge_3pp_sig,
            "datasets_significantly_worse": datasets_significantly_worse,
            "has_positive_contribution": bool(contributes),
        }

    summary = {
        "eval_split": eval_split,
        "alpha": float(alpha),
        "datasets": ds_names,
        "comparisons": comparisons_out,
        "h5_decision_criterion": decision_h5,
    }
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        atomic_write_json(
            os.path.join(out_dir, f"summary_multiseed_holm_{eval_split}.json"), summary
        )
        if csv_rows:
            pd.DataFrame(csv_rows).to_csv(
                os.path.join(out_dir, f"summary_multiseed_holm_{eval_split}.csv"), index=False
            )
    return summary


def aggregate_seed_results(
    seed_summaries: List[Dict[str, Any]],
    metric_keys: Sequence[str] = AGG_METRIC_KEYS,
    expected_keys: Optional[Sequence[str]] = None,
    filter_to_expected_keys: bool = False,
    n_two_level_boot: int = 5000,
) -> Dict[str, Any]:
    """Aggregate multiple single-seed benchmark/ablation summaries into `mean ± std` + 2-level bootstrap."""
    assert len(seed_summaries) > 0, "seed_summaries must be non-empty."
    ds_name = seed_summaries[0]["dataset"]
    eval_split = seed_summaries[0]["eval_split"]
    seeds = [int(s.get("seed", -1)) for s in seed_summaries]
    assert len(set(seeds)) == len(seeds), f"Duplicate seeds in seed_summaries: {seeds}!"
    for s in seed_summaries:
        assert s["dataset"] == ds_name and s["eval_split"] == eval_split, (
            f"Mismatched dataset/eval_split across seed_summaries: ({s['dataset']}, {s['eval_split']})"
        )

    official_det_lists = [s["detection_results"] for s in seed_summaries]
    official_agg = _aggregate_detection_lists(
        official_det_lists,
        metric_keys=metric_keys,
        expected_keys=expected_keys,
        filter_to_expected_keys=filter_to_expected_keys,
    )

    official_boot_reps = [
        _load_seed_boot_replicates_if_available(s, clean_subset=False) for s in seed_summaries
    ]
    official_pbs = [s["paired_bootstrap_map50"] for s in seed_summaries]
    delta_stats = _aggregate_pairwise_deltas(
        official_pbs, seeds, official_boot_reps, n_two_level_boot=n_two_level_boot
    )

    # Aggregate Whole-Image (W) & H2 single-disease image classification when attached
    img_cls_entries = [
        s.get("image_level_cls_ablation")
        for s in seed_summaries
        if isinstance(s.get("image_level_cls_ablation"), dict)
    ]
    w_agg: Optional[Dict[str, Any]] = None
    if len(img_cls_entries) == len(seed_summaries):
        w_agg = {}
        for w_key in ("whole_image_acc", "whole_image_macro_f1", "two_stage_acc", "two_stage_macro_f1", "oracle_gt_acc", "oracle_gt_macro_f1"):
            vals = [e.get(w_key) for e in img_cls_entries if e is not None]
            if len(vals) == len(seed_summaries) and all(v is not None for v in vals):
                arr = np.array(vals, dtype=np.float64)
                m_v = float(np.mean(arr))
                s_v = float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0
                w_agg[w_key] = {
                    "mean": m_v,
                    "std": s_v,
                    "pct": f"{m_v * 100:.2f} ± {s_v * 100:.2f}",
                }

    stop6_all = [
        w
        for s in seed_summaries
        for w in (s.get("stop_trigger_6_warnings") or [])
    ]

    result: Dict[str, Any] = {
        "dataset": ds_name,
        "eval_split": eval_split,
        "seeds": seeds,
        "num_seeds": len(seeds),
        "locked_models": [r["key"] for r in official_agg],
        "stop_trigger_6_warnings": stop6_all,
        "official_aggregated": official_agg,
        "official_deltas_map50": delta_stats,
    }
    if w_agg:
        result["image_level_cls_aggregated"] = w_agg

    # Parallel Clean Test multi-seed aggregation when available
    clean_entries = [
        s["clean_test_evaluation"]
        for s in seed_summaries
        if s.get("clean_test_evaluation")
        and not s["clean_test_evaluation"].get("identical_to_official", True)
        and s["clean_test_evaluation"].get("detection_results")
    ]
    if len(clean_entries) == len(seed_summaries):
        clean_det_lists = [c["detection_results"] for c in clean_entries]
        clean_agg = _aggregate_detection_lists(
            clean_det_lists,
            metric_keys=metric_keys,
            expected_keys=expected_keys,
            filter_to_expected_keys=filter_to_expected_keys,
        )
        clean_boot_reps = [
            _load_seed_boot_replicates_if_available(s, clean_subset=True) for s in seed_summaries
        ]
        clean_pbs = [c["paired_bootstrap_map50"] for c in clean_entries]
        clean_deltas = _aggregate_pairwise_deltas(
            clean_pbs, seeds, clean_boot_reps, n_two_level_boot=n_two_level_boot
        )
        result["clean_test_aggregated"] = {
            "excluded_count": clean_entries[0]["excluded_count"],
            "num_clean_images": clean_entries[0]["num_clean_images"],
            "detection_aggregated": clean_agg,
            "deltas_map50": clean_deltas,
        }
    return result


# ------------------------------------------------------------------------------
# 3. ONE-SHOT TEST GUARD & `locked_config_test.json` BUILDER (P0-3, P1-8)
# ------------------------------------------------------------------------------
def _resolve_git_commit_hash(repo_dir: str) -> str:
    try:
        proc = subprocess.run(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def build_locked_test_config(
    datasets: Sequence[str] = ALL_BENCHMARK_DATASETS,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    smoke_test: bool = False,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
    allow_boundary_best_thr: bool = False,
    out_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Freeze all VAL-selected `fusion_rule`, `alpha`, `BestThr`, and checkpoint SHA-256s prior to TEST."""
    seed_list = [int(s) for s in seeds]
    root_paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )
    seed42_sha_path = os.path.join(root_paths.reports_dir, "seed42_checkpoints_sha256.json")
    if PROTECTED_ROOT_SEED in seed_list and not smoke_test and os.path.isfile(seed42_sha_path):
        verify_seed_checkpoints_sha256(root_paths.runs_dir, seed42_sha_path, datasets=datasets)

    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds_name in datasets:
        by_seed: Dict[str, Any] = {}
        for seed in seed_list:
            cfg = build_default_cfg(smoke_test=smoke_test, seed=seed)
            seed_paths = build_workspace_paths(
                smoke_test=smoke_test,
                use_google_drive=use_google_drive,
                drive_project_dir=drive_project_dir,
                local_work_dir=local_work_dir,
                seed_subdir=f"seed_{seed}",
            )
            seed_paths = prepare_seed_paths_with_root_reuse(
                ds_name=ds_name,
                seed=seed,
                cfg=cfg,
                root_paths=root_paths,
                seed_paths=seed_paths,
                resume=True,
                require_c2_bg=True,
            )
            val_abl_p = os.path.join(
                seed_paths.reports_dir, f"{ds_name}_stage2_ablation_val.json"
            )
            if seed == PROTECTED_ROOT_SEED and not smoke_test and os.path.isfile(val_abl_p):
                with open(val_abl_p, "r", encoding="utf-8") as vf:
                    val_abl_doc = json.load(vf)
                verify_seed42_val_against_run0012_reference(
                    ds_name=ds_name,
                    eval_summary=val_abl_doc,
                    reference_reports_dir=root_paths.reports_dir,
                )
            locked_entry = extract_locked_seed_cfg_from_val_json(
                val_abl_p,
                runs_dir=seed_paths.runs_dir,
                allow_boundary_best_thr=allow_boundary_best_thr,
            )
            by_seed[str(seed)] = locked_entry
        by_dataset[ds_name] = by_seed

    target_json = out_path or os.path.join(root_paths.reports_dir, "locked_config_test.json")
    locked_doc = {
        "schema_version": "v1_locked_config_test",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": _resolve_git_commit_hash(root_paths.persist_dir),
        "smoke_test": bool(smoke_test),
        "datasets": list(datasets),
        "seeds": seed_list,
        "locked_models": list(LOCKED_DETECTION_KEYS) + ["W", "E"],
        "by_dataset": by_dataset,
    }
    atomic_write_json(target_json, locked_doc)
    print(f"🔒 Đã đóng băng cấu hình trước khi mở TEST tại: {target_json}")
    return locked_doc


def acquire_one_shot_test_unlock_guard(
    persist_exp_dir: str,
    locked_config_path: str,
    datasets: Sequence[str],
    seeds: Sequence[int],
    repo_dir: Optional[str] = None,
    allow_test_rerun: bool = False,
) -> Dict[str, Any]:
    """Create `full_run/TEST_UNLOCK.lock` and block any subsequent `EVAL_TEST=True` execution (P1-8)."""
    if not os.path.isfile(locked_config_path):
        raise FileNotFoundError(
            f"Cannot unlock EVAL_TEST=True without pre-frozen {locked_config_path}!"
        )
    with open(locked_config_path, "r", encoding="utf-8") as f:
        locked_cfg = json.load(f)

    for ds in datasets:
        if ds not in locked_cfg.get("by_dataset", {}):
            raise RuntimeError(f"Dataset {ds!r} is missing from {locked_config_path}!")
        for sd in seeds:
            if str(int(sd)) not in locked_cfg["by_dataset"][ds]:
                raise RuntimeError(
                    f"Seed {sd} for {ds!r} is missing from {locked_config_path}!"
                )

    locked_sha256 = compute_sha256(locked_config_path)
    lock_path = os.path.join(persist_exp_dir, "TEST_UNLOCK.lock")
    prev_lock = None

    if os.path.exists(lock_path):
        if not allow_test_rerun:
            raise RuntimeError(
                f"ONE-SHOT TEST GUARD BLOCKED EXECUTION: {lock_path} already exists! "
                f"Refusing to evaluate TEST a second time without explicit allow_test_rerun=True."
            )
        with open(lock_path, "r", encoding="utf-8") as lf:
            prev_lock = json.load(lf)

    git_hash = _resolve_git_commit_hash(repo_dir or os.path.dirname(persist_exp_dir))
    rerun_count = (int(prev_lock.get("rerun_count", 0)) + 1) if prev_lock is not None else 0
    lock_payload = {
        "unlocked_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit_hash": git_hash,
        "locked_config_path": os.path.abspath(locked_config_path),
        "locked_config_sha256": locked_sha256,
        "datasets": list(datasets),
        "seeds": [int(s) for s in seeds],
        "allow_test_rerun_override": bool(allow_test_rerun),
        "rerun_count": rerun_count,
        "previous_lock": prev_lock,
    }
    atomic_write_json(lock_path, lock_payload)
    print(
        f"🔐 [ONE-SHOT TEST GUARD] Đã ghi nhận mở khóa TEST tại {lock_path} "
        f"(commit={git_hash[:12]}, locked_cfg_sha256={locked_sha256[:12]}...)."
    )
    return lock_payload


# ------------------------------------------------------------------------------
# 4. MULTI-SEED EXPERIMENT & SUITE ORCHESTRATOR (`VAL`, `--dry-run-val`, `TEST`)
# ------------------------------------------------------------------------------
def _build_multiseed_csv_rows(
    ds_name: str,
    subset_label: str,
    seed_list: List[int],
    agg_rows: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows = []
    for r in agg_rows:
        rows.append(
            {
                "Dataset": ds_name,
                "Subset": subset_label,
                "Key": r["key"],
                "Model": r["model"],
                "Seeds": str(seed_list),
                "mAP@50 (%)": r.get("mAP50_pct"),
                "Box-W mAP@50 (%)": r.get("box_weighted_mAP50_pct"),
                "mAP@50:95 (%)": r.get("mAP50_95_pct"),
                "Agn.AP@50 (%)": r.get("agnostic_AP50_pct"),
                "S1 Loc.Rec@50 (%)": r.get("s1_loc_recall@50_pct"),
                "Loc.Rec@50 (%)": r.get("loc_recall@50_pct"),
                "S1 Matched Macro-F1 (%)": r.get("s1_matched_macro_f1_pct"),
                "Matched Macro-F1 (%)": r.get("matched_macro_f1_pct"),
                "Oracle GT Acc (%)": r.get("oracle_gt_acc_pct"),
                "Oracle GT Macro-F1 (%)": r.get("oracle_gt_macro_f1_pct"),
                "E2E F1@0.20 (%)": r.get("e2e_f1_pct"),
                "BestThr (Val)": r.get("best_op_thr_val_pct"),
                "E2E F1@BestThr (%)": r.get("e2e_f1_best_thr_pct"),
                "Neg FP/Img@0.20": r.get("neg_fp_per_img_pct"),
                "Neg FAR@0.20 (%)": r.get("neg_false_alarm_rate_pct"),
                "Neg FAR@BestThr (%)": r.get("neg_false_alarm_rate_best_thr_pct"),
            }
        )
    return rows


def run_multi_seed_experiment(
    ds_name: str,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    smoke_test: bool = True,
    eval_test: bool = False,
    dry_run_val: bool = False,
    resume: bool = True,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
    cfg_overrides: Optional[Dict[str, Any]] = None,
    protected_seeds: Optional[Sequence[int]] = None,
    allow_test_rerun: bool = False,
    allow_boundary_best_thr: bool = False,
    _active_test_lock_verified: bool = False,
) -> Dict[str, Any]:
    """Execute `{A, B, C, C2_bg, W, E}` across random seeds and persist `mean ± std` + 2-level bootstrap."""
    if dry_run_val:
        assert not eval_test, "dry_run_val=True strictly requires eval_test=False!"

    seed_list = [int(s) for s in seeds]
    eff_protected = (
        set(int(s) for s in protected_seeds)
        if protected_seeds is not None
        else ({PROTECTED_ROOT_SEED} if not smoke_test else set())
    )
    eval_split = "test" if eval_test else "val"
    out_tag = "dryrun_val" if dry_run_val else eval_split
    summaries: List[Dict[str, Any]] = []

    root_paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )
    persist_exp_dir = os.path.dirname(root_paths.reports_dir)
    seed42_sha_path = os.path.join(root_paths.reports_dir, "seed42_checkpoints_sha256.json")

    if PROTECTED_ROOT_SEED in seed_list and not smoke_test and os.path.isfile(seed42_sha_path):
        verify_seed_checkpoints_sha256(root_paths.runs_dir, seed42_sha_path, datasets=(ds_name,))

    locked_cfg_doc: Optional[Dict[str, Any]] = None
    if eval_test:
        locked_cfg_path = os.path.join(root_paths.reports_dir, "locked_config_test.json")
        if not os.path.isfile(locked_cfg_path):
            locked_cfg_doc = build_locked_test_config(
                datasets=(ds_name,),
                seeds=seed_list,
                smoke_test=smoke_test,
                use_google_drive=use_google_drive,
                drive_project_dir=drive_project_dir,
                local_work_dir=local_work_dir,
                allow_boundary_best_thr=allow_boundary_best_thr,
                out_path=locked_cfg_path,
            )
        else:
            with open(locked_cfg_path, "r", encoding="utf-8") as lf:
                locked_cfg_doc = json.load(lf)
        if not _active_test_lock_verified:
            acquire_one_shot_test_unlock_guard(
                persist_exp_dir=persist_exp_dir,
                locked_config_path=locked_cfg_path,
                datasets=(ds_name,),
                seeds=seed_list,
                repo_dir=root_paths.persist_dir,
                allow_test_rerun=allow_test_rerun,
            )

    for seed in seed_list:
        set_seed(seed)
        forbid_train_seed = bool((seed in eff_protected) or eval_test or dry_run_val)
        cfg = build_default_cfg(smoke_test=smoke_test, seed=seed)
        if cfg_overrides:
            cfg.update(cfg_overrides)

        seed_paths = build_workspace_paths(
            smoke_test=smoke_test,
            use_google_drive=use_google_drive,
            drive_project_dir=drive_project_dir,
            local_work_dir=local_work_dir,
            seed_subdir=f"seed_{seed}",
        )
        seed_paths = prepare_seed_paths_with_root_reuse(
            ds_name=ds_name,
            seed=seed,
            cfg=cfg,
            root_paths=root_paths,
            seed_paths=seed_paths,
            resume=resume,
            require_c2_bg=True,
        )

        if dry_run_val:
            val_abl_p = os.path.join(
                seed_paths.reports_dir, f"{ds_name}_stage2_ablation_val.json"
            )
            locked_seed_cfg = extract_locked_seed_cfg_from_val_json(
                val_abl_p,
                runs_dir=seed_paths.runs_dir,
                allow_boundary_best_thr=allow_boundary_best_thr,
            )
            abl_res = evaluate_stage2_locked_test_for_dataset(
                ds_name=ds_name,
                locked_seed_cfg=locked_seed_cfg,
                pad_ratio=0.25,
                smoke_test=smoke_test,
                eval_test=False,
                dry_run_val=True,
                resume=resume,
                recompute_eval=True,
                seed=seed,
                paths=seed_paths,
                cfg=cfg,
                verify_against_val_json=val_abl_p,
            )
            if seed == PROTECTED_ROOT_SEED and not smoke_test:
                verify_seed42_val_against_run0012_reference(
                    ds_name=ds_name,
                    eval_summary=abl_res,
                    reference_reports_dir=root_paths.reports_dir,
                )
            abl_copy = dict(abl_res)
            abl_copy["_reports_dir"] = seed_paths.reports_dir
            summaries.append(abl_copy)
        elif eval_test:
            assert locked_cfg_doc is not None
            locked_seed_cfg = locked_cfg_doc["by_dataset"][ds_name][str(seed)]
            base_test = run_full_benchmark_experiment(
                ds_name=ds_name,
                cfg=cfg,
                paths=seed_paths,
                seed=seed,
                resume=resume,
                eval_test=True,
                smoke_test=smoke_test,
                forbid_training=True,
            )
            abl_test = evaluate_stage2_locked_test_for_dataset(
                ds_name=ds_name,
                locked_seed_cfg=locked_seed_cfg,
                pad_ratio=0.25,
                smoke_test=smoke_test,
                eval_test=True,
                dry_run_val=False,
                resume=resume,
                seed=seed,
                paths=seed_paths,
                cfg=cfg,
            )
            merged_test = dict(abl_test)
            merged_test["image_level_cls_ablation"] = base_test.get("image_level_cls_ablation")
            merged_test["_reports_dir"] = seed_paths.reports_dir
            summaries.append(merged_test)
        else:
            if resume:
                _try_reuse_root_report_json(
                    ds_name=ds_name,
                    seed=seed,
                    eval_split="val",
                    smoke_test=smoke_test,
                    cfg=cfg,
                    root_paths=root_paths,
                    seed_paths=seed_paths,
                )
            base_val = run_full_benchmark_experiment(
                ds_name=ds_name,
                cfg=cfg,
                paths=seed_paths,
                seed=seed,
                resume=resume,
                eval_test=False,
                smoke_test=smoke_test,
                forbid_training=forbid_train_seed,
            )
            # P0-1: Run locked C* = C2_bg immediately after baseline (skipping C_ctx on new seeds)
            abl_val = run_stage2_ablation_for_dataset(
                ds_name=ds_name,
                variants=("c2_bg",),
                pad_ratio=0.25,
                cb_beta=0.999,
                la_tau=0.35,
                smoke_test=smoke_test,
                eval_test=False,
                resume=resume,
                seed=seed,
                paths=seed_paths,
                cfg=cfg,
                forbid_training=forbid_train_seed,
            )
            if seed == PROTECTED_ROOT_SEED and not smoke_test:
                verify_seed42_val_against_run0012_reference(
                    ds_name=ds_name,
                    eval_summary=abl_val,
                    reference_reports_dir=root_paths.reports_dir,
                )
            merged_val = dict(abl_val)
            merged_val["image_level_cls_ablation"] = base_val.get("image_level_cls_ablation")
            merged_val["_reports_dir"] = seed_paths.reports_dir
            summaries.append(merged_val)

        if seed == PROTECTED_ROOT_SEED and not smoke_test and os.path.isfile(seed42_sha_path):
            verify_seed_checkpoints_sha256(root_paths.runs_dir, seed42_sha_path, datasets=(ds_name,))

    agg = aggregate_seed_results(
        summaries,
        expected_keys=LOCKED_DETECTION_KEYS,
        filter_to_expected_keys=True,
    )
    out_json = os.path.join(root_paths.reports_dir, f"{ds_name}_multiseed_{out_tag}.json")
    out_csv = os.path.join(root_paths.reports_dir, f"{ds_name}_multiseed_{out_tag}.csv")
    atomic_write_json(out_json, agg)

    subset_main = "Official Test" if eval_test else ("Dry-Run Val" if dry_run_val else "Val")
    df_rows = _build_multiseed_csv_rows(
        ds_name, subset_main, seed_list, agg["official_aggregated"]
    )
    if "clean_test_aggregated" in agg:
        cinfo = agg["clean_test_aggregated"]
        df_rows.extend(
            _build_multiseed_csv_rows(
                ds_name,
                f"Clean Test (-{cinfo['excluded_count']} SHA256)",
                seed_list,
                cinfo["detection_aggregated"],
            )
        )
    df_ms = pd.DataFrame(df_rows)
    df_ms.to_csv(out_csv, index=False)

    # Automatically refresh cross-dataset Holm-Bonferroni summary when >= 2 datasets exist
    existing_ds_aggs: Dict[str, Dict[str, Any]] = {}
    for cand_ds in ALL_BENCHMARK_DATASETS:
        cand_p = os.path.join(root_paths.reports_dir, f"{cand_ds}_multiseed_{out_tag}.json")
        if os.path.isfile(cand_p):
            with open(cand_p, "r", encoding="utf-8") as cf:
                existing_ds_aggs[cand_ds] = json.load(cf)
    if len(existing_ds_aggs) >= 2:
        compute_cross_dataset_holm_summary(
            existing_ds_aggs,
            alpha=0.05,
            out_dir=root_paths.reports_dir,
            eval_split=out_tag,
        )

    print(f"\n📊 KẾT QUẢ ĐA SEED ({ds_name}, seeds={seed_list}, split={out_tag.upper()}):")
    print(df_ms.to_string(index=False))
    print(f"💾 Đã lưu báo cáo đa seed tại: {out_json} và {out_csv}")
    return agg


def run_multi_seed_suite(
    datasets: Sequence[str] = ALL_BENCHMARK_DATASETS,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    smoke_test: bool = False,
    eval_test: bool = False,
    dry_run_val: bool = False,
    resume: bool = True,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
    allow_test_rerun: bool = False,
    allow_boundary_best_thr: bool = False,
) -> Dict[str, Any]:
    """Run multi-seed pipeline across all benchmarks and generate unified 3-dataset Holm summary."""
    if dry_run_val:
        assert not eval_test, "dry_run_val=True strictly requires eval_test=False!"
    seed_list = [int(s) for s in seeds]
    root_paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )
    prepare_all_benchmarks(
        root_paths.datasets_dir,
        root_paths.raw_dir,
        seed=DATASET_SPLIT_SEED,
        resume=resume,
    )

    if eval_test:
        locked_cfg_path = os.path.join(root_paths.reports_dir, "locked_config_test.json")
        if not os.path.isfile(locked_cfg_path):
            build_locked_test_config(
                datasets=datasets,
                seeds=seed_list,
                smoke_test=smoke_test,
                use_google_drive=use_google_drive,
                drive_project_dir=drive_project_dir,
                local_work_dir=local_work_dir,
                allow_boundary_best_thr=allow_boundary_best_thr,
                out_path=locked_cfg_path,
            )
        acquire_one_shot_test_unlock_guard(
            persist_exp_dir=os.path.dirname(root_paths.reports_dir),
            locked_config_path=locked_cfg_path,
            datasets=datasets,
            seeds=seed_list,
            repo_dir=root_paths.persist_dir,
            allow_test_rerun=allow_test_rerun,
        )

    by_dataset: Dict[str, Dict[str, Any]] = {}
    for ds in datasets:
        by_dataset[ds] = run_multi_seed_experiment(
            ds_name=ds,
            seeds=seed_list,
            smoke_test=smoke_test,
            eval_test=eval_test,
            dry_run_val=dry_run_val,
            resume=resume,
            use_google_drive=use_google_drive,
            drive_project_dir=drive_project_dir,
            local_work_dir=local_work_dir,
            allow_test_rerun=allow_test_rerun,
            allow_boundary_best_thr=allow_boundary_best_thr,
            _active_test_lock_verified=bool(eval_test),
        )

    out_tag = "dryrun_val" if dry_run_val else ("test" if eval_test else "val")
    holm_summary = compute_cross_dataset_holm_summary(
        by_dataset, alpha=0.05, out_dir=root_paths.reports_dir, eval_split=out_tag
    )
    return {"by_dataset": by_dataset, "holm_summary": holm_summary}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-seed benchmark ({A, B, C, C2_bg, W, E}), Holm inference & one-shot TEST guard."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(ALL_BENCHMARK_DATASETS),
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEEDS),
    )
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument(
        "--dry-run-val",
        action="store_true",
        help="Execute the locked test evaluation code path on split='val' (EVAL_TEST=False).",
    )
    parser.add_argument(
        "--build-locked-test-config",
        action="store_true",
        help="Freeze VAL fusion/alpha/BestThr & checkpoint SHA-256s into locked_config_test.json without touching TEST.",
    )
    parser.add_argument(
        "--snapshot-seed42-sha256",
        action="store_true",
        help="Snapshot and verify all seed=42 checkpoints on Drive into seed42_checkpoints_sha256.json.",
    )
    parser.add_argument(
        "--eval-test",
        action="store_true",
        help="Unlock one-shot TEST evaluation (creates TEST_UNLOCK.lock; requires user approval!).",
    )
    parser.add_argument(
        "--allow-test-rerun",
        action="store_true",
        help="Explicit override to re-run when TEST_UNLOCK.lock already exists.",
    )
    parser.add_argument(
        "--allow-boundary-best-thr",
        action="store_true",
        help="Explicit user override if BestThr hit [0.05, 0.70] boundary (STOP #6).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    root_p = build_workspace_paths(smoke_test=args.smoke_test)
    if args.snapshot_seed42_sha256:
        out_sha_p = os.path.join(root_p.reports_dir, "seed42_checkpoints_sha256.json")
        snap = snapshot_seed_checkpoints_sha256(
            root_p.runs_dir, datasets=args.datasets, seed=PROTECTED_ROOT_SEED, out_json=out_sha_p
        )
        ver = verify_seed_checkpoints_sha256(root_p.runs_dir, out_sha_p, datasets=args.datasets)
        print(f"✅ Đã chụp & xác minh SHA-256 cho {ver['verified_files']} file checkpoint seed=42: {out_sha_p}")
    elif args.build_locked_test_config:
        build_locked_test_config(
            datasets=args.datasets,
            seeds=args.seeds,
            smoke_test=args.smoke_test,
            allow_boundary_best_thr=args.allow_boundary_best_thr,
        )
    else:
        run_multi_seed_suite(
            datasets=args.datasets,
            seeds=args.seeds,
            smoke_test=args.smoke_test,
            eval_test=args.eval_test,
            dry_run_val=args.dry_run_val,
            resume=not args.no_resume,
            allow_test_rerun=args.allow_test_rerun,
            allow_boundary_best_thr=args.allow_boundary_best_thr,
        )
