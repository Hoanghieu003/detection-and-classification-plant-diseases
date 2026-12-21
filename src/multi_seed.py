"""Multi-seed runner & statistical aggregator (`mean ± std`) for Official & Clean Test metrics."""

import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

from .config import (
    DEFAULT_DRIVE_PROJECT_DIR,
    DEFAULT_LOCAL_WORK_DIR,
    WorkspacePaths,
    atomic_write_json,
    build_default_cfg,
    build_workspace_paths,
    set_seed,
)
from .eval import run_full_benchmark_experiment

DEFAULT_SEEDS = (42, 123, 2026)
AGG_METRIC_KEYS = (
    "mAP50",
    "box_weighted_mAP50",
    "mAP50_95",
    "agnostic_AP50",
    "loc_recall@50",
    "matched_top1_acc",
    "matched_macro_f1",
    "e2e_gt_correct_rate",
    "e2e_f1",
    "neg_fp_per_img",
    "neg_false_alarm_rate",
)


def _has_completed_seed_checkpoints(
    ds_runs_dir: str,
    cfg: Dict[str, Any],
    seed: int,
) -> bool:
    """Verify whether `ds_runs_dir` already holds completed YOLO & Classifier checkpoints for `seed`."""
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
            if (
                not meta.get("completed", False)
                or int(meta.get("seed", -1)) != int(seed)
                or int(meta.get("epochs", -1)) != int(cfg["det_epochs"])
                or float(meta.get("fraction", -1.0)) != float(cfg["det_fraction"])
            ):
                return False
        except Exception:
            return False

    for cls_prefix in ("stage2_cls", "whole_image_cls"):
        best_p = os.path.join(ds_runs_dir, f"{cls_prefix}_best.pt")
        last_p = os.path.join(ds_runs_dir, f"{cls_prefix}_last.pt")
        if not (os.path.exists(best_p) and os.path.exists(last_p)):
            return False
        try:
            st = torch.load(last_p, map_location="cpu", weights_only=False)
            if (
                not st.get("completed", False)
                or int(st.get("seed", seed)) != int(seed)
                or int(st.get("target_epochs", -1)) != int(cfg["cls_epochs"])
            ):
                return False
        except Exception:
            return False
    return True


def _try_reuse_root_report_json(
    ds_name: str,
    seed: int,
    eval_split: str,
    smoke_test: bool,
    cfg: Dict[str, Any],
    root_paths: WorkspacePaths,
    seed_paths: WorkspacePaths,
) -> None:
    """Copy root `seed=42` report JSON into `seed_42/reports/` if schema & Priority-1 fields already match."""
    dst_json = os.path.join(seed_paths.reports_dir, f"{ds_name}_results_{eval_split}.json")
    src_json = os.path.join(root_paths.reports_dir, f"{ds_name}_results_{eval_split}.json")
    if os.path.exists(dst_json) or not os.path.exists(src_json):
        return
    try:
        with open(src_json, "r", encoding="utf-8") as f:
            cached = json.load(f)
        pb = cached.get("paired_bootstrap_map50", {})
        det0 = (cached.get("detection_results") or [{}])[0]
        has_p1_fields = (
            bool(cached.get("eval_device_label"))
            and ("1stage_n_vs_1stage_s" in pb)
            and ("box_weighted_mAP50" in det0)
            and ("num_neg_images" in det0)
        )
        has_clean_if_test = (eval_split != "test") or ("clean_test_evaluation" in cached)
        if (
            cached.get("smoke_test") == bool(smoke_test)
            and cached.get("eval_split") == eval_split
            and int(cached.get("seed", -1)) == int(seed)
            and cached.get("eval_protocol", {}).get("topk_per_box") == cfg["topk_per_box"]
            and cached.get("eval_protocol", {}).get("eval_conf_thr") == cfg["eval_conf_thr"]
            and has_p1_fields
            and has_clean_if_test
        ):
            os.makedirs(seed_paths.reports_dir, exist_ok=True)
            atomic_write_json(dst_json, cached)
            print(
                f"   📄 [Multi-Seed Reuse] Đã kế thừa báo cáo JSON seed={seed} đã chuẩn hóa từ {src_json}."
            )
    except Exception:
        pass


def prepare_seed_paths_with_root_reuse(
    ds_name: str,
    seed: int,
    cfg: Dict[str, Any],
    root_paths: WorkspacePaths,
    seed_paths: WorkspacePaths,
    resume: bool = True,
) -> WorkspacePaths:
    """Reuse completed `seed=42` checkpoints from `full_run/runs` without retraining (~5.6 T4 Units saved).

    Attempts lightweight per-artifact symlinks into `seed_42/runs/<ds_name>` first; if the underlying
    filesystem (e.g. Google Drive FUSE) rejects symlinks, falls back to referencing `root_paths.runs_dir`
    directly while keeping `seed_paths.reports_dir` isolated under `seed_42/reports`.
    """
    if not resume:
        return seed_paths

    seed_ds_dir = os.path.join(seed_paths.runs_dir, ds_name)
    if _has_completed_seed_checkpoints(seed_ds_dir, cfg, seed):
        return seed_paths

    root_ds_dir = os.path.join(root_paths.runs_dir, ds_name)
    if not _has_completed_seed_checkpoints(root_ds_dir, cfg, seed):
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

    if symlink_ok and _has_completed_seed_checkpoints(seed_ds_dir, cfg, seed):
        print(
            f"   🔗 [Multi-Seed Reuse] Đã liên kết checkpoint seed={seed} có sẵn từ "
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
        f"   ♻️ [Multi-Seed Reuse] Tái sử dụng trực tiếp checkpoint seed={seed} đã hoàn tất tại "
        f"{root_ds_dir} (tránh train lại trên Google Drive FUSE)."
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


def _aggregate_detection_lists(
    det_lists_by_seed: List[List[Dict[str, Any]]],
    metric_keys: Sequence[str] = AGG_METRIC_KEYS,
) -> List[Dict[str, Any]]:
    """Compute sample mean & std (ddof=1 when n>=2 else 0.0) per model across seeds."""
    if not det_lists_by_seed:
        return []
    n_models = len(det_lists_by_seed[0])
    agg_rows: List[Dict[str, Any]] = []

    for m_idx in range(n_models):
        model_name = det_lists_by_seed[0][m_idx]["model"]
        row: Dict[str, Any] = {"model": model_name, "num_seeds": len(det_lists_by_seed)}
        for mk in metric_keys:
            raw_vals = [dl[m_idx].get(mk) for dl in det_lists_by_seed]
            if any(v is None for v in raw_vals):
                row[f"{mk}_mean"] = None
                row[f"{mk}_std"] = None
                row[f"{mk}_pct"] = None
                continue
            vals = np.array(raw_vals, dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
            row[f"{mk}_mean"] = mean_v
            row[f"{mk}_std"] = std_v
            if mk == "neg_fp_per_img":
                row[f"{mk}_pct"] = f"{mean_v:.4f} ± {std_v:.4f}"
            else:
                row[f"{mk}_pct"] = f"{mean_v * 100:.2f} ± {std_v * 100:.2f}"
        agg_rows.append(row)
    return agg_rows


def aggregate_seed_results(
    seed_summaries: List[Dict[str, Any]],
    metric_keys: Sequence[str] = AGG_METRIC_KEYS,
) -> Dict[str, Any]:
    """Aggregate multiple single-seed benchmark summaries into `mean ± std` reports.

    Automatically aggregates BOTH Official metrics and Clean Test metrics when present.
    """
    assert len(seed_summaries) > 0, "seed_summaries must be non-empty."
    ds_name = seed_summaries[0]["dataset"]
    eval_split = seed_summaries[0]["eval_split"]
    seeds = [int(s.get("seed", -1)) for s in seed_summaries]

    official_det_lists = [s["detection_results"] for s in seed_summaries]
    official_agg = _aggregate_detection_lists(official_det_lists, metric_keys=metric_keys)

    # Aggregate pairwise mAP@50 deltas across seeds (including A vs B when present)
    delta_stats: Dict[str, Dict[str, Any]] = {}
    for comp_key in ("2stage_vs_1stage_n", "2stage_vs_1stage_s", "1stage_n_vs_1stage_s"):
        if not all(comp_key in s["paired_bootstrap_map50"] for s in seed_summaries):
            continue
        deltas = np.array(
            [s["paired_bootstrap_map50"][comp_key]["delta_obs"] for s in seed_summaries],
            dtype=np.float64,
        )
        mean_d = float(np.mean(deltas))
        std_d = float(np.std(deltas, ddof=1)) if len(deltas) >= 2 else 0.0
        delta_stats[comp_key] = {
            "delta_map50_mean": mean_d,
            "delta_map50_std": std_d,
            "delta_map50_pp": f"{mean_d * 100:+.2f} ± {std_d * 100:.2f}",
            "per_seed_deltas_pp": [round(float(d) * 100, 2) for d in deltas],
        }

    result: Dict[str, Any] = {
        "dataset": ds_name,
        "eval_split": eval_split,
        "seeds": seeds,
        "num_seeds": len(seeds),
        "official_aggregated": official_agg,
        "official_deltas_map50": delta_stats,
    }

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
        clean_agg = _aggregate_detection_lists(clean_det_lists, metric_keys=metric_keys)
        clean_deltas: Dict[str, Dict[str, Any]] = {}
        for comp_key in ("2stage_vs_1stage_n", "2stage_vs_1stage_s", "1stage_n_vs_1stage_s"):
            if not all(comp_key in c["paired_bootstrap_map50"] for c in clean_entries):
                continue
            deltas = np.array(
                [c["paired_bootstrap_map50"][comp_key]["delta_obs"] for c in clean_entries],
                dtype=np.float64,
            )
            mean_d = float(np.mean(deltas))
            std_d = float(np.std(deltas, ddof=1)) if len(deltas) >= 2 else 0.0
            clean_deltas[comp_key] = {
                "delta_map50_mean": mean_d,
                "delta_map50_std": std_d,
                "delta_map50_pp": f"{mean_d * 100:+.2f} ± {std_d * 100:.2f}",
                "per_seed_deltas_pp": [round(float(d) * 100, 2) for d in deltas],
            }
        result["clean_test_aggregated"] = {
            "excluded_count": clean_entries[0]["excluded_count"],
            "num_clean_images": clean_entries[0]["num_clean_images"],
            "detection_aggregated": clean_agg,
            "deltas_map50": clean_deltas,
        }
    return result


def run_multi_seed_experiment(
    ds_name: str,
    seeds: Iterable[int] = DEFAULT_SEEDS,
    smoke_test: bool = True,
    eval_test: bool = False,
    resume: bool = True,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
    cfg_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Execute benchmark across multiple random seeds and persist `mean ± std` summaries."""
    seed_list = [int(s) for s in seeds]
    eval_split = "test" if eval_test else "val"
    summaries: List[Dict[str, Any]] = []

    root_paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )

    for seed in seed_list:
        set_seed(seed)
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
        )
        if resume:
            _try_reuse_root_report_json(
                ds_name=ds_name,
                seed=seed,
                eval_split=eval_split,
                smoke_test=smoke_test,
                cfg=cfg,
                root_paths=root_paths,
                seed_paths=seed_paths,
            )
        res = run_full_benchmark_experiment(
            ds_name=ds_name,
            cfg=cfg,
            paths=seed_paths,
            seed=seed,
            resume=resume,
            eval_test=eval_test,
            smoke_test=smoke_test,
        )
        summaries.append(res)

    agg = aggregate_seed_results(summaries)
    out_json = os.path.join(root_paths.reports_dir, f"{ds_name}_multiseed_{eval_split}.json")
    out_csv = os.path.join(root_paths.reports_dir, f"{ds_name}_multiseed_{eval_split}.csv")
    atomic_write_json(out_json, agg)

    df_rows = []
    for r in agg["official_aggregated"]:
        row_out = {
            "Dataset": ds_name,
            "Subset": "Official Test" if eval_test else "Val",
            "Model": r["model"],
            "Seeds": str(seed_list),
            "mAP@50 (%)": r["mAP50_pct"],
            "Box-W mAP@50 (%)": r.get("box_weighted_mAP50_pct"),
            "mAP@50:95 (%)": r["mAP50_95_pct"],
            "Loc.Rec@50 (%)": r["loc_recall@50_pct"],
            "Matched Macro-F1 (%)": r["matched_macro_f1_pct"],
            "E2E F1 (%)": r.get("e2e_f1_pct"),
            "Neg FP/Img": r.get("neg_fp_per_img_pct"),
            "Neg FAR (%)": r.get("neg_false_alarm_rate_pct"),
        }
        df_rows.append(row_out)
    if "clean_test_aggregated" in agg:
        cinfo = agg["clean_test_aggregated"]
        for r in cinfo["detection_aggregated"]:
            df_rows.append(
                {
                    "Dataset": ds_name,
                    "Subset": f"Clean Test (-{cinfo['excluded_count']} SHA256)",
                    "Model": r["model"],
                    "Seeds": str(seed_list),
                    "mAP@50 (%)": r["mAP50_pct"],
                    "Box-W mAP@50 (%)": r.get("box_weighted_mAP50_pct"),
                    "mAP@50:95 (%)": r["mAP50_95_pct"],
                    "Loc.Rec@50 (%)": r["loc_recall@50_pct"],
                    "Matched Macro-F1 (%)": r["matched_macro_f1_pct"],
                    "E2E F1 (%)": r.get("e2e_f1_pct"),
                    "Neg FP/Img": r.get("neg_fp_per_img_pct"),
                    "Neg FAR (%)": r.get("neg_false_alarm_rate_pct"),
                }
            )
    df_ms = pd.DataFrame(df_rows)
    df_ms.to_csv(out_csv, index=False)

    print(f"\n📊 KẾT QUẢ ĐA SEED ({ds_name}, seeds={seed_list}, split={eval_split.upper()}):")
    print(df_ms.to_string(index=False))
    print(f"💾 Đã lưu báo cáo đa seed tại: {out_json} và {out_csv}")
    return agg
