"""Multi-seed runner & statistical aggregator (`mean ± std`) for Official & Clean Test metrics."""

import os
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_DRIVE_PROJECT_DIR,
    DEFAULT_LOCAL_WORK_DIR,
    atomic_write_json,
    build_default_cfg,
    build_workspace_paths,
    set_seed,
)
from .eval import run_full_benchmark_experiment

DEFAULT_SEEDS = (42, 123, 2026)
AGG_METRIC_KEYS = (
    "mAP50",
    "mAP50_95",
    "agnostic_AP50",
    "loc_recall@50",
    "matched_top1_acc",
    "matched_macro_f1",
    "e2e_gt_correct_rate",
    "e2e_f1",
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
            vals = np.array([dl[m_idx][mk] for dl in det_lists_by_seed], dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
            row[f"{mk}_mean"] = mean_v
            row[f"{mk}_std"] = std_v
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

    # Aggregate 2-Stage minus 1-Stage deltas across seeds
    delta_stats: Dict[str, Dict[str, Any]] = {}
    for comp_key in ("2stage_vs_1stage_n", "2stage_vs_1stage_s"):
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
        for comp_key in ("2stage_vs_1stage_n", "2stage_vs_1stage_s"):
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
    root_paths = build_workspace_paths(
        smoke_test=smoke_test,
        use_google_drive=use_google_drive,
        drive_project_dir=drive_project_dir,
        local_work_dir=local_work_dir,
    )
    out_json = os.path.join(root_paths.reports_dir, f"{ds_name}_multiseed_{eval_split}.json")
    out_csv = os.path.join(root_paths.reports_dir, f"{ds_name}_multiseed_{eval_split}.csv")
    atomic_write_json(out_json, agg)

    df_rows = []
    for r in agg["official_aggregated"]:
        df_rows.append(
            {
                "Dataset": ds_name,
                "Subset": "Official Test" if eval_test else "Val",
                "Model": r["model"],
                "Seeds": str(seed_list),
                "mAP@50 (%)": r["mAP50_pct"],
                "mAP@50:95 (%)": r["mAP50_95_pct"],
                "Loc.Rec@50 (%)": r["loc_recall@50_pct"],
                "Matched Macro-F1 (%)": r["matched_macro_f1_pct"],
            }
        )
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
                    "mAP@50:95 (%)": r["mAP50_95_pct"],
                    "Loc.Rec@50 (%)": r["loc_recall@50_pct"],
                    "Matched Macro-F1 (%)": r["matched_macro_f1_pct"],
                }
            )
    df_ms = pd.DataFrame(df_rows)
    df_ms.to_csv(out_csv, index=False)

    print(f"\n📊 KẾT QUẢ ĐA SEED ({ds_name}, seeds={seed_list}, split={eval_split.upper()}):")
    print(df_ms.to_string(index=False))
    print(f"💾 Đã lưu báo cáo đa seed tại: {out_json} và {out_csv}")
    return agg
