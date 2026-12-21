"""Modular reproducible benchmark package for 1-Stage vs 2-Stage Plant Disease Detection."""

from .config import (
    SCHEMA_VERSION,
    DEFAULT_DRIVE_PROJECT_DIR,
    DEFAULT_LOCAL_WORK_DIR,
    WorkspacePaths,
    build_default_cfg,
    build_workspace_paths,
    set_seed,
    get_device,
    atomic_write_json,
    sync_workspace_symlinks,
    save_env_versions,
)

from .stage2_ablation import (
    ClassBalancedLogitAdjustedLoss,
    LetterboxSquare,
    ModelEMA,
    classify_proposals_by_gt_iou,
    compute_bg_suppressed_scores,
    generate_stage2_ablation_summary_tables,
    run_stage2_ablation_for_dataset,
    sync_baseline_eval_on_current_device,
)

__all__ = [
    "SCHEMA_VERSION",
    "DEFAULT_DRIVE_PROJECT_DIR",
    "DEFAULT_LOCAL_WORK_DIR",
    "WorkspacePaths",
    "build_default_cfg",
    "build_workspace_paths",
    "set_seed",
    "get_device",
    "atomic_write_json",
    "sync_workspace_symlinks",
    "save_env_versions",
    "LetterboxSquare",
    "ClassBalancedLogitAdjustedLoss",
    "ModelEMA",
    "classify_proposals_by_gt_iou",
    "compute_bg_suppressed_scores",
    "sync_baseline_eval_on_current_device",
    "run_stage2_ablation_for_dataset",
    "generate_stage2_ablation_summary_tables",
]
