"""Centralized configuration, deterministic seeding, workspace paths & metadata logging."""

from dataclasses import dataclass
import json
import os
import random
import shutil
import sys
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch

SCHEMA_VERSION = "v3_val_locked_bootstrap_gflops"
DATASET_SPLIT_SEED: int = 42
DEFAULT_DRIVE_PROJECT_DIR = "/content/drive/MyDrive/two_stage_benchmark"
DEFAULT_LOCAL_WORK_DIR = "/content/two_stage_benchmark"

SYMLINK_ITEMS = [
    "AGENTS.md",
    "RESEARCH_PLAN.md",
    "experiments.md",
    "requirement.md",
    "hypotheses.md",
    "literature.md",
    "duplicates_train_test.csv",
    ".agent",
    "src",
    "tests",
]


@dataclass
class WorkspacePaths:
    """Resolved local SSD & persistent Google Drive paths for datasets, runs, and reports."""

    base_dir: str
    datasets_dir: str
    raw_dir: str
    persist_dir: str
    runs_dir: str
    reports_dir: str
    drive_project_dir: str
    duplicates_csv: str
    drive_mounted: bool


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def set_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_write_json(path: str, obj: Any) -> None:
    """Atomically persist JSON via temporary file rename to avoid partial writes."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


def build_default_cfg(smoke_test: bool = True, seed: int = 42) -> Dict[str, Any]:
    """Return unified hyperparameter & fair evaluation configuration.

    Hyperparameters and evaluation protocol strictly match the locked research specification:
    - topk_per_box = 1 (fair COCO mAP parity with YOLO.predict)
    - eval_conf_thr = 0.001, eval_iou_thr = 0.60, eval_max_det = 100
    - op_conf_thr = 0.20 (operating threshold for error decomposition, latency & GFLOPs/img)
    """
    return {
        "seed": int(seed),
        "det_epochs": 1 if smoke_test else 30,
        "cls_epochs": 1 if smoke_test else 25,
        "det_imgsz": 640,
        "cls_imgsz": 224,
        "det_batch": 16,
        "cls_batch": 64,
        "cls_backbone": "efficientnet_b0",
        "cls_lr": 5e-4,
        "pad_ratio": 0.08,
        "workers": 2,
        # Fair evaluation protocol
        "eval_conf_thr": 0.001,
        "eval_iou_thr": 0.60,
        "eval_max_det": 100,
        "topk_per_box": 1,
        "op_conf_thr": 0.20,
        "alpha_grid": [0.4, 0.5, 0.6] if smoke_test else [0.3, 0.4, 0.5, 0.6, 0.7],
        # Paired image-level bootstrap on mAP@50
        "bootstrap_n": 200 if smoke_test else 2000,
        # Smoke-test subsampling (full run always uses 100% of data)
        "det_fraction": 0.12 if smoke_test else 1.0,
        "smoke_max_cls_train": 256 if smoke_test else None,
        "smoke_max_cls_val": 128 if smoke_test else None,
        "smoke_max_eval_imgs": 48 if smoke_test else None,
    }


def sync_workspace_symlinks(
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_root: str = "/content",
    items: Optional[Iterable[str]] = None,
) -> List[str]:
    """Restore symlinks from persistent Drive workspace into local_root (e.g. /content)."""
    linked: List[str] = []
    if not os.path.exists(drive_project_dir):
        return linked

    for item_name in (items if items is not None else SYMLINK_ITEMS):
        src_item = os.path.join(drive_project_dir, item_name)
        dst_item = os.path.join(local_root, item_name)
        if not os.path.exists(src_item):
            continue
        if os.path.realpath(dst_item) == os.path.realpath(src_item):
            linked.append(item_name)
            continue
        if os.path.islink(dst_item) or os.path.isfile(dst_item):
            os.remove(dst_item)
        elif os.path.isdir(dst_item):
            shutil.rmtree(dst_item)
        os.symlink(src_item, dst_item)
        linked.append(item_name)
    return linked


def build_workspace_paths(
    smoke_test: bool = True,
    use_google_drive: bool = True,
    drive_project_dir: str = DEFAULT_DRIVE_PROJECT_DIR,
    local_work_dir: str = DEFAULT_LOCAL_WORK_DIR,
    seed_subdir: Optional[str] = None,
) -> WorkspacePaths:
    """Resolve local SSD dataset directories and persistent Drive run/report directories."""
    drive_mounted = bool(use_google_drive and os.path.exists("/content/drive/MyDrive"))
    persist_dir = drive_project_dir if drive_mounted else local_work_dir
    exp_subdir = "smoke_test" if smoke_test else "full_run"
    if seed_subdir:
        runs_dir = os.path.join(persist_dir, exp_subdir, seed_subdir, "runs")
        reports_dir = os.path.join(persist_dir, exp_subdir, seed_subdir, "reports")
    else:
        runs_dir = os.path.join(persist_dir, exp_subdir, "runs")
        reports_dir = os.path.join(persist_dir, exp_subdir, "reports")

    datasets_dir = os.path.join(local_work_dir, "datasets")
    raw_dir = os.path.join(datasets_dir, "_raw")
    duplicates_csv = os.path.join(persist_dir, "duplicates_train_test.csv")
    if not os.path.exists(duplicates_csv):
        alt_csv = os.path.join(drive_project_dir, "duplicates_train_test.csv")
        if os.path.exists(alt_csv):
            duplicates_csv = alt_csv

    for d in [local_work_dir, datasets_dir, raw_dir, runs_dir, reports_dir]:
        os.makedirs(d, exist_ok=True)

    return WorkspacePaths(
        base_dir=local_work_dir,
        datasets_dir=datasets_dir,
        raw_dir=raw_dir,
        persist_dir=persist_dir,
        runs_dir=runs_dir,
        reports_dir=reports_dir,
        drive_project_dir=drive_project_dir,
        duplicates_csv=duplicates_csv,
        drive_mounted=drive_mounted,
    )


def save_env_versions(
    reports_dir: str,
    smoke_test: bool,
    eval_test: bool,
    resume: bool,
    drive_mounted: bool,
    persist_dir: str,
) -> Dict[str, Any]:
    """Record pinned library & hardware versions to reports_dir/env_versions.json."""
    def _ver(mod_name: str) -> str:
        try:
            mod = __import__(mod_name)
            return str(getattr(mod, "__version__", "unknown"))
        except Exception:
            return "not_installed"

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    env_versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": _ver("torchvision"),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": gpu_name,
        "ultralytics": _ver("ultralytics"),
        "timm": _ver("timm"),
        "pycocotools": _ver("pycocotools"),
        "numpy": _ver("numpy"),
        "pandas": _ver("pandas"),
        "scikit_learn": _ver("sklearn"),
        "scipy": _ver("scipy"),
        "seaborn": _ver("seaborn"),
        "smoke_test": bool(smoke_test),
        "eval_test": bool(eval_test),
        "resume": bool(resume),
        "dataset_split_seed": DATASET_SPLIT_SEED,
        "drive_mounted": bool(drive_mounted),
        "persist_dir": persist_dir,
    }
    atomic_write_json(os.path.join(reports_dir, "env_versions.json"), env_versions)
    return env_versions
