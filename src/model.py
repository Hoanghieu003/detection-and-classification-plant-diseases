"""Model constructors, checkpoint loading, parameter counting & unified GFLOPs profiling."""

import copy
from typing import Any, Dict, Iterable, Optional, Tuple

import timm
import torch
from torch.utils.flop_counter import FlopCounterMode

from .config import get_device


def count_parameters(nn_module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in nn_module.parameters()))


def create_classifier(
    backbone: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.25,
    device: Optional[str] = None,
) -> torch.nn.Module:
    dev = device or get_device()
    return timm.create_model(
        backbone, pretrained=pretrained, num_classes=num_classes, drop_rate=drop_rate
    ).to(dev)


def load_classifier(ckpt_path: str, device: Optional[str] = None) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    dev = device or get_device()
    ckpt = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = timm.create_model(
        ckpt["backbone"], pretrained=False, num_classes=ckpt["num_classes"]
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def measure_model_gflops(nn_module: torch.nn.Module, input_shape: Tuple[int, ...]) -> float:
    """Measure GFLOPs (standard 2xMACs convention) uniformly via PyTorch FlopCounterMode."""
    m_copy = copy.deepcopy(nn_module).eval().cpu().float()
    dummy = torch.zeros(input_shape, dtype=torch.float32)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        _ = m_copy(dummy)
    gflops = float(fc.get_total_flops()) / 1e9
    del m_copy, dummy
    return gflops


def build_gflops_profile(
    gflops_1s_n: float,
    gflops_1s_s: float,
    gflops_s1: float,
    gflops_s2_per_box: float,
    k_grid: Iterable[int] = (1, 2, 5, 10, 15, 20, 30, 50),
) -> Dict[str, Any]:
    """Build K-dependent GFLOPs profile and breakeven point K* vs 1-Stage YOLO12s."""
    breakeven_k = (gflops_1s_s - gflops_s1) / max(1e-9, gflops_s2_per_box)
    return {
        "gflops_1stage_n": round(gflops_1s_n, 3),
        "gflops_1stage_s": round(gflops_1s_s, 3),
        "gflops_stage1": round(gflops_s1, 3),
        "gflops_stage2_per_box": round(gflops_s2_per_box, 3),
        "breakeven_k_vs_1stage_s": round(breakeven_k, 2),
        "by_num_boxes": {
            str(k): {
                "1stage_n": round(gflops_1s_n, 2),
                "1stage_s": round(gflops_1s_s, 2),
                "2stage": round(gflops_s1 + k * gflops_s2_per_box, 2),
            }
            for k in k_grid
        },
    }
