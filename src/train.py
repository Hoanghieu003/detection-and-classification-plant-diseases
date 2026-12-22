"""Training & checkpoint-resume routines for YOLO detectors (1-Stage / Stage 1) and timm classifiers."""

from collections import Counter
import json
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import atomic_write_json, get_device, set_seed
from .dataset import ManifestImageDataset, get_cls_transforms
from .model import count_parameters, create_classifier, load_classifier


def train_classifier(
    train_manifest: str,
    val_manifest: str,
    num_classes: int,
    save_path: str,
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 5e-4,
    backbone: str = "efficientnet_b0",
    imgsz: int = 224,
    resume: bool = True,
    max_train_items: Optional[int] = None,
    max_val_items: Optional[int] = None,
    seed: int = 42,
    workers: int = 2,
    device: Optional[str] = None,
    forbid_training: bool = False,
) -> Tuple[torch.nn.Module, Dict[str, Any], List[Dict[str, Any]]]:
    """Train classifier (EfficientNet-B0) with mild class-balanced CE loss & per-epoch resume.

    Selects best checkpoint strictly on VAL Macro-F1 (never touches TEST).
    """
    dev = device or get_device()
    set_seed(seed)
    last_path = (
        save_path.replace("_best.pt", "_last.pt")
        if "_best.pt" in save_path
        else save_path + ".last"
    )

    if resume and os.path.exists(save_path) and os.path.exists(last_path):
        try:
            last_state = torch.load(last_path, map_location=dev, weights_only=False)
        except Exception as e:
            raise RuntimeError(
                f"Corrupt classifier last-checkpoint {last_path} (refusing silent retrain): {e}"
            ) from e
        last_seed = last_state.get("seed")
        if last_seed is not None and int(last_seed) != int(seed):
            raise RuntimeError(
                f"Classifier resume seed mismatch at {last_path}: "
                f"checkpoint seed={last_seed} != requested seed={seed}."
            )
        if last_state.get("completed", False) and int(last_state.get("target_epochs", -1)) == int(epochs):
            try:
                model, ckpt = load_classifier(save_path, device=dev)
            except Exception as e:
                raise RuntimeError(
                    f"Corrupt classifier best-checkpoint {save_path} (refusing silent retrain): {e}"
                ) from e
            best_seed = ckpt.get("seed")
            if best_seed is not None and int(best_seed) != int(seed):
                raise RuntimeError(
                    f"Classifier best-checkpoint seed mismatch at {save_path}: "
                    f"checkpoint seed={best_seed} != requested seed={seed}."
                )
            print(
                f"   ⏭️ [Resume] Đã có Classifier hoàn chỉnh tại {os.path.basename(save_path)} "
                f"(seed={seed}, Best Val Acc={ckpt['best_val_acc']:.4f}, Macro-F1={ckpt['best_val_macro_f1']:.4f})"
            )
            return model, ckpt, last_state.get("history", [])

    if forbid_training:
        raise RuntimeError(
            f"forbid_training=True (protected seed={seed}): refusing to train or overwrite "
            f"classifier checkpoint {save_path}."
        )

    train_tf, eval_tf = get_cls_transforms(imgsz)
    train_ds = ManifestImageDataset(
        train_manifest, transform=train_tf, max_items=max_train_items, seed=seed
    )
    val_ds = ManifestImageDataset(
        val_manifest, transform=eval_tf, max_items=max_val_items, seed=seed + 1
    )

    # Mild inverse-power (0.35) class weighting clipped to [0.5, 4.0]
    counts = Counter(int(x["label"]) for x in train_ds.items)
    total = len(train_ds)
    weights = torch.ones(num_classes, dtype=torch.float32)
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        if cnt > 0:
            w = (total / (num_classes * cnt)) ** 0.35
            weights[c] = float(np.clip(w, 0.5, 4.0))
    weights = weights.to(dev)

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
        num_classes=num_classes,
        pretrained=True,
        drop_rate=0.25,
        device=dev,
    )
    n_params = count_parameters(model)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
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
                f"Corrupt mid-epoch classifier checkpoint {last_path} (refusing silent retrain): {e}"
            ) from e
        st_seed = st.get("seed")
        if st_seed is not None and int(st_seed) != int(seed):
            raise RuntimeError(
                f"Mid-epoch classifier seed mismatch at {last_path}: "
                f"checkpoint seed={st_seed} != requested seed={seed}."
            )
        if int(st.get("target_epochs", -1)) == int(epochs) and 1 <= int(st.get("epoch", 0)) < int(epochs):
            model.load_state_dict(st["state_dict"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            if st.get("scaler") is not None:
                scaler.load_state_dict(st["scaler"])
            start_epoch = int(st["epoch"]) + 1
            best_score = float(st.get("best_score", -1.0))
            history = st.get("history", [])
            print(
                f"   🔄 [Resume] Tiếp tục huấn luyện Classifier (seed={seed}) từ epoch {start_epoch}/{epochs}..."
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
            tr_loss += loss.item() * len(yb)
        scheduler.step()
        tr_loss /= max(1, len(train_ds))

        # Validate strictly on VAL split (never touch TEST)
        model.eval()
        val_preds, val_targets = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(dev, non_blocking=pin_mem)
                with torch.amp.autocast("cuda", enabled=(dev == "cuda")):
                    logits = model(xb)
                val_preds.extend(logits.argmax(dim=1).cpu().tolist())
                val_targets.extend(yb.tolist())

        val_acc = float(accuracy_score(val_targets, val_preds))
        present_labels = sorted(set(int(y) for y in val_targets))
        val_f1 = (
            float(
                f1_score(
                    val_targets,
                    val_preds,
                    labels=present_labels,
                    average="macro",
                    zero_division=0,
                )
            )
            if present_labels
            else 0.0
        )
        history.append(
            {
                "epoch": ep,
                "train_loss": tr_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
            }
        )

        score = val_f1 + 1e-4 * val_acc
        if score > best_score:
            best_score = score
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "backbone": backbone,
                    "num_classes": num_classes,
                    "imgsz": imgsz,
                    "best_val_acc": val_acc,
                    "best_val_macro_f1": val_f1,
                    "n_params": n_params,
                    "seed": seed,
                },
                save_path,
            )

        torch.save(
            {
                "epoch": ep,
                "target_epochs": epochs,
                "completed": (ep == epochs),
                "best_score": best_score,
                "history": history,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "seed": seed,
            },
            last_path,
        )

        if ep in (1, 10, 20, epochs):
            print(
                f"   [Cls Ep {ep:02d}/{epochs}] loss={tr_loss:.4f} | "
                f"val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}"
            )

    elapsed = time.time() - t0
    ckpt = torch.load(save_path, map_location=dev, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(
        f"   ✅ Hoàn tất Classifier ({backbone}, {n_params/1e6:.2f}M params) trong {elapsed:.1f}s | "
        f"Best Val Acc={ckpt['best_val_acc']:.4f}, Macro-F1={ckpt['best_val_macro_f1']:.4f}"
    )
    return model, ckpt, history


def train_or_resume_yolo(
    weights_init: str,
    data_yaml: str,
    project_dir: str,
    run_name: str,
    cfg: Dict[str, Any],
    resume: bool = True,
    seed: Optional[int] = None,
    forbid_training: bool = False,
):
    """Train or safely resume Ultralytics YOLO detector with `.done.json` tracking.

    Guards against the Ultralytics 8.4.237 bug where calling `train(resume=True)` on a
    finalized checkpoint (`epoch == -1`) falls back to `coco8.yaml`.
    """
    run_seed = int(cfg.get("seed", 42) if seed is None else seed)
    run_dir = os.path.join(project_dir, run_name)
    best_pt = os.path.join(run_dir, "weights", "best.pt")
    last_pt = os.path.join(run_dir, "weights", "last.pt")
    done_flag = os.path.join(run_dir, ".done.json")

    if resume and os.path.exists(done_flag) and os.path.exists(best_pt):
        try:
            with open(done_flag, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except Exception as e:
            raise RuntimeError(
                f"Corrupt YOLO completion flag {done_flag} (refusing silent retrain): {e}"
            ) from e
        meta_seed = meta.get("seed")
        if meta_seed is not None and int(meta_seed) != int(run_seed):
            raise RuntimeError(
                f"YOLO resume seed mismatch at {done_flag}: "
                f"checkpoint seed={meta_seed} != requested seed={run_seed}."
            )
        if (
            meta.get("completed", True)
            and int(meta.get("epochs", -1)) == int(cfg["det_epochs"])
            and float(meta.get("fraction", -1.0)) == float(cfg["det_fraction"])
            and int(meta.get("seed", run_seed)) == int(run_seed)
        ):
            from ultralytics import YOLO

            print(
                f"   ⏭️ [Resume] Đã có YOLO checkpoint hoàn chỉnh (seed={run_seed}): {run_name}/weights/best.pt"
            )
            return YOLO(best_pt)

    if forbid_training:
        raise RuntimeError(
            f"forbid_training=True (protected seed={run_seed}): refusing to train or overwrite "
            f"YOLO checkpoint {best_pt}."
        )

    from ultralytics import YOLO

    resumed_ok = False
    if resume and os.path.exists(last_pt):
        try:
            ckpt_meta = torch.load(last_pt, map_location="cpu", weights_only=False)
            ckpt_epoch = ckpt_meta.get("epoch", -1)
            ckpt_args = ckpt_meta.get("train_args", {}) or {}
            same_cfg = (
                ckpt_args.get("epochs") == cfg["det_epochs"]
                and ckpt_args.get("fraction") == cfg["det_fraction"]
                and ckpt_args.get("data") == data_yaml
                and ckpt_args.get("seed", run_seed) == run_seed
            )
            if ckpt_epoch >= 0 and same_cfg:
                print(
                    f"   🔄 [Resume] Chạy tiếp {run_name} từ epoch {ckpt_epoch + 1}/{cfg['det_epochs']}..."
                )
                m = YOLO(last_pt)
                m.train(resume=True)
                resumed_ok = True
            else:
                print(
                    f"   ℹ️ Bỏ qua {run_name}/weights/last.pt "
                    f"(epoch={ckpt_epoch}, khớp cấu hình={same_cfg}); train sạch."
                )
        except Exception as e:
            print(
                f"   ⚠️ Không thể đọc/resume {last_pt} ({e}); tiến hành train sạch từ {weights_init}."
            )

    if not resumed_ok:
        m = YOLO(weights_init)
        m.train(
            data=data_yaml,
            epochs=cfg["det_epochs"],
            imgsz=cfg["det_imgsz"],
            batch=cfg["det_batch"],
            fraction=cfg["det_fraction"],
            seed=run_seed,
            workers=cfg["workers"],
            patience=15,
            plots=False,
            verbose=False,
            project=project_dir,
            name=run_name,
            exist_ok=True,
        )

    atomic_write_json(
        done_flag,
        {
            "epochs": cfg["det_epochs"],
            "fraction": cfg["det_fraction"],
            "seed": run_seed,
            "weights_init": weights_init,
            "completed": True,
        },
    )
    return YOLO(best_pt)
