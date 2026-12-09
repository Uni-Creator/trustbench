#!/usr/bin/env python3
"""
Train the CIFAR-10 model variants in this project, one model at a time.

Expected layout (adjust --models-package if yours differs):
    project/
      models/
        __init__.py
        resnet.py
        mobilenet.py
        ...

Run:
    uv run python train_all_models.py --data-dir ./data --output-dir ./runs
    uv run python train_all_models.py --models-package trustbench.models
    uv run python train_all_models.py --list-models

Notes:
- This script assumes model constructors produce 10-class CIFAR-compatible models.
- It deliberately trains sequentially to avoid exhausting GPU memory.
- The official CIFAR-10 test set is used only for final evaluation after training.
- A deterministic validation split is carved out of the official training set.
- Fix the known model-construction bugs before launching the full sweep.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class ModelSpec:
    name: str
    module: str
    class_name: str
    args: tuple = ()


# Each entry is a distinct constructor/configuration to train.
# If your package exports models differently, edit module/class_name here.
MODEL_SPECS = [
    ModelSpec("densenet121", "densenet", "DenseNet121"),
    ModelSpec("densenet169", "densenet", "DenseNet169"),
    ModelSpec("densenet201", "densenet", "DenseNet201"),
    ModelSpec("densenet161", "densenet", "DenseNet161"),
    ModelSpec("densenet_cifar", "densenet", "densenet_cifar"),
    ModelSpec("dla", "dla", "DLA"),
    ModelSpec("simple_dla", "dla_simple", "SimpleDLA"),
    ModelSpec("dpn26", "dpn", "DPN26"),
    ModelSpec("dpn92", "dpn", "DPN92"),
    ModelSpec("efficientnet_b0", "efficientnet", "EfficientNetB0"),
    ModelSpec("googlenet", "googlenet", "GoogLeNet"),
    ModelSpec("lenet", "lenet", "LeNet"),
    ModelSpec("mobilenet", "mobilenet", "MobileNet"),
    ModelSpec("mobilenetv2", "mobilenetv2", "MobileNetV2"),
    ModelSpec("pnasnet_a", "pnasnet", "PNASNetA"),
    ModelSpec("pnasnet_b", "pnasnet", "PNASNetB"),
    ModelSpec("preact_resnet18", "preact_resnet", "PreActResNet18"),
    ModelSpec("preact_resnet34", "preact_resnet", "PreActResNet34"),
    ModelSpec("preact_resnet50", "preact_resnet", "PreActResNet50"),
    ModelSpec("preact_resnet101", "preact_resnet", "PreActResNet101"),
    ModelSpec("preact_resnet152", "preact_resnet", "PreActResNet152"),
    ModelSpec("regnetx_200mf", "regnet", "RegNetX_200MF"),
    ModelSpec("regnetx_400mf", "regnet", "RegNetX_400MF"),
    ModelSpec("regnety_400mf", "regnet", "RegNetY_400MF"),
    ModelSpec("resnet18", "resnet", "ResNet18"),
    ModelSpec("resnet34", "resnet", "ResNet34"),
    ModelSpec("resnet50", "resnet", "ResNet50"),
    ModelSpec("resnet101", "resnet", "ResNet101"),
    ModelSpec("resnet152", "resnet", "ResNet152"),
    ModelSpec("resnext29_2x64d", "resnext", "ResNeXt29_2x64d"),
    ModelSpec("resnext29_4x64d", "resnext", "ResNeXt29_4x64d"),
    ModelSpec("resnext29_8x64d", "resnext", "ResNeXt29_8x64d"),
    ModelSpec("resnext29_32x4d", "resnext", "ResNeXt29_32x4d"),
    ModelSpec("senet18", "senet", "SENet18"),
    ModelSpec("shufflenet_g2", "shufflenet", "ShuffleNetG2"),
    ModelSpec("shufflenet_g3", "shufflenet", "ShuffleNetG3"),
    ModelSpec("shufflenetv2_0_5", "shufflenetv2", "ShuffleNetV2", (0.5,)),
    ModelSpec("shufflenetv2_1_0", "shufflenetv2", "ShuffleNetV2", (1,)),
    ModelSpec("shufflenetv2_1_5", "shufflenetv2", "ShuffleNetV2", (1.5,)),
    ModelSpec("shufflenetv2_2_0", "shufflenetv2", "ShuffleNetV2", (2,)),
    ModelSpec("vgg11", "vgg", "VGG", ("VGG11",)),
    ModelSpec("vgg13", "vgg", "VGG", ("VGG13",)),
    ModelSpec("vgg16", "vgg", "VGG", ("VGG16",)),
    ModelSpec("vgg19", "vgg", "VGG", ("VGG19",)),
]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_import_path() -> None:
    """
    Make a standard src-layout package importable when this script is run
    directly from the repository root.

    Expected:
        repository_root/src/trustbench/__init__.py
    """
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = repo_root / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def build_model(spec: ModelSpec, package: str, device: torch.device) -> nn.Module:
    # Use an absolute import, e.g. trustbench.models.densenet.
    # Do not prefix the path with ".." or include "src" as a package.
    module_path = f"{package}.{spec.module}"
    try:
        module = importlib.import_module(module_path)
    except Exception as exc:
        raise ImportError(
            f"Could not import {module_path!r}. "
            f"Expected an importable package such as 'trustbench.models'. "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc

    try:
        constructor = getattr(module, spec.class_name)
    except AttributeError as exc:
        raise AttributeError(
            f"{module_path!r} does not define {spec.class_name!r}"
        ) from exc

    model = constructor(*spec.args)
    if not isinstance(model, nn.Module):
        raise TypeError(f"{spec.name} constructor did not return torch.nn.Module")
    return model.to(device)


def get_logits(output):
    # GoogLeNet and some implementations may return auxiliary structures.
    if torch.is_tensor(output):
        return output
    if hasattr(output, "logits") and torch.is_tensor(output.logits):
        return output.logits
    if isinstance(output, (tuple, list)):
        tensors = [x for x in output if torch.is_tensor(x)]
        if not tensors:
            raise TypeError("Model output tuple/list contains no tensors")
        return tensors[0]
    raise TypeError(f"Unsupported model output type: {type(output).__name__}")


def make_loaders(data_dir: Path, batch_size: int, workers: int, seed: int,
                 val_fraction: float, download: bool):
    # Standard CIFAR-10 normalization. Training augmentation only on train subset.
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # Separate dataset objects ensure train and validation use different transforms.
    train_aug = datasets.CIFAR10(str(data_dir), train=True, download=download, transform=train_tf)
    train_eval = datasets.CIFAR10(str(data_dir), train=True, download=download, transform=eval_tf)
    test_ds = datasets.CIFAR10(str(data_dir), train=False, download=download, transform=eval_tf)

    n_val = int(len(train_aug) * val_fraction)
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(train_aug), generator=generator).tolist()
    val_indices, train_indices = indices[:n_val], indices[n_val:]

    train_ds = Subset(train_aug, train_indices)
    val_ds = Subset(train_eval, val_indices)

    common = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": torch.cuda.is_available(),
    }
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=False, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = get_logits(model(x))
        loss_sum += criterion(logits, y).item() * y.size(0)
        correct += (logits.argmax(dim=1) == y).sum().item()
        count += y.size(0)
    return loss_sum / max(count, 1), correct / max(count, 1)


def train_one_epoch(model, loader, optimizer, scaler, device, amp: bool):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=(amp and device.type == "cuda")):
            logits = get_logits(model(x))
            loss = criterion(logits, y)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.detach().argmax(dim=1) == y).sum().item()
        count += y.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int,
                    best_val_acc: float, spec: ModelSpec, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "epoch": epoch,
        "model_name": spec.name,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_accuracy": best_val_acc,
        "model_args": list(spec.args),
        "training_args": vars(args),
    }, tmp)
    os.replace(tmp, path)


def append_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_model(spec, args, device, loaders):
    run_dir = Path(args.output_dir) / spec.name
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "history.csv"
    status_path = run_dir / "status.json"
    started = time.time()
    try:
        model = build_model(spec, args.models_package, device)
        # Fail early on shape/output problems before spending epochs.
        model.eval()
        with torch.no_grad():
            sample = torch.zeros(2, 3, 32, 32, device=device)
            sample_logits = get_logits(model(sample))
            if sample_logits.ndim != 2 or sample_logits.shape != (2, 10):
                raise RuntimeError(
                    f"Expected logits [2, 10], got {tuple(sample_logits.shape)}"
                )
            if not torch.isfinite(sample_logits).all():
                raise RuntimeError("Model produced non-finite logits on smoke test")

        train_loader, val_loader, test_loader = loaders
        optimizer = torch.optim.SGD(
            model.parameters(), lr=args.lr, momentum=0.9,
            weight_decay=args.weight_decay, nesterov=True
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
        scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))
        best_val_acc = -1.0
        best_path = run_dir / "best.pt"
        last_path = run_dir / "last.pt"

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(
                model, train_loader, optimizer, scaler, device, args.amp
            )
            val_loss, val_acc = evaluate(model, val_loader, device)
            scheduler.step()

            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
            append_csv(result_path, row)

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(best_path, model, optimizer, scheduler,
                                epoch, best_val_acc, spec, args)
            save_checkpoint(last_path, model, optimizer, scheduler,
                            epoch, best_val_acc, spec, args)

            print(
                f"[{spec.name}] epoch {epoch:03d}/{args.epochs} "
                f"train_acc={train_acc:.4f} val_acc={val_acc:.4f} "
                f"val_loss={val_loss:.4f}"
            )

        # Evaluate the selected best-validation checkpoint exactly once on test.
        ckpt = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        test_loss, test_acc = evaluate(model, test_loader, device)
        status = {
            "model": spec.name, "status": "completed",
            "best_validation_accuracy": best_val_acc,
            "test_loss": test_loss, "test_accuracy": test_acc,
            "best_checkpoint": str(best_path),
            "elapsed_seconds": round(time.time() - started, 2),
        }
        status_path.write_text(json.dumps(status, indent=2))
        print(f"[{spec.name}] TEST accuracy={test_acc:.4f}")
        return status

    except KeyboardInterrupt:
        status = {"model": spec.name, "status": "interrupted"}
        status_path.write_text(json.dumps(status, indent=2))
        raise
    except Exception as exc:  # noqa: BLE001
        status = {
            "model": spec.name, "status": "failed",
            "error": repr(exc), "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - started, 2),
        }
        status_path.write_text(json.dumps(status, indent=2))
        print(f"[{spec.name}] FAILED: {exc}")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return status
    finally:
        if "model" in locals():
            del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def parse_args():
    parser = argparse.ArgumentParser(description="Train all configured CIFAR-10 models")
    parser.add_argument("--models-package", default="trustbench.models",
                        help="Importable package containing architecture modules")
    parser.add_argument("--data-dir", default="./dataset" if Path("./dataset").is_dir() else "./data")
    parser.add_argument("--output-dir", default="./runs/top5_small_models")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", default=True)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--top-small", type=int, default=5,
                        help="Train only the top N smallest models by parameter count (default: 5)")
    parser.add_argument("--all", action="store_true", default=False,
                        help="Train all available models (overrides --top-small)")
    parser.add_argument("--except_models", nargs="*", default=None,
                        help="Do not train models whose names match any of these")
    parser.add_argument("--only", nargs="*", default=None,
                        help="Train only named models, e.g. --only lenet shufflenetv2_0_5")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list_models:
        for spec in MODEL_SPECS:
            print(f"{spec.name:24s} -> {args.models_package}.{spec.module}:{spec.class_name}{spec.args}")
        return
    if args.epochs < 1 or args.batch_size < 1:
        raise SystemExit("--epochs and --batch-size must be positive")
    if not 0.0 < args.val_fraction < 0.5:
        raise SystemExit("--val-fraction must be between 0 and 0.5")

    configure_import_path()

    selected = MODEL_SPECS
    if args.only:
        wanted = set(args.only)
        selected = [s for s in MODEL_SPECS if s.name in wanted]
        missing = wanted - {s.name for s in selected}
        if missing:
            raise SystemExit(f"Unknown model names: {', '.join(sorted(missing))}")
    elif not args.all and args.top_small:
        # Sort by parameter count and select the top N smallest models
        def count_params(spec: ModelSpec) -> int:
            try:
                m = build_model(spec, args.models_package, torch.device("cpu"))
                return sum(p.numel() for p in m.parameters())
            except Exception:  # noqa: BLE001
                return float("inf")

        sorted_specs = sorted(MODEL_SPECS, key=count_params)
        selected = sorted_specs[: args.top_small]

    if args.except_models:
        not_wanted = set(args.except_models)
        selected = [s for s in selected if s.name not in not_wanted]
        missing = not_wanted - {s.name for s in MODEL_SPECS}
        if missing:
            raise SystemExit(f"Unknown model names in except_models: {', '.join(sorted(missing))}")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Models selected ({len(selected)}): {[s.name for s in selected]}")
    print(f"Output directory: {Path(args.output_dir).resolve()}")

    loaders = make_loaders(
        Path(args.data_dir), args.batch_size, args.workers, args.seed,
        args.val_fraction, download=not args.no_download
    )

    summary_path = Path(args.output_dir) / "summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, spec in enumerate(selected, 1):
        print(f"\n===== [{index}/{len(selected)}] {spec.name} =====")
        result = run_model(spec, args, device, loaders)
        summaries.append(result)
        append_csv(summary_path, {
            "model": result.get("model", spec.name),
            "status": result.get("status"),
            "best_validation_accuracy": result.get("best_validation_accuracy"),
            "test_accuracy": result.get("test_accuracy"),
            "error": result.get("error", ""),
        })

    (Path(args.output_dir) / "summary.json").write_text(
        json.dumps(summaries, indent=2)
    )
    completed = sum(x.get("status") == "completed" for x in summaries)
    failed = sum(x.get("status") == "failed" for x in summaries)
    print(f"\nSweep finished: {completed} completed, {failed} failed, "
          f"{len(summaries) - completed - failed} interrupted.")


if __name__ == "__main__":
    main()
