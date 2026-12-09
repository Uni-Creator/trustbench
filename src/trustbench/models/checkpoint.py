"""Checkpoint loading for PyTorch CIFAR architectures."""

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any

import torch
from torch import nn

from trustbench import models

logger = logging.getLogger(__name__)

# Canonical mappings for common lowercase/spec identifiers to (class_name, default_args)
_SPEC_NAME_MAP: dict[str, tuple[str, tuple[Any, ...]]] = {
    "lenet": ("LeNet", ()),
    "pnasnet_a": ("PNASNetA", ()),
    "pnasnet_b": ("PNASNetB", ()),
    "shufflenet_g2": ("ShuffleNetG2", ()),
    "shufflenet_g3": ("ShuffleNetG3", ()),
    "shufflenetv2_0_5": ("ShuffleNetV2", (0.5,)),
    "shufflenetv2_1_0": ("ShuffleNetV2", (1.0,)),
    "shufflenetv2_1_5": ("ShuffleNetV2", (1.5,)),
    "shufflenetv2_2_0": ("ShuffleNetV2", (2.0,)),
    "mobilenetv2": ("MobileNetV2", ()),
    "mobilenet": ("MobileNet", ()),
    "googlenet": ("GoogLeNet", ()),
    "dla": ("DLA", ()),
    "simple_dla": ("SimpleDLA", ()),
    "densenet121": ("DenseNet121", ()),
    "densenet161": ("DenseNet161", ()),
    "densenet169": ("DenseNet169", ()),
    "densenet201": ("DenseNet201", ()),
    "densenet_cifar": ("densenet_cifar", ()),
    "resnet18": ("ResNet18", ()),
    "resnet34": ("ResNet34", ()),
    "resnet50": ("ResNet50", ()),
    "resnet101": ("ResNet101", ()),
    "resnet152": ("ResNet152", ()),
}


def resolve_model_architecture(model_name: str, *args: Any, **kwargs: Any) -> nn.Module:
    """Instantiate a model architecture by name.

    Args:
        model_name: Name of model (e.g. 'ResNet18', 'VGG19', 'shufflenetv2_0_5').
        *args: Positional arguments for constructor.
        **kwargs: Keyword arguments for constructor.

    Returns:
        Instantiated nn.Module.
    """
    if model_name in _SPEC_NAME_MAP:
        cls_name, spec_args = _SPEC_NAME_MAP[model_name]
        call_args = args if args else spec_args
        if hasattr(models, cls_name):
            model_cls = getattr(models, cls_name)
            return model_cls(*call_args, **kwargs)

    if model_name.startswith("VGG") and hasattr(models, "VGG"):
        return models.VGG(model_name)

    if hasattr(models, model_name):
        model_cls = getattr(models, model_name)
        return model_cls(*args, **kwargs)

    # Check case-insensitive match against models attributes
    for attr in dir(models):
        if attr.lower() == model_name.lower():
            model_cls = getattr(models, attr)
            return model_cls(*args, **kwargs)

    raise ValueError(f"Unknown or unsupported model architecture: {model_name}")


def clean_state_dict(state_dict: dict[str, Any]) -> OrderedDict:
    """Strip 'module.' prefix from DataParallel checkpoints if present."""
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k.removeprefix("module.")
        new_state_dict[name] = v
    return new_state_dict


def load_model_from_checkpoint(
    checkpoint_path: str | Path,
    model_name: str = "ResNet18",
    device: str | torch.device | None = None,
    weights_only: bool = True,
    model_args: tuple[Any, ...] | None = None,
) -> tuple[nn.Module, dict[str, Any]]:
    """Load model architecture and weights from checkpoint file independently of training script.

    Args:
        checkpoint_path: Path to .pth / .pt checkpoint.
        model_name: Model architecture name (default: ResNet18).
        device: Target device (cpu, cuda). Defaults to cuda if available.
        weights_only: Whether to restrict unpickling to tensors and primitive types (safer).
        model_args: Optional constructor arguments.

    Returns:
        Tuple of (loaded nn.Module in eval mode, raw checkpoint dict).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=weights_only)
    except Exception as exc:
        if weights_only:
            logger.warning(
                "Loading checkpoint %s with weights_only=True failed (%s). "
                "Retrying with weights_only=False. Ensure checkpoint is trusted.",
                checkpoint_path,
                exc,
            )
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        else:
            raise

    # Detect state dict format and metadata
    args_to_use = list(model_args) if model_args is not None else []
    resolved_model_name = model_name

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        if "model_name" in checkpoint and (model_name == "ResNet18" or not model_name):
            resolved_model_name = checkpoint["model_name"]
        if "model_args" in checkpoint and not args_to_use:
            args_to_use = list(checkpoint["model_args"])
    elif isinstance(checkpoint, dict) and "net" in checkpoint:
        state_dict = checkpoint["net"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict):
        state_dict = checkpoint
    else:
        raise ValueError(f"Unrecognized checkpoint format in {checkpoint_path}")

    cleaned_dict = clean_state_dict(state_dict)

    model = resolve_model_architecture(resolved_model_name, *args_to_use)
    model.load_state_dict(cleaned_dict)
    model.to(device)
    model.eval()

    return model, checkpoint if isinstance(checkpoint, dict) else {}
