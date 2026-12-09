"""TrustBench — public high-level API."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from trustbench.core.evaluator import evaluate as _core_evaluate
from trustbench.core.protocols import DatasetAdapter, ModelAdapter
from trustbench.core.results import EvaluationResult

if TYPE_CHECKING:
    from trustbench.diagnosis.issue import DiagnosisReport, DiagnosticContext
    from trustbench.recommendations.recommendation import (
        Recommendation,
        RecommendationContext,
        RecommendationPriority,
        RecommendationReport,
    )
    from trustbench.remediation.remediation import (
        AcceptanceCriteria,
        RemediationData,
        RemediationPreview,
        RemediationResult,
        VerificationReport,
    )


def _wrap_model(model: Any, **kwargs: Any) -> ModelAdapter:
    """Coerce *model* to a :class:`ModelAdapter`."""
    # Already a ModelAdapter — use directly
    if isinstance(model, ModelAdapter):
        return model

    # torch.nn.Module — wrap in PyTorchModelAdapter (only when torch is installed)
    try:
        from torch import nn

        from trustbench.models.pytorch import PyTorchModelAdapter
    except ImportError:
        nn = None  # type: ignore[assignment]

    if nn is not None and isinstance(model, nn.Module):
        num_classes = kwargs.get("num_classes")
        if num_classes is None:
            raise ValueError(
                "Pass num_classes=<int> when providing a raw nn.Module to TrustBench."
            )
        device = kwargs.get("device")
        return PyTorchModelAdapter(model, num_classes=num_classes, device=device)

    # Scikit-learn estimator
    if hasattr(model, "predict") and hasattr(model, "fit"):
        from trustbench.models.sklearn import SklearnModelAdapter

        task = kwargs.get("task", "classification")
        num_classes = kwargs.get("num_classes")
        return SklearnModelAdapter(model, num_classes=num_classes, task=task)

    # ONNX InferenceSession
    if hasattr(model, "run") and hasattr(model, "get_inputs"):
        from trustbench.models.onnx import ONNXModelAdapter

        num_classes = kwargs.get("num_classes", 2)
        task = kwargs.get("task", "classification")
        return ONNXModelAdapter(model, num_classes=num_classes, task=task)

    raise TypeError(
        f"model must be a ModelAdapter, nn.Module, scikit-learn estimator, or ONNX session, got {type(model).__name__}."
    )


def _wrap_dataset(dataset: Any) -> DatasetAdapter:
    """Coerce *dataset* to a :class:`DatasetAdapter`."""
    if isinstance(dataset, DatasetAdapter):
        return dataset

    try:
        from torch.utils.data import DataLoader, Dataset

        from trustbench.datasets.torch_dataset import TorchDatasetAdapter
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to auto-wrap a Dataset/DataLoader. "
            "Install it with: pip install torch"
        ) from exc

    if isinstance(dataset, DataLoader):
        # Extract the underlying Dataset from the DataLoader
        dataset = dataset.dataset  # type: ignore[assignment]

    if isinstance(dataset, Dataset):
        return TorchDatasetAdapter(dataset)

    raise TypeError(
        f"dataset must be a DatasetAdapter, torch Dataset, or DataLoader, "
        f"got {type(dataset).__name__}."
    )


class TrustBench:
    """High-level evaluation interface.

    Example::

        import torch.nn as nn
        from trustbench import TrustBench

        model = nn.Linear(4, 3)
        # dataset is any torch.utils.data.Dataset or DatasetAdapter
        tb = TrustBench(model, dataset, num_classes=3)
        result = tb.evaluate()

    Args:
        model: A :class:`~trustbench.core.protocols.ModelAdapter`, ``nn.Module``
               (requires *num_classes* kwarg), DataLoader, or Dataset.
        dataset: A :class:`~trustbench.core.protocols.DatasetAdapter`,
                 ``torch.utils.data.Dataset``, or ``torch.utils.data.DataLoader``.
        metrics: Metric group names to compute.  Defaults to
                 ``("classification", "calibration", "uncertainty")``.
        batch_size: Inference batch size.
        class_names: Optional list of human-readable class labels.
        seed: Global random seed.
        output_dir: If provided, artifacts are saved here after :meth:`evaluate`.
        num_classes: Required when *model* is a raw ``nn.Module``.
        device: Device string passed to :class:`PyTorchModelAdapter`.
    """

    def __init__(
        self,
        model: Any,
        dataset: Any,
        *,
        metrics: list[str] | tuple[str, ...] | None = None,
        batch_size: int = 100,
        class_names: list[str] | tuple[str, ...] | None = None,
        seed: int | None = None,
        output_dir: str | Path | None = None,
        # forwarded to _wrap_model when model is nn.Module
        num_classes: int | None = None,
        device: str | None = None,
    ) -> None:
        self._model_adapter: ModelAdapter = _wrap_model(
            model, num_classes=num_classes, device=device
        )
        self._dataset_adapter: DatasetAdapter = _wrap_dataset(dataset)
        self._metrics = metrics
        self._batch_size = batch_size
        self._class_names = class_names
        self._seed = seed
        self._output_dir = Path(output_dir) if output_dir is not None else None

    
    # Class-method constructor from config
    

    @classmethod
    def from_config(cls, config_path: str | Path) -> TrustBench:
        """Construct a :class:`TrustBench` instance from a YAML config file.

        The *model* and *dataset* must be resolvable from the config (i.e. a
        checkpoint path and architecture name must be provided).

        Args:
            config_path: Path to a ``trustbench.yaml`` config file.

        Returns:
            Configured :class:`TrustBench` instance ready to call :meth:`evaluate`.
        """
        from trustbench.config.loader import load_config
        from trustbench.models.checkpoint import load_model_from_checkpoint
        from trustbench.models.pytorch import PyTorchModelAdapter

        cfg = load_config(config_path)
        mcfg = cfg.model
        dcfg = cfg.dataset
        rcfg = cfg.reporting

        #  Model 
        if mcfg.checkpoint_path is None:
            raise ValueError(
                "config.model.checkpoint_path is required for TrustBench.from_config()."
            )
        if mcfg.arch_name is None:
            raise ValueError(
                "config.model.arch_name is required for TrustBench.from_config()."
            )

        ckpt_path = cfg.resolve_path(mcfg.checkpoint_path)
        nn_module, _ = load_model_from_checkpoint(
            ckpt_path, model_name=mcfg.arch_name, device=mcfg.device
        )
        model_adapter = PyTorchModelAdapter(
            nn_module, num_classes=mcfg.num_classes, device=mcfg.device
        )

        #  Dataset 
        dataset_adapter = cls._build_dataset_from_config(cfg)

        output_dir: Path | None = Path(
            cfg.resolve_path(rcfg.output_dir)
        )

        class_names = None
        if dcfg.dataset_type.lower() == "cifar10":
            from trustbench.datasets.cifar10 import CIFAR10_CLASSES

            class_names = list(CIFAR10_CLASSES)

        return cls(
            model_adapter,
            dataset_adapter,
            metrics=cfg.metrics.groups,
            batch_size=dcfg.batch_size,
            seed=cfg.seed,
            output_dir=output_dir,
            class_names=class_names,
        )

    @staticmethod
    def _build_dataset_from_config(cfg: Any) -> DatasetAdapter:
        """Instantiate the correct DatasetAdapter from config."""
        dcfg = cfg.dataset
        dtype = dcfg.dataset_type.lower()

        if dtype == "cifar10":
            from trustbench.datasets.cifar10 import (
                CIFAR10DatasetAdapter,
                get_cifar10_datasets,
            )

            data_dir = (
                str(cfg.resolve_path(dcfg.data_dir))
                if dcfg.data_dir
                else "./data"
            )
            trainset, testset = get_cifar10_datasets(data_dir=data_dir, download=True)
            split_dataset = trainset if dcfg.split == "train" else testset
            return CIFAR10DatasetAdapter(split_dataset)

        raise ValueError(
            f"Unknown dataset_type {dcfg.dataset_type!r}. "
            "Supported types: 'cifar10'."
        )

    
    # Evaluation
    

    def evaluate(self) -> EvaluationResult:
        """Run the full evaluation pipeline and return an :class:`EvaluationResult`.

        If *output_dir* was provided at construction, artifacts are automatically
        saved via :func:`~trustbench.reporting.save_result`.

        Returns:
            :class:`EvaluationResult` containing metrics, predictions, and metadata.
        """
        result = _core_evaluate(
            self._model_adapter,
            self._dataset_adapter,
            metrics=self._metrics,
            batch_size=self._batch_size,
            class_names=self._class_names,
            seed=self._seed,
        )

        if self._output_dir is not None:
            from trustbench.reporting.result_io import save_result

            save_result(result, self._output_dir)

        return result

    def run(self) -> EvaluationResult:
        """Alias for :meth:`evaluate`."""
        return self.evaluate()

    # Diagnosis, Recommendation, Remediation & Before/After Comparison

    def diagnose(
        self,
        result: EvaluationResult | None = None,
        *,
        context: DiagnosticContext | None = None,
        enabled_rules: Sequence[str] | None = None,
        disabled_rules: Sequence[str] | None = None,
        rule_configs: dict[str, dict[str, Any]] | None = None,
    ) -> DiagnosisReport:
        """Diagnose reliability issues from an :class:`EvaluationResult`.

        If *result* is omitted, :meth:`evaluate` is executed first.
        """
        from trustbench.diagnosis.engine import DiagnosisEngine

        eval_result = result if result is not None else self.evaluate()
        engine = DiagnosisEngine(
            enabled_rules=enabled_rules,
            disabled_rules=disabled_rules,
            rule_configs=rule_configs,
        )
        return engine.diagnose(eval_result, context=context)

    def recommend(
        self,
        diagnosis: DiagnosisReport | None = None,
        *,
        context: RecommendationContext | None = None,
        enabled_strategies: Sequence[str] | None = None,
        disabled_strategies: Sequence[str] | None = None,
        strategy_configs: dict[str, dict[str, Any]] | None = None,
        priority_overrides: dict[str, RecommendationPriority | str] | None = None,
    ) -> RecommendationReport:
        """Generate evidence-linked recommendations from a :class:`DiagnosisReport`.

        If *diagnosis* is omitted, :meth:`diagnose` is executed first.
        """
        from trustbench.recommendations.engine import RecommendationEngine
        from trustbench.recommendations.recommendation import RecommendationContext

        diag_report = diagnosis if diagnosis is not None else self.diagnose()
        effective_ctx = context
        if effective_ctx is None:
            effective_ctx = RecommendationContext(
                has_logits=bool(getattr(self._model_adapter, "supports_predict_logits", False)),
                has_probabilities=bool(
                    getattr(self._model_adapter, "supports_predict_proba", False)
                    or getattr(self._model_adapter, "supports_predict_logits", False)
                ),
            )

        engine = RecommendationEngine(
            enabled_strategies=enabled_strategies,
            disabled_strategies=disabled_strategies,
            strategy_configs=strategy_configs,
            priority_overrides=priority_overrides,
        )
        return engine.recommend(diag_report, context=effective_ctx)

    def _coerce_fitting_data(
        self,
        fitting_data: RemediationData | Any | None,
        split_name: str | None,
    ) -> RemediationData | None:
        from trustbench.remediation.remediation import RemediationData

        if fitting_data is None:
            return None
        if isinstance(fitting_data, RemediationData):
            return fitting_data
        if split_name is None:
            raise ValueError(
                "split_name (e.g. 'calibration' or 'validation') is required when passing a raw Dataset."
            )
        return RemediationData(split_name=split_name, dataset=_wrap_dataset(fitting_data))

    def _resolve_remediation_id(
        self,
        remediation_id: str | None,
        recommendation: Recommendation | None,
        recommendation_id: str | None,
    ) -> str:
        if remediation_id:
            return remediation_id
        if recommendation is not None and recommendation.remediation_id:
            return recommendation.remediation_id
        if recommendation_id:
            # Map common recommendation IDs to their registered remediation IDs
            alias_map = {
                "threshold_tuning": "threshold_optimization",
            }
            return alias_map.get(recommendation_id, recommendation_id)
        raise ValueError(
            "Provide either 'remediation_id', 'recommendation', or 'recommendation_id'."
        )

    def preview_remediation(
        self,
        remediation_id: str | None = None,
        *,
        fitting_data: RemediationData | Any | None = None,
        split_name: str | None = None,
        recommendation: Recommendation | None = None,
        recommendation_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> RemediationPreview:
        """Preview proposed remediation changes without mutating the model or fitting parameters."""
        from trustbench.remediation.engine import RemediationEngine

        resolved_id = self._resolve_remediation_id(
            remediation_id, recommendation, recommendation_id
        )
        coerced_data = self._coerce_fitting_data(fitting_data, split_name)
        return RemediationEngine().preview(
            resolved_id,
            self._model_adapter,
            coerced_data,
            recommendation=recommendation,
            config=config,
        )

    def remediate(
        self,
        remediation_id: str | None = None,
        *,
        fitting_data: RemediationData | Any | None = None,
        split_name: str | None = None,
        approve: bool = False,
        recommendation: Recommendation | None = None,
        recommendation_id: str | None = None,
        config: dict[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> RemediationResult:
        """Apply an approved remediation without mutating the original model.

        Requires explicit ``approve=True`` and non-test ``fitting_data``.
        """
        from trustbench.remediation.engine import RemediationEngine

        resolved_id = self._resolve_remediation_id(
            remediation_id, recommendation, recommendation_id
        )
        coerced_data = self._coerce_fitting_data(fitting_data, split_name)
        return RemediationEngine().apply(
            resolved_id,
            self._model_adapter,
            coerced_data,
            approve=approve,
            recommendation=recommendation,
            config=config,
            raise_on_error=raise_on_error,
        )

    def compare(
        self,
        modified: ModelAdapter | RemediationResult | Any,
        *,
        original: ModelAdapter | Any | None = None,
        dataset: DatasetAdapter | Any | None = None,
        fitting_data: RemediationData | Any | None = None,
        fitting_split_name: str | None = None,
        evaluation_split_name: str = "test",
        metrics: list[str] | tuple[str, ...] | None = None,
        batch_size: int | None = None,
        class_names: list[str] | tuple[str, ...] | None = None,
        seed: int | None = None,
        min_delta: float = 1e-4,
        acceptance_criteria: AcceptanceCriteria | Mapping[str, Any] | None = None,
    ) -> VerificationReport:
        """Evaluate and compare *original* vs *modified* model (or :class:`RemediationResult`)."""
        from trustbench.remediation.remediation import RemediationResult
        from trustbench.remediation.verification import verify_remediation

        orig_adapter = (
            self._model_adapter
            if original is None
            else _wrap_model(original, num_classes=self._model_adapter.num_classes)
        )
        mod_target: ModelAdapter | RemediationResult = (
            modified
            if isinstance(modified, RemediationResult)
            else _wrap_model(modified, num_classes=orig_adapter.num_classes)
        )
        eval_dataset = (
            self._dataset_adapter if dataset is None else _wrap_dataset(dataset)
        )
        coerced_fit = self._coerce_fitting_data(fitting_data, fitting_split_name)

        return verify_remediation(
            orig_adapter,
            mod_target,
            eval_dataset,
            fitting_data=coerced_fit,
            fitting_split_name=fitting_split_name,
            evaluation_split_name=evaluation_split_name,
            metrics=self._metrics if metrics is None else metrics,
            batch_size=self._batch_size if batch_size is None else batch_size,
            class_names=self._class_names if class_names is None else class_names,
            seed=self._seed if seed is None else seed,
            min_delta=min_delta,
            acceptance_criteria=acceptance_criteria,
        )
