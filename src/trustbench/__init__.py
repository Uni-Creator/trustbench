"""TrustBench: Evaluation framework for machine learning model reliability."""

__version__ = "0.3.0"

from typing import TYPE_CHECKING

from trustbench.benchmark import TrustBench
from trustbench.core.evaluator import evaluate
from trustbench.core.exceptions import (
    SecurityError,
    ShapeError,
    TrustBenchError,
    UnsupportedCapabilityError,
)
from trustbench.core.protocols import DatasetAdapter, ModelAdapter
from trustbench.core.results import EvaluationResult
from trustbench.datasets.memory import InMemoryDatasetAdapter
from trustbench.evaluation.distribution_shift import (
    ShiftType,
    compute_label_distribution_shift,
    compute_ood_detection_metrics,
    evaluate_distribution_shift,
)
from trustbench.evaluation.fairness import compute_fairness_metrics
from trustbench.evaluation.regression import RegressionResult, evaluate_regression
from trustbench.evaluation.retrieval import RetrievalResult, evaluate_retrieval
from trustbench.evaluation.segmentation import (
    SegmentationResult,
    evaluate_segmentation,
)
from trustbench.metrics.regression import compute_regression_metrics
from trustbench.metrics.retrieval import compute_retrieval_metrics
from trustbench.metrics.segmentation import compute_segmentation_metrics
from trustbench.registry import (
    GenericDatasetAdapter,
    GenericModelAdapter,
    discover_plugins,
    list_registered_corruptions,
    list_registered_metrics,
    load_plugin,
    register_corruption,
    register_dataset_adapter,
    register_metric,
    register_model_adapter,
    validate_dataset_adapter,
    validate_model_adapter,
)

if TYPE_CHECKING:
    from trustbench.diagnosis import (
        DiagnosisEngine,
        DiagnosisReport,
        DiagnosticContext,
        Issue,
        IssueCategory,
        IssueSeverity,
    )
    from trustbench.recommendations import (
        AutomationSupportLevel,
        Recommendation,
        RecommendationContext,
        RecommendationEngine,
        RecommendationPriority,
        RecommendationReport,
    )
    from trustbench.remediation import (
        AcceptanceCriteria,
        ComparisonOutcome,
        RemediationApprovalError,
        RemediationData,
        RemediationEngine,
        RemediationPreview,
        RemediationResult,
        RemediationStatus,
        VerificationReport,
        VerificationVerdict,
        compare_evaluation_results,
        run_before_after_comparison,
        verify_remediation,
    )

__all__ = [
    "AcceptanceCriteria",
    "AutomationSupportLevel",
    "ComparisonOutcome",
    "DatasetAdapter",
    "DiagnosisEngine",
    "DiagnosisReport",
    "DiagnosticContext",
    "EvaluationResult",
    "GenericDatasetAdapter",
    "GenericModelAdapter",
    "InMemoryDatasetAdapter",
    "Issue",
    "IssueCategory",
    "IssueSeverity",
    "JAXModelAdapter",
    "KerasModelAdapter",
    "ModelAdapter",
    "ONNXModelAdapter",
    "PyTorchModelAdapter",
    "Recommendation",
    "RecommendationContext",
    "RecommendationEngine",
    "RecommendationPriority",
    "RecommendationReport",
    "RegressionResult",
    "RemediationApprovalError",
    "RemediationData",
    "RemediationEngine",
    "RemediationPreview",
    "RemediationResult",
    "RemediationStatus",
    "RetrievalResult",
    "SecurityError",
    "SegmentationResult",
    "ShapeError",
    "ShiftType",
    "SklearnModelAdapter",
    "TrustBench",
    "TrustBenchError",
    "UnsupportedCapabilityError",
    "VerificationReport",
    "VerificationVerdict",
    "__version__",
    "compare_evaluation_results",
    "compute_fairness_metrics",
    "compute_label_distribution_shift",
    "compute_ood_detection_metrics",
    "compute_regression_metrics",
    "compute_retrieval_metrics",
    "compute_segmentation_metrics",
    "discover_plugins",
    "evaluate",
    "evaluate_distribution_shift",
    "evaluate_regression",
    "evaluate_retrieval",
    "evaluate_segmentation",
    "list_registered_corruptions",
    "list_registered_metrics",
    "load_plugin",
    "register_corruption",
    "register_dataset_adapter",
    "register_metric",
    "register_model_adapter",
    "run_before_after_comparison",
    "validate_dataset_adapter",
    "validate_model_adapter",
    "verify_remediation",
]


def __getattr__(name: str):
    if name in (
        "DiagnosisEngine",
        "DiagnosisReport",
        "DiagnosticContext",
        "Issue",
        "IssueCategory",
        "IssueSeverity",
    ):
        from trustbench import diagnosis

        return getattr(diagnosis, name)
    if name in (
        "AutomationSupportLevel",
        "Recommendation",
        "RecommendationContext",
        "RecommendationEngine",
        "RecommendationPriority",
        "RecommendationReport",
    ):
        from trustbench import recommendations

        return getattr(recommendations, name)
    if name in (
        "AcceptanceCriteria",
        "ComparisonOutcome",
        "RemediationApprovalError",
        "RemediationData",
        "RemediationEngine",
        "RemediationPreview",
        "RemediationResult",
        "RemediationStatus",
        "VerificationReport",
        "VerificationVerdict",
        "compare_evaluation_results",
        "run_before_after_comparison",
        "verify_remediation",
    ):
        from trustbench import remediation

        return getattr(remediation, name)
    if name == "ExperimentManager":
        from trustbench.experiments.manager import ExperimentManager

        return ExperimentManager
    if name in ("FilesystemExperimentStore", "SQLiteExperimentStore"):
        from trustbench import storage

        return getattr(storage, name)
    if name == "SklearnModelAdapter":
        from trustbench.models.sklearn import SklearnModelAdapter

        return SklearnModelAdapter
    if name == "PyTorchModelAdapter":
        from trustbench.models.pytorch import PyTorchModelAdapter

        return PyTorchModelAdapter
    if name == "ONNXModelAdapter":
        from trustbench.models.onnx import ONNXModelAdapter

        return ONNXModelAdapter
    if name == "KerasModelAdapter":
        from trustbench.models.keras import KerasModelAdapter

        return KerasModelAdapter
    if name == "JAXModelAdapter":
        from trustbench.models.jax import JAXModelAdapter

        return JAXModelAdapter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

