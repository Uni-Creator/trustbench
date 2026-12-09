# TrustBench Architecture Audit (Phase 0)

**Scope**: Baseline audit of `Uni-Creator/trustbench` (v0.2.3) prior to evolving the framework into an ML Model Reliability, Diagnosis, and Remediation Framework.  
**Audit Method**: Direct inspection of `src/trustbench/`, `pyproject.toml`, `tests/`, `docs/`, and `examples/`.

---

## 1. Current Architecture Overview

TrustBench v0.2.3 is structured as a layered, framework-agnostic ML evaluation library built around a protocol-driven core (`ModelAdapter` and `DatasetAdapter`), deterministic NumPy/SciPy/scikit-learn metric modules, an extensibility registry, experiment storage backends, and a reporting/CLI layer.

```
┌─────────────────────────────────────────────────────────────────────────┐
│ Interfaces: TrustBench (benchmark.py) │ Click CLI (cli/main.py) │ API   │
├─────────────────────────────────────────────────────────────────────────┤
│ Core Engine: evaluate() (core/evaluator.py), run_adapter_inference()    │
│              Protocols: ModelAdapter, DatasetAdapter (core/protocols.py)│
│              Results: EvaluationResult (core/results.py)                │
├─────────────────────────────────────────────────────────────────────────┤
│ Task & Metric Evaluators:                                               │
│   evaluation/{classification,calibration,uncertainty,error_detection,   │
│               selective,distribution_shift,fairness,regression,         │
│               segmentation,retrieval,streaming}.py                      │
│   robustness/{evaluator,corruptions,severity,aggregation}.py            │
├─────────────────────────────────────────────────────────────────────────┤
│ Adapters & Loaders:                                                     │
│   models/{pytorch,sklearn,onnx,keras,jax,checkpoint}.py                 │
│   datasets/{memory,torch_dataset,cifar10}.py                            │
├─────────────────────────────────────────────────────────────────────────┤
│ Cross-Cutting: registry/ │ experiments/ │ storage/ │ reporting/ │ config/│
└─────────────────────────────────────────────────────────────────────────┘
```

### Core Dependencies (`pyproject.toml`)
- **Python**: `>=3.11`
- **Core runtime dependencies**: `numpy>=1.24.0`, `scipy>=1.10.0`, `scikit-learn>=1.3.0`, `pydantic>=2.0.0`, `pyyaml>=6.0`, `click>=8.1.0`, `jinja2>=3.1.6`, `pillow>=10.0.0`.
- **Optional extras**: `torch` / `pytorch`, `storage` (`sqlalchemy`), `api` (`fastapi`, `uvicorn`), `reporting` (`plotly`), `onnx` (`onnxruntime`), `tensorflow`, `jax`, `all`.
- Note: Core diagnosis, recommendation, and remediation must rely strictly on the existing core runtime dependencies (plus optional adapter capabilities when wrapping framework models) with **zero LLM or heavy external dependencies**.

---

## 2. Existing Public APIs & Evaluation Workflow

### How a User Currently Evaluates a Model

1. **High-Level Object API (`TrustBench` in `src/trustbench/benchmark.py`)**:
   - `tb = TrustBench(model, dataset, *, metrics=None, batch_size=100, class_names=None, seed=None, output_dir=None, num_classes=None, device=None)`
   - `TrustBench.from_config(config_path)` constructs an instance from `trustbench.yaml`.
   - `result = tb.evaluate()` (or `tb.run()`) executes inference and metric computation, optionally saving artifacts if `output_dir` is set.
2. **Functional Core API (`evaluate` in `src/trustbench/core/evaluator.py`)**:
   - `result = evaluate(model_adapter, dataset_adapter, *, metrics=None, batch_size=100, class_names=None, seed=None, temperature=None)`
   - Persistence-free; accepts `ModelAdapter` and `DatasetAdapter`.
3. **Specialized Task Evaluators**:
   - `evaluate_regression(model, dataset, ...)` → `RegressionResult`
   - `evaluate_segmentation(model, dataset, ...)` → `SegmentationResult`
   - `evaluate_retrieval(ground_truth, ranked_predictions, ...)` → `RetrievalResult`
   - `evaluate_distribution_shift(...)` → `dict[str, Any]`
   - `compute_fairness_metrics(...)` → `dict[str, Any]`
   - `RobustnessEvaluator` (`src/trustbench/robustness/evaluator.py`) → sweeps corruptions (`CorruptedDataset`) and aggregates via `compute_robustness_aggregation`.
4. **Experiment Lifecycle API (`ExperimentManager` in `src/trustbench/experiments/manager.py`)**:
   - Coordinates `PENDING -> RUNNING -> COMPLETED/FAILED` runs backed by `FilesystemExperimentStore` or `SQLiteExperimentStore`, plus `ExperimentComparator` for multi-run comparisons.
5. **CLI (`src/trustbench/cli/main.py`)**:
   - `trustbench version`, `init`, `validate`, `evaluate`, `inspect <run_dir>`, `compare <run_a> <run_b>`.

### What the Evaluation API Returns

`evaluate()` and `TrustBench.evaluate()` return an `EvaluationResult` dataclass (`src/trustbench/core/results.py`):
- `metrics: dict[str, Any]` — keyed by metric group (`"classification"`, `"calibration"`, `"uncertainty"`, `"error_detection"`, `"selective_prediction"`, plus any custom metric names) and `"summary"`.
- `predictions: np.ndarray` — predicted class indices `(N,)`.
- `labels: np.ndarray` — ground truth labels `(N,)`.
- `sample_ids: np.ndarray` — sample identifiers `(N,)`.
- `logits: np.ndarray | None` — raw logits `(N, C)` if supported.
- `probabilities: np.ndarray | None` — class probabilities `(N, C)` if supported.
- `capabilities: dict[str, bool]` — `{"predict": bool, "predict_proba": bool, "predict_logits": bool}`.
- `metadata: dict[str, Any]` — `batch_size`, `metrics`, `class_names`, `seed`.
- Properties/methods: `.summary`, `.to_predictions_dict()`, `.save(output_dir, ...)`.

### How Metrics Are Registered and Executed

- **Built-in metric groups** in `core/evaluator.py`:
  - Default: `("classification", "calibration", "uncertainty")`.
  - Optional built-ins: `"error_detection"`, `"selective_prediction"`.
  - Groups requiring probabilities return `{"skipped": True, "reason": ...}` when `probabilities is None` instead of crashing.
- **Custom metric registry** (`src/trustbench/registry/metrics.py`):
  - `METRIC_REGISTRY` (`MetricRegistry`), `@register_metric(...)` decorator/function, `MetricMetadata` (`name`, `description`, `requires_probabilities`, `requires_logits`, `output_type`, `tags`), and `RegisteredMetric`, which uses `inspect.signature` to inject `predictions`, `labels`, `probabilities`, `logits`, `sample_ids`, and `class_names`.
  - Errors during custom metric execution are captured as `{"error": str(exc), "status": "failed"}`.

### How Models and Datasets Are Represented

- **Models (`src/trustbench/core/protocols.py` & `src/trustbench/models/base.py`)**:
  - Runtime-checkable `ModelAdapter` protocol and `ModelAdapter` ABC with:
    - `num_classes -> int`
    - `supports_predict_proba -> bool`
    - `supports_predict_logits -> bool`
    - `predict(inputs) -> np.ndarray`
    - `predict_proba(inputs) -> np.ndarray`
    - `predict_logits(inputs) -> np.ndarray`
  - Implementations: `PyTorchModelAdapter`, `SklearnModelAdapter`, `ONNXModelAdapter`, `KerasModelAdapter`, `JAXModelAdapter`, and `GenericModelAdapter`.
  - `TrustBench._wrap_model` auto-wraps `ModelAdapter`, `torch.nn.Module` (with `num_classes`), scikit-learn estimators (`predict` + `fit`), and ONNX `InferenceSession` (`run` + `get_inputs`).
- **Datasets (`src/trustbench/core/protocols.py` & `src/trustbench/datasets/base.py`)**:
  - `DatasetAdapter` protocol/ABC with `__len__()`, `get_batch(indices)`, `get_labels()`, `get_sample_ids()`.
  - Implementations: `InMemoryDatasetAdapter`, `TorchDatasetAdapter`, `CIFAR10DatasetAdapter`, `GenericDatasetAdapter`.
  - `TrustBench._wrap_dataset` auto-wraps `DatasetAdapter`, `torch.utils.data.DataLoader`, and `torch.utils.data.Dataset`.

---

## 3. Important Classes & Modules

| Module | Key Symbols | Role |
|---|---|---|
| `trustbench.benchmark` | `TrustBench`, `_wrap_model`, `_wrap_dataset` | High-level entry point |
| `trustbench.core.evaluator` | `evaluate`, `DEFAULT_METRICS` | Persistence-free evaluation orchestrator |
| `trustbench.core.inference` | `run_adapter_inference`, `InferenceOutput` | Batched adapter inference & validation |
| `trustbench.core.results` | `EvaluationResult` | Primary evaluation output container |
| `trustbench.core.protocols` | `ModelAdapter`, `DatasetAdapter` | Structural contracts |
| `trustbench.core.exceptions` | `TrustBenchError`, `UnsupportedCapabilityError`, `ShapeError`, `SecurityError` | Domain exception hierarchy |
| `trustbench.evaluation.calibration` | `compute_calibration_metrics`, `compute_adaptive_ece`, `compute_nll`, `compute_reliability_diagram_data` | ECE, AdaECE, MCE, Brier, NLL |
| `trustbench.evaluation.classification` | `compute_classification_metrics`, `compute_balanced_accuracy` | Accuracy, F1, precision/recall, per-class & confusion matrix |
| `trustbench.evaluation.uncertainty` | `fit_temperature`, `apply_temperature_scaling`, `compute_predictive_entropy`, `compute_energy_scores`, `compute_uncertainty_metrics` | Uncertainty scores & L-BFGS-B temperature scaling |
| `trustbench.evaluation.error_detection` | `compute_error_detection_metrics`, `compute_binary_detection_curve`, `compute_fpr_at_tpr` | AUROC, AUPRC, FPR@95%TPR, slice error rates |
| `trustbench.evaluation.selective` | `compute_selective_prediction_metrics`, `compute_risk_coverage`, `compute_optimal_aurc` | Risk-coverage curve, AURC, Excess AURC |
| `trustbench.evaluation.distribution_shift` | `evaluate_distribution_shift`, `compute_label_distribution_shift`, `compute_ood_detection_metrics`, `ShiftType` | Shift & drift metrics |
| `trustbench.robustness.aggregation` | `compute_robustness_aggregation` | Corruption-wise, severity-wise, worst-case summaries |
| `trustbench.robustness.evaluator` | `RobustnessEvaluator` | Corruption sweep evaluator |
| `trustbench.experiments.comparison` | `ExperimentComparator`, `validate_compatibility`, `METRIC_DIRECTIONS` | Cross-experiment metric comparison & delta directionality |
| `trustbench.reporting.result_io` | `save_result` | Artifact + JSON + HTML persistence |
| `trustbench.reporting.schema` | `build_report_dict`, `generate_json_report` | Versioned (`1.0`) JSON report schema |
| `trustbench.reporting.html_report` | `generate_html_report` | Standalone Jinja2 + optional Plotly HTML report |
| `trustbench.cli.main` | `app`, `evaluate_cmd`, `inspect`, `compare` | Click CLI |

---

## 4. Reusable Components for Diagnosis & Remediation

The following existing components can be directly reused without duplication:

1. **Calibration & Probability Evidence**:
   - `compute_calibration_metrics` already produces `ece`, `adaptive_ece`, `mce`, `brier_score`, `nll`, and `reliability_diagram` (containing bin-level confidences, accuracies, counts, and calibration gaps).
2. **Classification & Per-Class Breakdown**:
   - `compute_classification_metrics` already computes `accuracy`, `balanced_accuracy`, `macro_f1`, `macro_precision`, `macro_recall`, `per_class` (each class's `precision`, `recall`, `f1`, `support`), and `confusion_matrix`. This gives direct evidence for **class imbalance** and **decision threshold** diagnostics.
3. **Temperature Scaling Primitives**:
   - `trustbench.evaluation.uncertainty.fit_temperature(val_logits, val_labels)` and `apply_temperature_scaling(logits, temperature)` already exist and can power Phase 4 Temperature Scaling remediation after adding input/edge-case validation.
4. **Error Detection & Risk-Coverage Metrics**:
   - `compute_error_detection_metrics` and `compute_selective_prediction_metrics` provide AUROC, AUPRC, FPR@95%TPR, and AURC/Excess AURC.
5. **Robustness & Shift Outputs**:
   - `compute_robustness_aggregation` and `evaluate_distribution_shift` already compute `mean_accuracy_drop`, `relative_accuracy_drop`, `mean_calibration_degradation`, `corruption_wise`, `severity_wise`, and `worst_case_condition`.
6. **Comparison Directionality & Reporting**:
   - `METRIC_DIRECTIONS` (`src/trustbench/experiments/comparison.py`) already encodes higher-is-better vs. lower-is-better semantics for 22 standard metrics.
   - `NpEncoder`, `save_experiment_artifacts`, `load_experiment_artifacts`, `build_report_dict`, and `generate_html_report` provide serialization and presentation infrastructure.
   - `Registry` pattern (`MetricRegistry`) provides a clean template for `DiagnosisRuleRegistry`, `RecommendationRegistry`, and `RemediationRegistry`.

---

## 5. Missing Capabilities & Existing Placeholder State

### Missing Capabilities
1. **No Existing Diagnosis, Recommendation, or Remediation Logic**:
   - A search across `src/` and `docs/` confirms there are **no** executable diagnosis, recommendation, or remediation modules. (`docs/metrics.md` only contains a static human-readable interpretation table.)
   - Note: `src/trustbench/diagnosis/` currently contains empty (0-byte) placeholder files (`__init__.py`, `issue.py`, `engine.py`, `registry.py`, and an empty `rules/` directory) with no code.
2. **No Training/Validation Split Comparison Representation**:
   - `EvaluationResult` holds a single split's evaluation. Overfitting diagnosis needs an optional structured context/input (e.g., training metrics vs. validation metrics, or a second `EvaluationResult` / history dict) so overfitting rules have explicit evidence rather than guessing.
3. **No Non-Mutating Model/Adapter Wrapper Pattern for Remediation**:
   - Currently no `ModelAdapter` wrappers exist to post-process logits (temperature scaling) or binary decision thresholds without mutating the underlying model.
4. **No Before/After Remediation Comparison Verdict**:
   - `ExperimentComparator` computes raw metric deltas (`absolute_difference`, `relative_percent_change`, `preferred` per metric), but has no holistic remediation verification verdict (e.g., *Improvement verified*, *Partial improvement*, *No meaningful improvement*, *Regression detected*, *Inconclusive*), acceptance criteria checking, calibration-only vs. overall distinction, or leakage-prevention split metadata.
5. **Extensions Needed on Existing Components**:
   - `TrustBench` (`benchmark.py`): Add `.diagnose()`, `.recommend()`, `.remediate()`, `.compare()` (or integrated helpers) while keeping `.evaluate()` and `.run()` unchanged.
   - `cli/main.py`: Add `diagnose`, `recommend`, `remediate`, and extend or preserve `compare`.
   - `reporting/schema.py` & `html_report.py`: Optional additive sections for `diagnosis`, `recommendations`, `remediation`, and `comparison`.

---

## 6. Architectural Limitations & Compatibility Issues to Address

Inspecting the codebase revealed several concrete architectural details that would cause bugs if not accounted for:

1. **CRITICAL — `run_adapter_inference` Probability/Logits Precedence (`src/trustbench/core/inference.py:89-117`)**:
   - When `model.supports_predict_logits` is `True`, `run_adapter_inference` calls `model.predict_logits(batch)`, computes `softmax(logits)` and `argmax(logits)` internally, and **`continue`s without calling `model.predict_proba()` or `model.predict()`**.
   - *Impact on Phase 4 Remediation*:
     - A **Temperature Scaling wrapper** must override `predict_logits` (returning `logits / temperature`) AND `predict_proba` (returning calibrated softmax probabilities), rather than only overriding `predict_proba`.
     - A **Decision Threshold wrapper** adjusts predicted class labels (`predict`) based on a threshold `tau != 0.5` applied to positive-class probabilities, without changing underlying logits or calibrated probabilities. If `supports_predict_logits` or `supports_predict_proba` causes `run_adapter_inference` to overwrite `predictions = np.argmax(logits, axis=1)` or `np.argmax(probabilities, axis=1)`, threshold optimization would be silently bypassed during `evaluate()`!
     - *Recommendation*: In Phase 4/5, inspect and cleanly allow `run_adapter_inference` (or the threshold wrapper / `ModelAdapter` protocol) to preserve custom `model.predict(batch)` decisions when a custom decision rule/threshold is active (e.g., an optional flag/property such as `uses_custom_decision_rule` or calling `predict()` when available), while keeping 100% backward compatibility for all existing adapters.
2. **Minor Bug in `reporting/schema.py:105`**:
   - `build_report_dict` reads `result.metrics.get("selective", {})`, whereas `core/evaluator.py:94` stores the key `"selective_prediction"`. This should be handled carefully (check `"selective_prediction"` with fallback to `"selective"`) when extending reporting.
3. **`EvaluationResult` Lacks Input / Context Slots for Multi-Split or Robustness Diagnosis**:
   - Overfitting diagnosis requires train vs. validation metrics; robustness diagnosis requires corruption/shift results (which `RobustnessEvaluator` currently returns as a dict rather than an `EvaluationResult`).
   - *Solution*: `DiagnosisEngine.diagnose(...)` should accept `EvaluationResult` plus optional structured `context` / `train_result` / `validation_result` / `robustness_results` (or raw metric dicts), and gracefully skip rules whose required evidence is absent with explicit warnings/informational notes rather than crashing.
4. **Auto-Wrapping Scope in `TrustBench._wrap_model` (`benchmark.py:13-57`)**:
   - `_wrap_model` recognizes `ModelAdapter`, `nn.Module`, sklearn estimators (`predict` + `fit`), and ONNX `InferenceSession`. A remediated wrapper implementing `ModelAdapter` will pass `isinstance(model, ModelAdapter)` cleanly, preserving compatibility with `TrustBench(fixed_model, dataset)` and `evaluate(fixed_model, dataset)`.
   - `TrustBench._wrap_dataset` currently only recognizes `DatasetAdapter`, PyTorch `DataLoader`, and `Dataset` (does not auto-wrap `InMemoryDatasetAdapter`-compatible raw arrays or tuples unless wrapped). Preserving that or clearly documenting `InMemoryDatasetAdapter` usage avoids unexpected breaking changes.
5. **Strict Config Schema (`src/trustbench/config/schema.py`)**:
   - All Pydantic models use `ConfigDict(extra="forbid")`. Any future config additions for diagnosis/remediation (Phase 7) must be optional fields with defaults so existing `trustbench.yaml` files remain valid.
6. **`fit_temperature` Edge-Case Robustness (`src/trustbench/evaluation/uncertainty.py:67-97`)**:
   - Does not currently validate empty inputs, NaN/Inf logits, invalid class indices, or 1D binary logits. The Phase 4 remediation fix should wrap/validate inputs cleanly before calling `fit_temperature`.
7. **Existing `trustbench compare` CLI Command (`cli/main.py:269`)**:
   - `trustbench compare RUN_A RUN_B` already compares two saved artifact directories via `summary` blocks. Extending `compare` in Phase 7 must remain backward-compatible with positional `RUN_A RUN_B` arguments.

---

## 7. Proposed Architecture & Directory Structure

### Design Principles
- **Separation of Concerns**:
  - `diagnosis/` inspects evidence and emits structured `Issue` objects (`DiagnosisReport`). It never mutates models.
  - `recommendations/` maps `DiagnosisReport` + `Issue`s to actionable `Recommendation` strategies without an LLM.
  - `remediation/` exposes previewable, approval-gated, non-mutating `Fix` transforms returning wrapped `ModelAdapter` instances + provenance records.
  - `comparison` (extending `experiments/comparison.py` or a dedicated before/after evaluator module) verifies remediation outcomes against acceptance criteria.
- **Framework-Agnostic Core**: All three new subsystems operate on `EvaluationResult`, `ModelAdapter`, `DatasetAdapter`, and NumPy arrays.
- **Deterministic & Explainable**: Every `Issue`, `Recommendation`, and `FixResult` carries explicit quantitative evidence, thresholds, assumptions, and trace metadata.

### Proposed Directory Structure (Do Not Create Until Phase Approval)

```
src/trustbench/
├── diagnosis/                  # Phase 1 & Phase 2
│   ├── __init__.py
│   ├── issue.py                # Issue, IssueSeverity, IssueCategory, DiagnosisReport
│   ├── registry.py             # DiagnosticRule protocol/ABC, RuleRegistry, @register_rule
│   ├── engine.py               # DiagnosisEngine (config, filtering, dedup, ranking, warnings)
│   └── rules/
│       ├── __init__.py
│       ├── calibration.py      # ECE, Adaptive ECE, Brier, NLL diagnostics
│       ├── overfitting.py      # Train-vs-val gap diagnostics (requires multi-split evidence)
│       ├── imbalance.py        # Class frequency & per-class recall disparity diagnostics
│       ├── robustness.py       # Corruption/perturbation degradation diagnostics
│       └── threshold.py        # Precision/recall trade-off & FP/FN imbalance diagnostics
│
├── recommendations/            # Phase 3
│   ├── __init__.py
│   ├── recommendation.py       # Recommendation, AutomationLevel, RecommendationReport
│   ├── registry.py             # RecommendationStrategy protocol/ABC, RecommendationRegistry
│   ├── engine.py               # RecommendationEngine (issue-to-strategy matching & ranking)
│   └── strategies/
│       ├── __init__.py
│       ├── calibration.py      # Temperature scaling strategy
│       ├── regularization.py   # Weight decay / dropout / early stopping / complexity guidance
│       ├── augmentation.py     # Targeted & robustness augmentation strategy
│       ├── imbalance.py        # Class weighting / resampling / stratified split strategy
│       └── threshold.py        # Decision threshold optimization strategy
│
├── remediation/                # Phase 4
│   ├── __init__.py
│   ├── base.py                 # Fix, FixPreview, FixResult, Calibration/Threshold ModelWrappers
│   ├── registry.py             # FixRegistry
│   ├── engine.py               # RemediationEngine (check applicability, preview, approve & apply)
│   └── fixes/
│       ├── __init__.py
│       ├── temperature_scaling.py      # Non-mutating TemperatureScaledModelAdapter fix
│       └── threshold_optimization.py   # Non-mutating ThresholdAdjustedModelAdapter fix
│
├── evaluation/ / experiments/  # Phase 5: Before/After Remediation Comparison
│   └── (extend experiments/comparison.py or add remediation comparison helper)
│
├── benchmark.py                # Phase 6: TrustBench.diagnose / recommend / remediate / compare
├── cli/main.py                 # Phase 7: trustbench diagnose / recommend / remediate / compare
└── reporting/                  # Phase 7: Extend schema.py / html_report.py / tables.py
```

---

## 8. Recommended Implementation Order

1. **Phase 1 — Diagnosis Foundation**: `Issue`, `IssueSeverity`, `DiagnosisReport`, `DiagnosticRule`, `RuleRegistry`, `DiagnosisEngine`, and unit tests (handling disabled rules, missing metrics, deduplication, and certainty vs. severity separation).
2. **Phase 2 — Initial Diagnostic Rules**: Calibration, overfitting, class imbalance, robustness, and decision threshold rules with configurable, dataset-aware thresholds and positive/negative/missing-evidence unit tests.
3. **Phase 3 — Recommendation Engine**: `Recommendation`, `AutomationLevel`, `RecommendationEngine`, `RecommendationRegistry`, and evidence-linked strategies for all 5 problem areas.
4. **Phase 4 — Remediation Foundation**: `RemediationEngine`, preview & explicit `approve=True` gate, non-mutating `ModelAdapter` wrappers, split-leakage safeguards, Fix 1 (Temperature Scaling), Fix 2 (Binary Decision Threshold Optimization, plus solving the `run_adapter_inference` `predict()` override behavior).
5. **Phase 5 — Before/After Evaluation & Verification**: Structured comparison between original and remediated models using `METRIC_DIRECTIONS`, acceptance criteria, holistic verdicts (*Improvement verified*, *Partial improvement*, *No meaningful improvement*, *Regression detected*, *Inconclusive*), and provenance.
6. **Phase 6 — Public API Integration**: Integrate into `TrustBench` and `trustbench.__init__` with full backward compatibility and end-to-end integration tests.
7. **Phase 7 — CLI & Reporting**: Extend `trustbench.cli.main` (`diagnose`, `recommend`, `remediate`, enhanced `compare`) and add optional diagnosis/remediation sections to JSON/HTML reports.
8. **Phase 8 — Documentation & Release Readiness**: Update `README.md`, `docs/`, `CHANGELOG.md`, add end-to-end example, and run full verification (`uv run pytest`, `uv run ruff check`, `uv run mypy`).

---

## 9. Decisions Requiring User Approval Before Phase 1

1. **Inference Engine Decision-Rule Override (`src/trustbench/core/inference.py`)**: Approve allowing `run_adapter_inference` to respect custom `predict()` outputs when a `ModelAdapter` indicates a custom decision rule (such as an optimized threshold wrapper), instead of always recomputing `argmax(logits)` / `argmax(probabilities)`.
2. **Threshold & Diagnosis Input Model**: Confirm whether `DiagnosisEngine.diagnose(...)` should accept `EvaluationResult` plus an optional `DiagnosticContext` (for train/validation comparison metrics, class counts, or `RobustnessEvaluator` dict outputs) so existing `EvaluationResult` remains untouched.
3. **Diagnostic Certainty vs. Severity Modeling**: Confirm keeping `severity` (`critical`, `high`, `medium`, `low`, `informational`) and `certainty` (e.g., `float` in `[0.0, 1.0]` or categorical confidence derived from sample size and evidence completeness) as strictly separate fields on `Issue`.
4. **Directory & Module Placement**: Approve the proposed package layout (`diagnosis/`, `recommendations/`, `remediation/`) and confirm replacing the empty placeholder files currently in `src/trustbench/diagnosis/` during Phase 1.
