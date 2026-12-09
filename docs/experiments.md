# Experiment Management & Reproducibility

TrustBench provides local experiment tracking, lineage recording, and reproducibility verification without requiring a hosted platform.

---

## Storage Backends

TrustBench offers two swappable storage implementations:

1. **Filesystem Storage (`FilesystemExperimentStore`)**:
   - Zero-database dependency.
   - Atomically organizes runs into a transparent folder structure:
     ```text
     artifacts/experiments/<experiment_id>/
     ├── manifest.json       # Experiment status, lifecycle, and SHA-256 hashes
     ├── metadata.json       # Model, dataset, environment, and hardware info
     ├── metrics.json        # Structured scalar evaluation metrics
     ├── config.json         # Exact configuration snapshot
     └── predictions.npz     # Compressed NumPy arrays (predictions, targets, probabilities)
     ```

2. **SQLite Storage (`SQLiteExperimentStore`)**:
   - Relational persistence using SQLAlchemy.
   - Enables fast multi-experiment queries, filtering, and cross-run aggregations.

---

## Lineage & Provenance Tracking

TrustBench automatically captures comprehensive lineage to guarantee reproducibility:
- **Model Checkpoint SHA-256**: Cryptographic digest of model weight files.
- **Dataset Fingerprint**: SHA-256 of dataset sample IDs and labels.
- **Random Seeds**: Global seeds recorded for Python, NumPy, and PyTorch.
- **Environment & Hardware**: Python version, OS platform, GPU driver & device name.
- **Execution Timestamps**: ISO 8601 creation and completion timestamps.

---

## Verifying Integrity

```python
from trustbench.storage.filesystem import FilesystemExperimentStore

store = FilesystemExperimentStore("artifacts/experiments")
checksums = store.verify_checksums("my_experiment_id")

for artifact, is_valid in checksums.items():
    print(f"{artifact}: {'VALID' if is_valid else 'CORRUPTED'}")
```

---

## Exporting & Importing Experiments

Experiments can be exported to standalone, portable `.tar.gz` archives:

```python
# Export
archive_path = store.export("my_experiment_id", "my_experiment.tar.gz")

# Import safely with ZipSlip protection
new_record = store.import_experiment("my_experiment.tar.gz")
```

---

## Before/After Remediation Comparison

TrustBench provides structured before/after verification comparing an original model against a remediated wrapper on a strictly separated evaluation split (`test`), preventing fitting-set data leakage:

```python
from trustbench.remediation import (
    AcceptanceCriteria,
    RemediationData,
    run_before_after_comparison,
)

workflow = run_before_after_comparison(
    original_model=model,
    evaluation_dataset=test_dataset,
    remediation_id="temperature_scaling",
    fitting_data=RemediationData(split_name="calibration", dataset=cal_dataset),
    approve=True,
    acceptance_criteria=AcceptanceCriteria(
        required_improvements=["ece"],
        no_regression_metrics=["accuracy"],
    ),
)

print(workflow.comparison.outcome.value)
workflow.comparison.save("artifacts/comparison_run")
```

Comparison reports classify outcomes into `improvement_verified`, `partial_improvement`, `no_meaningful_improvement`, `regression_detected`, or `inconclusive`, track absolute and relative metric deltas, distinguish calibration-only improvements from accuracy gains, and persist `comparison_report.json` alongside `comparison_report.md`.
