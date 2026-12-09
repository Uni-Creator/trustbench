# CIFAR-10 Benchmark: Five Small Models

Reproducible evaluation, diagnosis, robustness testing, and post-hoc calibration remediation of five compact CIFAR-10 architectures using **TrustBench v0.3.0**.

> [!NOTE]
> Model checkpoints (`*.pt`) are intentionally excluded from Git to keep the repository lightweight. Full checkpoint SHA-256 hashes, parameter counts, and training configurations are recorded in [`model_metadata.json`](model_metadata.json), and training can be reproduced using [`scripts/train_all_models.py`](../../scripts/train_all_models.py).

---

## 1. Models & Dataset Setup

- **Models** (defined in `trustbench.models`):
  - `shufflenetv2_0_5` (`ShuffleNetV2(0.5)`, 351,834 params, epoch 96)
  - `pnasnet_b` (`PNASNetB()`, 447,910 params, epoch 100)
  - `shufflenet_g3` (`ShuffleNetG3()`, 921,490 params, epoch 97)
  - `lenet` (`LeNet()`, 62,006 params, epoch 95)
  - `pnasnet_a` (`PNASNetA()`, 136,110 params, epoch 1 — diverged during training with `NaN` weights)
- **Dataset & Splits**:
  - Official **CIFAR-10** test set (`n = 10,000`) for all baseline, robustness, and post-remediation evaluations.
  - Deterministic validation split (`n = 5,000`, `seed = 42`, `val_fraction = 0.1`) carved from the official training set for fitting temperature scaling.
  - Preprocessing: `ToTensor()` + `Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616))`.
- **Full Configuration & Software Versions**: See [`benchmark_config.yaml`](benchmark_config.yaml) (`Python 3.11.15`, `PyTorch 2.14.1+cu130`, `TrustBench 0.3.0`, `CUDA` on NVIDIA GPU).

---

## 2. Baseline & Robustness Results

All raw tabular outputs are stored in [`results/baseline_results.csv`](results/baseline_results.csv) and [`results/comparison.json`](results/comparison.json).

| Model | Accuracy | Macro-F1 | ECE | MCE | Brier | NLL | Mean Corrupted Acc | Mean S3 Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pnasnet_b` | 0.9085 | 0.9088 | 0.0391 | 0.7503 | 0.1390 | 0.3079 | 0.6594 | 0.5052 |
| `shufflenet_g3` | 0.8984 | 0.8983 | 0.0331 | 0.2426 | 0.1507 | 0.3137 | **0.6646** | 0.4866 |
| `shufflenetv2_0_5` | 0.8732 | 0.8730 | 0.0214 | 0.1130 | 0.1863 | 0.3823 | 0.6270 | 0.4430 |
| `lenet` | 0.7217 | 0.7204 | **0.0116** | 0.1197 | 0.3833 | 0.8085 | 0.5457 | 0.3830 |
| `pnasnet_a` *(NaN weights)* | 0.1000 | 0.0182 | 0.0000 | 0.0000 | `NaN` | `NaN` | 0.1000 | 0.1000 |

![Accuracy Comparison](figures/accuracy_comparison.png)

![Robustness Comparison](figures/robustness_comparison.png)

---

## 3. Remediation (Temperature Scaling) & Before/After Comparison

Temperature scaling was fitted on the held-out validation split (`n = 5,000`) and verified on the test split (`n = 10,000`) with `AcceptanceCriteria(required_improvements=["ece"], no_regression_metrics=["accuracy"])`. Full deltas are in [`results/remediation_results.csv`](results/remediation_results.csv).

| Model | Fitted $T^*$ | Accuracy (Before → After) | ECE (Before → After) | NLL (Before → After) | Brier (Before → After) | Verification Outcome |
|---|---:|---:|---:|---:|---:|---|
| `shufflenetv2_0_5` | 1.1428 | 0.8732 → 0.8732 | 0.0214 → **0.0086** (-60%) | 0.3823 → **0.3765** | 0.1863 → **0.1853** | `improvement_verified` |
| `pnasnet_b` | 1.3988 | 0.9085 → 0.9085 | 0.0391 → **0.0092** (-77%) | 0.3079 → **0.2784** | 0.1390 → **0.1337** | `improvement_verified` |
| `shufflenet_g3` | 1.3358 | 0.8984 → 0.8984 | 0.0331 → **0.0058** (-82%) | 0.3137 → **0.2951** | 0.1507 → **0.1469** | `improvement_verified` |
| `lenet` | 0.9904 | 0.7217 → 0.7217 | 0.0116 → 0.0130 (+12%) | 0.8085 → 0.8086 | 0.3833 → 0.3833 | `partial_improvement` *(ECE regressed)* |
| `pnasnet_a` | — | 0.1000 → — | 0.0000 → — | `NaN` → — | `NaN` → — | `failed` *(non-finite logits rejected)* |

![Calibration Comparison](figures/calibration_comparison.png)

![Reliability Diagrams](figures/reliability_diagram.png)

### Key Findings (Including Unsuccessful Cases)
1. **Overconfident models improved substantially**: `shufflenetv2_0_5`, `pnasnet_b`, and `shufflenet_g3` all learned $T^* > 1.0$, cutting test ECE by 60%–82% and lowering NLL & Brier score without altering accuracy.
2. **Already-calibrated model regressed under temperature scaling**: `lenet` had low initial ECE (`0.0116`), so fitting $T^* = 0.9904$ on validation data slightly worsened test ECE (`0.0130`) and NLL (`0.8086`). `TrustBench.compare()` caught this regression rather than reporting an unconditional success.
3. **NaN-weight failure handled safely**: `pnasnet_a` collapsed to `NaN` weights at epoch 1 (`10%` random-guess accuracy). `TrustBench.remediate()` detected non-finite logits (`ValueError: logits contain non-finite (NaN or Inf) values.`) and failed safely without mutating the model.

---

## 4. Reproducing This Benchmark

1. Train the five CIFAR-10 models using the repository training script:
   ```bash
   uv run python scripts/train_all_models.py \
     --data-dir ./data \
     --output-dir ./runs/top5_small_models \
     --models-package trustbench.models \
     --models lenet pnasnet_a shufflenetv2_0_5 pnasnet_b shufflenet_g3 \
     --seed 42
   ```
2. Run `TrustBench` evaluation, diagnosis, recommendation, temperature scaling remediation, and before/after comparison on each checkpoint as configured in [`benchmark_config.yaml`](benchmark_config.yaml).
