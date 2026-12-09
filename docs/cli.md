# Command Line Interface (CLI) Reference

TrustBench provides a Click-powered CLI executable via `trustbench`.

---

## Commands Overview

| Command | Usage | Description |
|---|---|---|
| `version` | `trustbench version` | Print installed package version |
| `init` | `trustbench init [-o PATH] [--force]` | Scaffold a `trustbench.yaml` configuration |
| `validate` | `trustbench validate [CONFIG]` | Check syntax and schema of configuration file |
| `evaluate` | `trustbench evaluate [CONFIG] [OPTIONS]` | Execute evaluation pipeline from config |
| `diagnose` | `trustbench diagnose RUN_DIR [OPTIONS]` | Diagnose reliability issues from saved artifacts |
| `recommend` | `trustbench recommend TARGET [OPTIONS]` | Generate evidence-linked recommendations |
| `remediate` | `trustbench remediate -r ID --calibration-dir DIR` | Preview or apply an approved remediation |
| `inspect` | `trustbench inspect RUN_DIR` | Print metrics summary from an artifact directory |
| `compare` | `trustbench compare RUN_A RUN_B [OPTIONS]` | Compare two experiment directories (summary or structured verification) |

---

## 1. `trustbench version`
Prints the installed package version.

```bash
$ trustbench version
trustbench 0.3.0
```

---

## 2. `trustbench init`
Generates a starter configuration file with recommended evaluation defaults.

```bash
# Creates trustbench.yaml in current directory
trustbench init

# Specify custom file name
trustbench init --output custom_eval.yaml

# Overwrite existing file
trustbench init --force
```

---

## 3. `trustbench validate`
Validates model paths, dataset settings, metric groups, and reporting parameters without running inference.

```bash
$ trustbench validate trustbench.yaml
✓ trustbench.yaml is valid.
```

If validation fails, specific syntax or path errors are displayed with actionable hints.

---

## 4. `trustbench evaluate`
Executes model inference and metric computation as specified in the configuration file.

```bash
# Evaluate using default trustbench.yaml
trustbench evaluate

# Pass config path as positional argument
trustbench evaluate configs/cifar10_resnet18.yaml

# Pass config path via flag
trustbench evaluate --config configs/cifar10_resnet18.yaml

# Override output directory
trustbench evaluate trustbench.yaml --output-dir ./results/run_1

# Quiet or verbose modes
trustbench evaluate trustbench.yaml --quiet
trustbench evaluate trustbench.yaml --verbose
```

---

## 5. Diagnosis, Recommendation, Remediation & Comparison

```bash
# Diagnose issues from a saved evaluation run
trustbench diagnose ./artifacts/test_before --format json --output ./diagnosis.json

# Generate recommendations (with calibration split confirmation)
trustbench recommend ./diagnosis.json --has-calibration-split --has-logits

# Preview and apply an approved fix using a non-test calibration split
trustbench remediate -r temperature_scaling --calibration-dir ./artifacts/cal_run --preview
trustbench remediate -r temperature_scaling --calibration-dir ./artifacts/cal_run --approve -o ./artifacts/rem

# Compare before and after runs with acceptance criteria and JSON/Markdown/HTML reports
trustbench compare ./artifacts/test_before ./artifacts/test_after \
  --remediation-json ./artifacts/rem/remediation.json \
  --require-improvement ece \
  --no-regression accuracy \
  --output-dir ./artifacts/comparison \
  --format markdown
```
