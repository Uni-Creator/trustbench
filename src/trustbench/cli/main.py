"""TrustBench CLI — built on Click."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import click

# Helpers


_DEFAULT_CONFIG = """\
# TrustBench configuration  (config_version: 1)
config_version: 1
experiment_name: my_experiment
seed: 42

model:
  checkpoint_path: checkpoints/model.pth
  arch_name: ResNet18
  num_classes: 10
  device: null           # auto-detect

dataset:
  data_dir: data/
  dataset_type: cifar10
  batch_size: 100
  num_workers: 0
  split: test

metrics:
  groups:
    - classification
    - calibration
    - uncertainty
  temperature: null

robustness:
  enabled: false
  corruption_types: []
  severity_levels: [1, 2, 3, 4, 5]

reporting:
  output_dir: trustbench_output
  save_html: true
  save_json: true
"""


def _echo_ok(msg: str) -> None:
    click.echo(click.style("✓ ", fg="green") + msg)


def _echo_err(msg: str) -> None:
    click.echo(click.style("✗ ", fg="red") + msg, err=True)


def _echo_info(msg: str) -> None:
    click.echo(click.style("→ ", fg="cyan") + msg)



# CLI group



@click.group()
@click.version_option(package_name="trustbench", prog_name="trustbench")
def app() -> None:
    """TrustBench — model reliability evaluation framework."""



# version



@app.command("version")
def version_cmd() -> None:
    """Print the installed TrustBench version and exit."""
    try:
        from importlib.metadata import version as _version

        ver = _version("trustbench")
    except Exception:  # noqa: BLE001
        ver = "unknown"
    click.echo(f"trustbench {ver}")



# init



@app.command("init")
@click.option(
    "--output",
    "-o",
    default="trustbench.yaml",
    show_default=True,
    help="Name of the config file to create.",
)
@click.option("--force", is_flag=True, help="Overwrite an existing config file.")
def init(output: str, force: bool) -> None:
    """Scaffold a trustbench.yaml config file in the current directory."""
    out = Path(output)
    if out.exists() and not force:
        _echo_err(f"{out} already exists. Use --force to overwrite.")
        sys.exit(1)
    out.write_text(_DEFAULT_CONFIG, encoding="utf-8")
    _echo_ok(f"Created {out}")
    _echo_info("Edit the file and run:  trustbench evaluate --config trustbench.yaml")



# validate



@app.command("validate")
@click.argument("config", default="trustbench.yaml")
def validate(config: str) -> None:
    """Validate a YAML config file and report any errors.

    CONFIG is the path to the YAML file (default: trustbench.yaml).
    """
    from trustbench.config.loader import validate_config

    errors = validate_config(config)
    if not errors:
        _echo_ok(f"{config} is valid.")
    else:
        for err in errors:
            _echo_err(err)
        sys.exit(1)



# evaluate



@app.command("evaluate")
@click.argument("config_arg", required=False, default=None)
@click.option("--config", "-c", default=None, help="Path to config YAML.")
@click.option("--output-dir", "-o", default=None, help="Override output directory.")
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress output.")
@click.option("--verbose", "-v", is_flag=True, help="Print full metrics JSON.")
def evaluate_cmd(
    config_arg: str | None,
    config: str | None,
    output_dir: str | None,
    quiet: bool,
    verbose: bool,
) -> None:
    """Run evaluation as defined in CONFIG."""
    from trustbench.benchmark import TrustBench
    from trustbench.config.loader import load_config
    from trustbench.reporting.html_report import generate_html_report
    from trustbench.reporting.result_io import save_result

    config_path = config_arg or config or "trustbench.yaml"

    if not quiet:
        _echo_info(f"Loading config: {config_path}")

    try:
        cfg = load_config(config_path)
    except (FileNotFoundError, ValueError) as exc:
        _echo_err(str(exc))
        sys.exit(1)

    if output_dir:
        out = Path(output_dir)
    else:
        out = Path(cfg.resolve_path(cfg.reporting.output_dir))

    if not quiet:
        _echo_info(f"Output directory: {out}")
        _echo_info("Running evaluation…")

    try:
        tb = TrustBench.from_config(config_path)
        result = tb.evaluate()
    except Exception as exc:  # noqa: BLE001
        _echo_err(f"Evaluation failed: {exc}")
        if verbose:
            import traceback

            traceback.print_exc()
        sys.exit(1)

    # Save artifacts
    save_result(result, out, experiment_name=cfg.experiment_name)

    # HTML report
    if cfg.reporting.save_html:
        report_path = generate_html_report(
            result, out, config=cfg, experiment_name=cfg.experiment_name
        )
        if not quiet:
            _echo_ok(f"HTML report: {report_path}")

    summary = result.summary
    if not quiet:
        click.echo("\n" + click.style("── Summary ──", bold=True))
        for key, val in summary.items():
            if val is not None:
                click.echo(f"  {key:<20} {val}")

    if verbose:
        click.echo("\n" + click.style("── Full Metrics ──", bold=True))
        click.echo(json.dumps(result.metrics, indent=2, default=str))

    _echo_ok("Done.")



# inspect



@app.command("inspect")
@click.argument("run_dir")
def inspect(run_dir: str) -> None:
    """Print a metrics summary from an artifact directory RUN_DIR."""
    from trustbench.reporting.artifacts import load_experiment_artifacts

    try:
        artifacts = load_experiment_artifacts(run_dir)
    except FileNotFoundError as exc:
        _echo_err(str(exc))
        sys.exit(1)

    metrics = artifacts.get("metrics", {})
    summary = metrics.get("summary", {})
    metadata = artifacts.get("metadata", {})

    click.echo(click.style(f"\nRun: {run_dir}", bold=True))
    if "experiment_name" in metadata:
        click.echo(f"  experiment : {metadata['experiment_name']}")
    if "timestamp" in metadata:
        click.echo(f"  timestamp  : {metadata['timestamp']}")

    click.echo(click.style("\n── Metrics Summary ──", bold=True))
    if summary:
        for key, val in summary.items():
            if val is not None:
                click.echo(f"  {key:<20} {val}")
    else:
        click.echo("  (no summary block found)")

    pred_data = artifacts.get("predictions", {})
    n_samples = 0
    if "predictions" in pred_data:
        import numpy as np

        n_samples = len(np.asarray(pred_data["predictions"]))
    click.echo(f"\n  total samples: {n_samples}")



# compare



@app.command("compare")
@click.argument("run_a")
@click.argument("run_b")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json", "markdown"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format.",
)
@click.option("--output-dir", "-o", default=None, help="Directory to save comparison reports (JSON, Markdown, HTML).")
@click.option("--remediation-json", default=None, help="Optional remediation.json provenance file.")
@click.option("--evaluation-split", default="test", show_default=True, help="Name of evaluated split.")
@click.option("--min-delta", type=float, default=1e-4, show_default=True, help="Minimum change threshold.")
@click.option("--require-improvement", multiple=True, help="Metric(s) required to improve.")
@click.option("--no-regression", multiple=True, help="Protected metric(s) that must not regress.")
def compare(
    run_a: str,
    run_b: str,
    output_format: str,
    output_dir: str | None,
    remediation_json: str | None,
    evaluation_split: str,
    min_delta: float,
    require_improvement: tuple[str, ...],
    no_regression: tuple[str, ...],
) -> None:
    """Compare metrics between two artifact directories RUN_A and RUN_B."""
    from trustbench.reporting.artifacts import NpEncoder, load_experiment_artifacts

    try:
        a_art = load_experiment_artifacts(run_a)
        b_art = load_experiment_artifacts(run_b)
    except FileNotFoundError as exc:
        _echo_err(str(exc))
        sys.exit(1)

    use_structured = bool(
        output_format.lower() != "text"
        or output_dir is not None
        or remediation_json is not None
        or require_improvement
        or no_regression
    )

    if use_structured:
        from trustbench.remediation.remediation import AcceptanceCriteria
        from trustbench.remediation.verification import compare_evaluation_results
        from trustbench.reporting.html_report import generate_html_report

        res_a = _artifacts_to_evaluation_result(a_art)
        res_b = _artifacts_to_evaluation_result(b_art)

        fitting_split_name = None
        if remediation_json is not None:
            try:
                rem_payload = json.loads(Path(remediation_json).read_text(encoding="utf-8"))
                fitting_split_name = (rem_payload.get("dataset_metadata") or {}).get("split_name")
            except (OSError, json.JSONDecodeError) as exc:
                _echo_err(f"Failed to read remediation JSON {remediation_json}: {exc}")
                sys.exit(1)

        criteria = (
            AcceptanceCriteria(
                required_improvements=list(require_improvement),
                no_regression_metrics=list(no_regression),
            )
            if (require_improvement or no_regression)
            else None
        )

        try:
            comp = compare_evaluation_results(
                res_a,
                res_b,
                fitting_split_name=fitting_split_name,
                evaluation_split_name=evaluation_split,
                min_delta=min_delta,
                acceptance_criteria=criteria,
            )
        except ValueError as exc:
            _echo_err(str(exc))
            sys.exit(1)

        if output_dir is not None:
            out_path = Path(output_dir)
            comp.save(out_path)
            generate_html_report(
                res_b,
                out_path,
                experiment_name=f"comparison_{Path(run_a).name}_vs_{Path(run_b).name}",
                comparison=comp,
                filename="comparison.html",
            )
            _echo_ok(f"Saved comparison reports to {out_path}")

        fmt = output_format.lower()
        if fmt == "json":
            click.echo(json.dumps(comp.to_dict(), indent=2, cls=NpEncoder))
        elif fmt == "markdown":
            click.echo(comp.to_markdown())
        else:
            click.echo(click.style(f"\nComparison Outcome: {comp.outcome.value}", bold=True))
            click.echo(f"Acceptance Criteria Met: {comp.meets_acceptance_criteria}")
            click.echo(click.style(f"\n{'Metric':<20} {'Before':>10} {'After':>10} {'Delta':>10} {'Outcome':>12}", bold=True))
            click.echo("─" * 66)
            for name in sorted(comp.metric_deltas.keys()):
                d = comp.metric_deltas[name]
                click.echo(
                    f"{name:<20} {d.before:>10.4f} {d.after:>10.4f} "
                    f"{d.absolute_change:>+10.4f} {d.outcome:>12}"
                )
        return

    a_summary: dict = a_art.get("metrics", {}).get("summary", {})
    b_summary: dict = b_art.get("metrics", {}).get("summary", {})

    all_keys = sorted(set(a_summary) | set(b_summary))

    click.echo(click.style(f"\n{'Metric':<20} {'Run A':>12} {'Run B':>12} {'Δ (B-A)':>12}", bold=True))
    click.echo("─" * 60)
    for key in all_keys:
        a_val = a_summary.get(key)
        b_val = b_summary.get(key)
        try:
            delta = float(b_val) - float(a_val)  # type: ignore[arg-type]
            delta_str = f"{delta:+.4f}"
            color = "green" if delta > 0 else ("red" if delta < 0 else "white")
            delta_str = click.style(delta_str, fg=color)
        except (TypeError, ValueError):
            delta_str = "N/A"

        a_str = f"{a_val:.4f}" if isinstance(a_val, float) else str(a_val)
        b_str = f"{b_val:.4f}" if isinstance(b_val, float) else str(b_val)
        click.echo(f"{key:<20} {a_str:>12} {b_str:>12} {delta_str:>12}")


def _artifacts_to_evaluation_result(artifacts: dict[str, Any]) -> Any:
    import numpy as np

    from trustbench.core.results import EvaluationResult

    pred_data = artifacts.get("predictions", {})
    preds = np.asarray(pred_data.get("predictions", []))
    labels = np.asarray(pred_data.get("labels", []))
    sample_ids = np.asarray(pred_data.get("sample_ids", np.arange(len(labels))))
    logits = pred_data.get("logits")
    if logits is not None and np.asarray(logits).size == 0:
        logits = None
    probabilities = pred_data.get("probabilities")
    if probabilities is not None and np.asarray(probabilities).size == 0:
        probabilities = None

    return EvaluationResult(
        metrics=artifacts.get("metrics", {}),
        predictions=preds,
        labels=labels,
        sample_ids=sample_ids,
        logits=np.asarray(logits) if logits is not None else None,
        probabilities=np.asarray(probabilities) if probabilities is not None else None,
        capabilities={
            "predict": len(preds) > 0,
            "predict_proba": probabilities is not None,
            "predict_logits": logits is not None,
        },
        metadata=artifacts.get("metadata", {}),
    )


def _load_diagnosis_from_target(
    target: str,
    *,
    disabled_rules: tuple[str, ...] = (),
    enabled_rules: tuple[str, ...] = (),
    robustness_json: str | None = None,
    train_dir: str | None = None,
    val_dir: str | None = None,
) -> tuple[Any, dict[str, Any] | None]:
    from trustbench.diagnosis import DiagnosisEngine, DiagnosticContext
    from trustbench.reporting.artifacts import load_experiment_artifacts

    target_path = Path(target)
    if target_path.is_file():
        payload = json.loads(target_path.read_text(encoding="utf-8"))
        return payload, None

    artifacts = load_experiment_artifacts(target_path)
    eval_result = _artifacts_to_evaluation_result(artifacts)

    robustness_data = None
    if robustness_json is not None:
        robustness_data = json.loads(Path(robustness_json).read_text(encoding="utf-8"))

    train_res = (
        _artifacts_to_evaluation_result(load_experiment_artifacts(train_dir))
        if train_dir
        else None
    )
    val_res = (
        _artifacts_to_evaluation_result(load_experiment_artifacts(val_dir))
        if val_dir
        else None
    )

    ctx = None
    if robustness_data is not None or (train_res is not None and val_res is not None):
        ctx = DiagnosticContext(
            train_result=train_res,
            validation_result=val_res,
            robustness_results=robustness_data,
        )

    engine = DiagnosisEngine(
        enabled_rules=list(enabled_rules) if enabled_rules else None,
        disabled_rules=list(disabled_rules) if disabled_rules else None,
    )
    return engine.diagnose(eval_result, context=ctx), artifacts


# diagnose


@app.command("diagnose")
@click.argument("run_dir")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json", "markdown"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format.",
)
@click.option("--output", "-o", default=None, help="Optional file or directory to save diagnosis output.")
@click.option("--disable-rule", multiple=True, help="Diagnostic rule ID(s) to disable.")
@click.option("--enable-rule", multiple=True, help="Diagnostic rule ID(s) to enable exclusively.")
@click.option("--robustness-json", default=None, help="Optional robustness JSON file for shift diagnosis.")
@click.option("--train-dir", default=None, help="Optional training artifact directory for overfitting checks.")
@click.option("--val-dir", default=None, help="Optional validation artifact directory for overfitting checks.")
def diagnose_cmd(
    run_dir: str,
    output_format: str,
    output: str | None,
    disable_rule: tuple[str, ...],
    enable_rule: tuple[str, ...],
    robustness_json: str | None,
    train_dir: str | None,
    val_dir: str | None,
) -> None:
    """Diagnose reliability issues from a saved evaluation directory RUN_DIR."""
    from trustbench.reporting.artifacts import NpEncoder

    try:
        report, _ = _load_diagnosis_from_target(
            run_dir,
            disabled_rules=disable_rule,
            enabled_rules=enable_rule,
            robustness_json=robustness_json,
            train_dir=train_dir,
            val_dir=val_dir,
        )
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        _echo_err(str(exc))
        sys.exit(1)

    report_dict = report.to_dict() if hasattr(report, "to_dict") else report

    if output is not None:
        out_path = Path(output)
        if out_path.is_dir() or not out_path.suffix:
            out_path.mkdir(parents=True, exist_ok=True)
            out_file = out_path / "diagnosis.json"
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_file = out_path
        out_file.write_text(json.dumps(report_dict, indent=2, cls=NpEncoder), encoding="utf-8")
        _echo_ok(f"Saved diagnosis report to {out_file}")

    fmt = output_format.lower()
    if fmt == "json":
        click.echo(json.dumps(report_dict, indent=2, cls=NpEncoder))
        return

    issues = report_dict.get("issues", [])
    if fmt == "markdown":
        lines = ["# TrustBench Diagnosis Report", "", f"Total issues: **{len(issues)}**", ""]
        for iss in issues:
            lines.append(
                f"- **[{iss['severity'].upper()}] {iss['name']}** "
                f"(`{iss['category']}`, certainty={iss['certainty']:.2f}): {iss['explanation']}"
            )
        click.echo("\n".join(lines))
        return

    click.echo(click.style(f"\nDiagnosis: {len(issues)} issue(s) detected", bold=True))
    for iss in issues:
        click.echo(
            f"  [{iss['severity'].upper():<13}] {iss['name']} "
            f"(category={iss['category']}, certainty={iss['certainty']:.2f})"
        )
        click.echo(f"      {iss['explanation']}")
    if not issues:
        _echo_ok("No reliability issues detected.")


# recommend


@app.command("recommend")
@click.argument("target")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json", "markdown"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format.",
)
@click.option("--output", "-o", default=None, help="Optional file or directory to save recommendations.")
@click.option("--has-calibration-split", is_flag=True, help="Confirm a held-out calibration split exists.")
@click.option("--has-validation-split", is_flag=True, help="Confirm a held-out validation split exists.")
@click.option("--has-logits/--no-logits", default=None, help="Override whether logits are available.")
def recommend_cmd(
    target: str,
    output_format: str,
    output: str | None,
    has_calibration_split: bool,
    has_validation_split: bool,
    has_logits: bool | None,
) -> None:
    """Generate recommendations from an artifact directory or diagnosis JSON TARGET."""
    from trustbench.diagnosis.issue import DiagnosisReport, Issue
    from trustbench.recommendations import RecommendationContext, RecommendationEngine
    from trustbench.reporting.artifacts import NpEncoder

    try:
        diag_obj, artifacts = _load_diagnosis_from_target(target)
    except (FileNotFoundError, json.JSONDecodeError, OSError) as exc:
        _echo_err(str(exc))
        sys.exit(1)

    if isinstance(diag_obj, dict):
        issues = [
            Issue(
                issue_id=i["issue_id"],
                name=i["name"],
                category=i["category"],
                severity=i["severity"],
                certainty=i["certainty"],
                explanation=i["explanation"],
                triggering_rule=i["triggering_rule"],
                evidence=i.get("evidence", {}),
                possible_causes=i.get("possible_causes", []),
                related_recommendations=i.get("related_recommendations", []),
                metadata=i.get("metadata", {}),
            )
            for i in diag_obj.get("issues", [])
        ]
        diag_report = DiagnosisReport(issues=issues)
    else:
        diag_report = diag_obj

    inferred_logits = has_logits
    inferred_probs = None
    if artifacts is not None:
        preds = artifacts.get("predictions", {})
        if inferred_logits is None:
            inferred_logits = "logits" in preds and len(preds["logits"]) > 0
        inferred_probs = "probabilities" in preds and len(preds["probabilities"]) > 0

    ctx = RecommendationContext(
        has_calibration_split=has_calibration_split,
        has_validation_split=has_validation_split,
        has_logits=inferred_logits,
        has_probabilities=inferred_probs,
    )
    rec_report = RecommendationEngine().recommend(diag_report, context=ctx)
    rec_dict = rec_report.to_dict()

    if output is not None:
        out_path = Path(output)
        if out_path.is_dir() or not out_path.suffix:
            out_path.mkdir(parents=True, exist_ok=True)
            out_file = out_path / "recommendations.json"
        else:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_file = out_path
        out_file.write_text(json.dumps(rec_dict, indent=2, cls=NpEncoder), encoding="utf-8")
        _echo_ok(f"Saved recommendations to {out_file}")

    fmt = output_format.lower()
    if fmt == "json":
        click.echo(json.dumps(rec_dict, indent=2, cls=NpEncoder))
        return

    recs = rec_dict.get("recommendations", [])
    if fmt == "markdown":
        lines = ["# TrustBench Recommendations", "", f"Total: **{len(recs)}**", ""]
        for r in recs:
            lines.append(
                f"- **[{r['priority'].upper()}] {r['title']}** (`{r['recommendation_id']}`, "
                f"automation=`{r['automation_level']}`): {r['expected_benefit']}"
            )
        click.echo("\n".join(lines))
        return

    click.echo(click.style(f"\nRecommendations ({len(recs)})", bold=True))
    for r in recs:
        click.echo(
            f"  [{r['priority'].upper():<13}] {r['recommendation_id']} "
            f"({r['automation_level']}) — {r['title']}"
        )
        click.echo(f"      {r['rationale']}")


# remediate


@app.command("remediate")
@click.option(
    "--remediation-id",
    "-r",
    required=True,
    type=click.Choice(["temperature_scaling", "threshold_optimization"], case_sensitive=False),
    help="Remediation strategy ID to preview or apply.",
)
@click.option(
    "--calibration-dir",
    required=True,
    help="Artifact directory from a non-test calibration/validation evaluation.",
)
@click.option(
    "--split-name",
    default=None,
    help="Non-test split name (e.g. 'calibration' or 'validation').",
)
@click.option(
    "--objective",
    type=click.Choice(["f1", "balanced_accuracy"], case_sensitive=False),
    default="f1",
    show_default=True,
    help="Threshold optimization objective.",
)
@click.option("--preview", is_flag=True, help="Preview proposed remediation without applying.")
@click.option("--approve", is_flag=True, help="Explicitly approve executing the remediation.")
@click.option("--output-dir", "-o", default=None, help="Directory to save remediation.json provenance.")
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["text", "json"], case_sensitive=False),
    default="text",
    show_default=True,
    help="Output format.",
)
def remediate_cmd(
    remediation_id: str,
    calibration_dir: str,
    split_name: str | None,
    objective: str,
    preview: bool,
    approve: bool,
    output_dir: str | None,
    output_format: str,
) -> None:
    """Preview or apply an approved remediation using saved calibration/validation artifacts."""
    import numpy as np

    from trustbench.models.base import ModelAdapter
    from trustbench.remediation import RemediationData, RemediationEngine
    from trustbench.reporting.artifacts import NpEncoder, load_experiment_artifacts

    if not preview and not approve:
        _echo_err("Remediation requires explicit --approve (or use --preview for a dry run).")
        sys.exit(1)

    try:
        artifacts = load_experiment_artifacts(calibration_dir)
    except FileNotFoundError as exc:
        _echo_err(str(exc))
        sys.exit(1)

    preds = artifacts.get("predictions", {})
    labels = np.asarray(preds.get("labels", []))
    sample_ids = np.asarray(preds.get("sample_ids", np.arange(len(labels))))
    raw_logits = preds.get("logits")
    raw_probs = preds.get("probabilities")
    logits = np.asarray(raw_logits) if raw_logits is not None and np.asarray(raw_logits).size > 0 else None
    probs = np.asarray(raw_probs) if raw_probs is not None and np.asarray(raw_probs).size > 0 else None

    if probs is not None and probs.ndim == 2:
        n_classes = int(probs.shape[1])
    elif logits is not None and logits.ndim == 2:
        n_classes = int(logits.shape[1])
    else:
        _echo_err("Calibration artifacts must include 2D logits or probabilities in predictions.npz.")
        sys.exit(1)

    class _ArtifactAdapter(ModelAdapter):
        @property
        def num_classes(self) -> int:
            return n_classes

        @property
        def supports_predict_logits(self) -> bool:
            return logits is not None

        @property
        def supports_predict_proba(self) -> bool:
            return probs is not None or logits is not None

        def predict(self, inputs: Any) -> np.ndarray:
            del inputs
            return np.asarray(preds.get("predictions", []))

        def predict_logits(self, inputs: Any) -> np.ndarray:
            del inputs
            assert logits is not None
            return logits

        def predict_proba(self, inputs: Any) -> np.ndarray:
            del inputs
            assert probs is not None
            return probs

    resolved_split = split_name or (
        "calibration" if remediation_id == "temperature_scaling" else "validation"
    )
    try:
        fit_data = RemediationData(
            split_name=resolved_split,
            logits=logits,
            probabilities=probs,
            labels=labels,
            sample_ids=sample_ids,
        )
    except ValueError as exc:
        _echo_err(str(exc))
        sys.exit(1)

    adapter = _ArtifactAdapter()
    engine = RemediationEngine()
    cfg = {"objective": objective} if remediation_id == "threshold_optimization" else None

    if preview:
        prev = engine.preview(remediation_id, adapter, fit_data, config=cfg)
        prev_dict = prev.to_dict()
        if output_format.lower() == "json":
            click.echo(json.dumps(prev_dict, indent=2, cls=NpEncoder))
        else:
            click.echo(click.style(f"\nRemediation Preview: {prev.remediation_id}", bold=True))
            click.echo(f"  Applicable : {prev.applicable}")
            if prev.skip_reason:
                click.echo(f"  Skip Reason: {prev.skip_reason}")
            for ch in prev.proposed_changes:
                click.echo(f"  - {ch}")
        return

    res = engine.apply(remediation_id, adapter, fit_data, approve=True, config=cfg)
    res_dict = res.to_dict()

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        rem_file = out_path / "remediation.json"
        rem_file.write_text(json.dumps(res_dict, indent=2, cls=NpEncoder), encoding="utf-8")
        _echo_ok(f"Saved remediation provenance to {rem_file}")

    if output_format.lower() == "json":
        click.echo(json.dumps(res_dict, indent=2, cls=NpEncoder))
    else:
        click.echo(click.style(f"\nRemediation Result: {res.remediation_id}", bold=True))
        click.echo(f"  Status    : {res.status.value}")
        click.echo(f"  Parameters: {res.parameters}")
        if res.error:
            _echo_err(res.error)
        elif res.skip_reason:
            _echo_info(res.skip_reason)

    if res.status.value == "failed":
        sys.exit(1)
