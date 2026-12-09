"""Unit and CLI integration tests for Phase 7: CLI and Reporting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from click.testing import CliRunner

from trustbench.cli.main import app
from trustbench.core.evaluator import evaluate
from trustbench.datasets.memory import InMemoryDatasetAdapter
from trustbench.diagnosis import DiagnosisEngine
from trustbench.models.base import ModelAdapter
from trustbench.recommendations import RecommendationContext, RecommendationEngine
from trustbench.remediation import (
    RemediationData,
    RemediationEngine,
    compare_evaluation_results,
)
from trustbench.reporting.html_report import generate_html_report
from trustbench.reporting.result_io import save_result
from trustbench.reporting.schema import build_report_dict, generate_json_report


class _LogitsModel(ModelAdapter):
    def __init__(self, logits: np.ndarray) -> None:
        self._logits = np.array(logits, dtype=float, copy=True)

    @property
    def num_classes(self) -> int:
        return int(self._logits.shape[1])

    @property
    def supports_predict_logits(self) -> bool:
        return True

    @property
    def supports_predict_proba(self) -> bool:
        return True

    def predict(self, inputs: Any) -> np.ndarray:
        idx = np.asarray(inputs, dtype=int)
        return np.argmax(self._logits[idx], axis=1)

    def predict_logits(self, inputs: Any) -> np.ndarray:
        idx = np.asarray(inputs, dtype=int)
        return self._logits[idx]

    def predict_proba(self, inputs: Any) -> np.ndarray:
        logits = self.predict_logits(inputs)
        exp = np.exp(logits - np.max(logits, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)


def _create_saved_runs(tmp_path: Path):
    rng = np.random.default_rng(42)
    n = 120
    labels = np.array([i % 2 for i in range(n)], dtype=int)
    logits = np.zeros((n, 2), dtype=float)
    for i, y in enumerate(labels):
        correct = rng.random() < 0.80
        pred = y if correct else (1 - y)
        logits[i, pred] = 3.2
        logits[i, 1 - pred] = -3.2

    model = _LogitsModel(logits)
    cal_ds = InMemoryDatasetAdapter(
        np.arange(n),
        labels,
        sample_ids=np.array([f"cal_{i}" for i in range(n)]),
    )
    test_ds = InMemoryDatasetAdapter(
        np.arange(n),
        labels,
        sample_ids=np.array([f"test_{i}" for i in range(n)]),
    )

    cal_dir = tmp_path / "cal_run"
    test_before_dir = tmp_path / "test_before"
    test_after_dir = tmp_path / "test_after"

    cal_eval = evaluate(model, cal_ds, metrics=("classification", "calibration", "uncertainty"))
    save_result(cal_eval, cal_dir, experiment_name="cal_run", generate_html=False)

    orig_eval = evaluate(model, test_ds, metrics=("classification", "calibration", "uncertainty"))
    save_result(orig_eval, test_before_dir, experiment_name="test_before", generate_html=False)

    fit_data = RemediationData(split_name="calibration", dataset=cal_ds)
    rem = RemediationEngine().apply("temperature_scaling", model, fit_data, approve=True)
    assert rem.remediated_model is not None

    mod_eval = evaluate(
        rem.remediated_model, test_ds, metrics=("classification", "calibration", "uncertainty")
    )
    save_result(mod_eval, test_after_dir, experiment_name="test_after", generate_html=False)

    return cal_dir, test_before_dir, test_after_dir, orig_eval, mod_eval, rem, fit_data


def test_cli_diagnose_recommend_remediate_compare(tmp_path: Path) -> None:
    cal_dir, before_dir, after_dir, *_ = _create_saved_runs(tmp_path)
    runner = CliRunner()

    # 1. trustbench diagnose (JSON + saved output)
    diag_json_path = tmp_path / "diagnosis.json"
    res_diag = runner.invoke(
        app,
        ["diagnose", str(before_dir), "--format", "json", "--output", str(diag_json_path)],
    )
    assert res_diag.exit_code == 0, res_diag.output
    assert diag_json_path.is_file()
    diag_payload = json.loads(diag_json_path.read_text(encoding="utf-8"))
    assert diag_payload["summary"]["total_issues"] >= 1

    # Markdown output + disable rule
    res_diag_md = runner.invoke(
        app,
        ["diagnose", str(before_dir), "--format", "markdown", "--disable-rule", "calibration_diagnosis"],
    )
    assert res_diag_md.exit_code == 0
    assert "# TrustBench Diagnosis Report" in res_diag_md.output

    # 2. trustbench recommend from diagnosis.json AND from run_dir
    rec_out = tmp_path / "recommendations.json"
    res_rec = runner.invoke(
        app,
        [
            "recommend",
            str(diag_json_path),
            "--has-calibration-split",
            "--has-logits",
            "--format",
            "json",
            "--output",
            str(rec_out),
        ],
    )
    assert res_rec.exit_code == 0, res_rec.output
    assert rec_out.is_file()
    rec_payload = json.loads(rec_out.read_text(encoding="utf-8"))
    rec_ids = {r["recommendation_id"] for r in rec_payload["recommendations"]}
    assert "temperature_scaling" in rec_ids

    res_rec_dir = runner.invoke(app, ["recommend", str(before_dir), "--format", "markdown"])
    assert res_rec_dir.exit_code == 0
    assert "# TrustBench Recommendations" in res_rec_dir.output

    # 3. trustbench remediate: reject missing --approve/--preview, reject test split, preview, approve
    res_no_flag = runner.invoke(
        app,
        ["remediate", "-r", "temperature_scaling", "--calibration-dir", str(cal_dir)],
    )
    assert res_no_flag.exit_code != 0
    assert "--approve" in res_no_flag.output

    res_test_split = runner.invoke(
        app,
        [
            "remediate",
            "-r",
            "temperature_scaling",
            "--calibration-dir",
            str(cal_dir),
            "--split-name",
            "test",
            "--approve",
        ],
    )
    assert res_test_split.exit_code != 0

    res_preview = runner.invoke(
        app,
        [
            "remediate",
            "-r",
            "temperature_scaling",
            "--calibration-dir",
            str(cal_dir),
            "--preview",
            "--format",
            "json",
        ],
    )
    assert res_preview.exit_code == 0
    assert json.loads(res_preview.output)["applicable"] is True

    rem_out_dir = tmp_path / "remediation_artifacts"
    res_apply = runner.invoke(
        app,
        [
            "remediate",
            "-r",
            "temperature_scaling",
            "--calibration-dir",
            str(cal_dir),
            "--approve",
            "--output-dir",
            str(rem_out_dir),
            "--format",
            "json",
        ],
    )
    assert res_apply.exit_code == 0, res_apply.output
    rem_json = rem_out_dir / "remediation.json"
    assert rem_json.is_file()
    assert json.loads(rem_json.read_text(encoding="utf-8"))["status"] == "success"

    # 4. trustbench compare: backward-compatible text mode + structured JSON/Markdown/HTML output
    res_cmp_compat = runner.invoke(app, ["compare", str(before_dir), str(after_dir)])
    assert res_cmp_compat.exit_code == 0
    assert "accuracy" in res_cmp_compat.output

    cmp_out_dir = tmp_path / "comparison_out"
    res_cmp_struct = runner.invoke(
        app,
        [
            "compare",
            str(before_dir),
            str(after_dir),
            "--remediation-json",
            str(rem_json),
            "--require-improvement",
            "ece",
            "--no-regression",
            "accuracy",
            "--output-dir",
            str(cmp_out_dir),
            "--format",
            "markdown",
        ],
    )
    assert res_cmp_struct.exit_code == 0, res_cmp_struct.output
    assert "# TrustBench Before/After Comparison Report" in res_cmp_struct.output
    assert (cmp_out_dir / "comparison_report.json").is_file()
    assert (cmp_out_dir / "comparison_report.md").is_file()
    assert (cmp_out_dir / "comparison.html").is_file()


def test_json_and_html_reports_include_diagnosis_recommendation_comparison(tmp_path: Path) -> None:
    _, _, _, orig_eval, mod_eval, rem, fit_data = _create_saved_runs(tmp_path)

    diag = DiagnosisEngine().diagnose(orig_eval)
    recs = RecommendationEngine().recommend(
        diag,
        context=RecommendationContext(has_calibration_split=True, has_logits=True),
    )
    comp = compare_evaluation_results(
        orig_eval,
        mod_eval,
        remediation_result=rem,
        fitting_data=fit_data,
        evaluation_split_name="test",
    )

    report_dict = build_report_dict(
        mod_eval,
        experiment_name="phase7_report_test",
        diagnosis=diag,
        recommendations=recs,
        remediation=rem,
        comparison=comp,
    )
    assert "diagnosis" in report_dict
    assert "recommendations" in report_dict
    assert "remediation" in report_dict
    assert "comparison" in report_dict

    json_path = generate_json_report(
        mod_eval,
        tmp_path / "rep_out",
        diagnosis=diag,
        recommendations=recs,
        remediation=rem,
        comparison=comp,
    )
    assert json_path.is_file()

    html_path = generate_html_report(
        mod_eval,
        tmp_path / "rep_out",
        experiment_name="phase7_report_test",
        diagnosis=diag,
        recommendations=recs,
        remediation=rem,
        comparison=comp,
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert "Diagnosis" in html_text
    assert "Recommendations" in html_text
    assert "Remediation Summary" in html_text
    assert "Before/After Comparison" in html_text
