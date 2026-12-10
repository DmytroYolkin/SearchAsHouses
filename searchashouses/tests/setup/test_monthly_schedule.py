"""Monthly retrain schedule (#78): the YAML loads with the Azure ML SDK (no Azure calls)."""

from pathlib import Path

import pytest

pytest.importorskip("azure.ai.ml")  # skip where the setup requirements are not installed
from azure.ai.ml.entities._load_functions import load_schedule  # noqa: E402

SCHEDULES = Path(__file__).resolve().parents[2] / "azureml" / "schedules"
SPEC = SCHEDULES / "monthly_retrain.yml"


def test_the_schedule_runs_the_training_pipeline_once_a_month():
    schedule = load_schedule(SPEC)
    assert schedule.name == "monthly-retrain"
    trigger = schedule.trigger
    assert trigger.frequency == "month" and trigger.interval == 1
    assert trigger.schedule.month_days == [1] and trigger.time_zone == "UTC"
    job = schedule.create_job
    assert type(job).__name__ == "PipelineJob" and "register" in job.jobs
    # without create_schedule.sh the commit stays "unknown" and register_bundle refuses it
    assert job.inputs["git_commit"]._data == "unknown"


def test_the_script_overrides_like_this_give_the_newest_alerts_and_the_commit():
    """The same overrides as create_schedule.sh passes with --set."""
    schedule = load_schedule(SPEC, params_override=[
        {"create_job.inputs.git_commit": "1a2830865b789429544545c855cc54863f393efd"},
        {"create_job.inputs.alerts.path": "azureml:safetygate_alerts:3"},
        {"create_job.inputs.alerts_version": "3"}])
    inputs = schedule.create_job.inputs
    assert inputs["alerts"]._data.path.endswith("safetygate_alerts:3")
    assert inputs["alerts_version"]._data == "3"
    assert inputs["git_commit"]._data.startswith("1a28308")
    assert inputs["listings_version"]._data == "1"  # the rest stays as in train_pipeline.yml


def test_the_script_sets_exactly_these_inputs_and_checks_the_checkout():
    script = (SCHEDULES / "create_schedule.sh").read_text(encoding="utf-8")
    for key in ("create_job.inputs.git_commit=", "create_job.inputs.alerts.path=",
                "create_job.inputs.alerts_version="):
        assert key in script
    assert "git status --porcelain" in script and "git branch -r --contains" in script
    assert "set -euo pipefail" in script
