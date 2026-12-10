"""Weekly monitor (#79): the alarm rules of k8s/monitor.py and the safety of monitor.yml."""

import importlib.util
import re
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[2]  # searchashouses/
spec = importlib.util.spec_from_file_location("monitor", PROJECT / "k8s" / "monitor.py")
monitor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(monitor)
WORKFLOW = PROJECT.parent / ".github" / "workflows" / "monitor.yml"

COUNTS = {"screenings": 100, "low": 30, "reference_screenings": 400, "reference_low": 120,
          "notes": 50, "flagged_notes": 2, "events": {"G1": 7, "G2": 1, "G6": 1}}
DEFAULTS = {"max_shift": 0.20, "max_guardrail_rate": 0.20, "min_screenings": 20}


def test_a_normal_week_gives_no_alarm():
    alarms, signals = monitor.check(COUNTS, **DEFAULTS)
    assert alarms == [] and round(signals["shift"], 2) == 0.0
    assert signals["guardrail_rate"] == 0.04


def test_a_jump_in_far_listings_is_drift():
    alarms, signals = monitor.check({**COUNTS, "low": 60}, **DEFAULTS)  # 0.30 -> 0.60
    assert len(alarms) == 1 and alarms[0].startswith("drift")
    assert round(signals["shift"], 2) == 0.30


def test_many_guardrail_triggers_give_an_alarm():
    alarms, _ = monitor.check({**COUNTS, "flagged_notes": 15}, **DEFAULTS)  # 0.30 > 0.20
    assert len(alarms) == 1 and alarms[0].startswith("guardrails: 15 of 50")


def test_too_few_screenings_is_never_an_alarm():
    few = {**COUNTS, "screenings": 5, "low": 5, "notes": 5, "flagged_notes": 5}
    alarms, signals = monitor.check(few, **DEFAULTS)
    assert alarms == [] and signals["shift"] is None
    assert "not enough data" in monitor.report(few, signals, alarms, {
        **DEFAULTS, "low_score": 0.45})


def test_a_forced_low_threshold_gives_an_alarm():
    """The acceptance run: --max-guardrail-rate 0 --min-screenings 1 on the real database."""
    alarms, _ = monitor.check(COUNTS, max_shift=0.20, max_guardrail_rate=0.0, min_screenings=1)
    assert alarms and alarms[0].startswith("guardrails")


def test_the_report_holds_counts_only():
    alarms, signals = monitor.check({**COUNTS, "flagged_notes": 15}, **DEFAULTS)
    text = monitor.report(COUNTS, signals, alarms, {**DEFAULTS, "low_score": 0.45})
    assert "G1 7, G2 1, G6 1" in text and "Over the threshold" in text
    assert text.isascii() and "BB-" not in text  # no listing IDs


def test_the_sql_only_takes_a_number():
    sql = monitor.build_sql(0.45)
    assert "top_score < 0.4500" in sql and "interval '7 days'" in sql
    assert "guardrail <> 'G1'" in sql


def test_the_workflow_is_weekly_on_the_laptop_and_safe():
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    on = workflow.get("on", workflow.get(True))
    assert set(on) == {"schedule", "workflow_dispatch"}  # never a pull request (#57)
    job = workflow["jobs"]["check"]
    assert job["runs-on"] == ["self-hosted", "k8s"]
    assert workflow["permissions"] == {"contents": "read", "issues": "write"}
    scripts = " ".join(step.get("run", "") for step in job["steps"])
    assert not re.search(r"\$\{\{\s*(inputs|github\.event)", scripts)  # inputs only via env
    assert "--label area:monitoring" in scripts
    assert "startswith(env.TITLE_PREFIX)" in scripts  # an exact title, not a word search
    prefix = job["steps"][-1]["env"]["TITLE_PREFIX"]
    assert monitor.TITLE.format("drift").startswith(prefix)  # the issue monitor.py names
    assert not any("setup-python" in step.get("uses", "") for step in job["steps"])  # #176
