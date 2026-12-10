"""Trigger rules for the self-hosted runner on the laptop (#57).

The repo is public. A job on the self-hosted runner runs on the laptop next to the k3d cluster,
so it must never be started by a pull request: a fork could change the workflow and run its own
code there. Every workflow with a self-hosted job may only use push, workflow_dispatch and
schedule; no workflow may use pull_request_target (it runs fork code with the repo's secrets).
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]  # repo root
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))
SAFE_TRIGGERS = {"push", "workflow_dispatch", "schedule"}


def triggers(workflow: dict) -> set[str]:
    """The event names of a workflow (YAML 1.1 reads the key `on` as True)."""
    on = workflow.get("on", workflow.get(True))
    if isinstance(on, str):
        return {on}
    return set(on or [])


def self_hosted(job: dict) -> bool:
    runs_on = job.get("runs-on", [])
    labels = [runs_on] if isinstance(runs_on, str) else list(runs_on)
    return "self-hosted" in labels


def load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_self_hosted_jobs_only_run_on_safe_triggers():
    found = 0
    for path in WORKFLOWS:
        workflow = load(path)
        if any(self_hosted(job) for job in workflow["jobs"].values()):
            found += 1
            assert triggers(workflow) <= SAFE_TRIGGERS, f"{path.name}: {triggers(workflow)}"
    assert found >= 1  # runner-check.yml at least


def test_no_workflow_uses_pull_request_target():
    for path in WORKFLOWS:
        assert "pull_request_target" not in triggers(load(path)), path.name


def test_the_runner_check_needs_the_k8s_label_and_checks_out_no_code():
    job = load(ROOT / ".github" / "workflows" / "runner-check.yml")["jobs"]["kubectl"]
    assert job["runs-on"] == ["self-hosted", "k8s"]
    assert not any("checkout" in step.get("uses", "") for step in job["steps"])
    assert any("get nodes" in step.get("run", "") for step in job["steps"])


def test_the_rules_catch_a_pull_request_trigger():
    bad = {True: {"pull_request": None, "push": None},
           "jobs": {"x": {"runs-on": ["self-hosted", "k8s"]}}}
    assert self_hosted(bad["jobs"]["x"]) and not triggers(bad) <= SAFE_TRIGGERS


def test_self_hosted_jobs_do_not_install_python():
    # #176: actions/setup-python on the laptop runner (a normal Windows user) tried to install
    # Python 3.11 and removed the registry entries of the laptop's own Python 3.11 first (run
    # 48179211762). Self-hosted jobs make a venv from the installed Python instead.
    found = 0
    for path in WORKFLOWS:
        for name, job in load(path)["jobs"].items():
            if not self_hosted(job):
                continue
            uses = [step.get("uses", "") for step in job.get("steps", [])]
            where = f"{path.name}:{name}"
            assert not any(u.startswith("actions/setup-python") for u in uses), where
            runs = " ".join(step.get("run", "") for step in job.get("steps", []))
            if "python " in runs:  # a job that runs Python makes its own venv
                assert "py -3.11 -m venv" in runs and "GITHUB_PATH" in runs, where
                found += 1
    assert found >= 2  # deploy.yml staging, export-feedback.yml


def test_self_hosted_jobs_log_in_to_ghcr_without_a_powershell_pipe():
    # #179: Windows PowerShell 5.1 can put a byte order mark in front of piped text, so
    # `$env:TOKEN | docker login --password-stdin` sent a wrong password (denied, run
    # 48276911038). docker/login-action passes the token without a shell.
    found = 0
    for path in WORKFLOWS:
        for name, job in load(path)["jobs"].items():
            if not self_hosted(job):
                continue
            steps = job.get("steps", [])
            assert not any("docker login" in step.get("run", "") for step in steps), name
            logins = [s for s in steps if s.get("uses", "").startswith("docker/login-action")]
            found += len(logins)
            for step in logins:
                assert step["with"]["registry"] == "ghcr.io"
                assert step["with"]["password"] == "${{ secrets.GITHUB_TOKEN }}"
    assert found >= 1  # deploy.yml staging pushes the models image
