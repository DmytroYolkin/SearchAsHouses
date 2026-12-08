"""Checks of .github/workflows/train.yml (#128): long runs must renew the Azure login."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]  # repo root
WORKFLOW_FILE = ROOT / ".github" / "workflows" / "train.yml"
WORKFLOW = yaml.safe_load(WORKFLOW_FILE.read_text(encoding="utf-8"))
STEPS = {step.get("name", step.get("uses")): step for step in WORKFLOW["jobs"]["train"]["steps"]}
RELOGIN = ".github/scripts/azure_relogin.sh"


def test_the_wait_loop_renews_the_login():
    # The OIDC login expires after about 1 hour; a full training run takes about 1.5 hours.
    script = STEPS["Wait for the pipeline"]["run"]
    assert RELOGIN in script
    assert "1800" in script  # every 30 minutes, well before the 1-hour expiry


def test_steps_after_the_wait_log_in_again_first():
    for name in ("Metrics table in the run summary",
                 "Cancel the Azure job if this run was cancelled"):
        assert STEPS[name]["run"].lstrip().startswith(f"bash {RELOGIN}"), name


def test_the_relogin_script_uses_a_fresh_federated_token():
    script = (ROOT / RELOGIN).read_text(encoding="utf-8")
    assert "ACTIONS_ID_TOKEN_REQUEST_URL" in script and "api://AzureADTokenExchange" in script
    assert "--federated-token" in script and "::add-mask::" in script


def test_a_failed_status_check_logs_in_again_and_retries():
    # #167: the GitHub OIDC token is valid for 5 minutes only. When the Azure CLI needs a new
    # access token later, the stored token has expired and `az ml job show` fails: the loop
    # must log in with a fresh token and try again instead of ending the job.
    script = STEPS["Wait for the pipeline"]["run"]
    assert "if ! status=$(az ml job show" in script
    retry = script.split("if ! status=$(az ml job show", 1)[1]
    assert retry.index(RELOGIN) < retry.index("az ml job show")


def test_evaluate_gets_the_production_bundle():
    # #59: the bundle tagged stage=production goes to evaluate, as a short datastore path.
    assert "tags.stage=='production'" in STEPS["Find the production bundle"]["run"]
    assert "${path#*/datastores/}" in STEPS["Find the production bundle"]["run"]
    assert "jobs.evaluate.inputs.production.path" in STEPS["Submit the training pipeline"]["run"]


def test_deploy_starts_only_with_the_deploy_flag():
    step = STEPS["Start the deploy if the deploy flag is true"]
    assert '"$DEPLOY_FLAG" = "1"' in step["run"] and "gh workflow run deploy.yml" in step["run"]
    assert "Deploy skipped" in step["run"]
    assert WORKFLOW["permissions"]["actions"] == "write"
    assert "DEPLOY_FLAG=" in STEPS["Metrics table in the run summary"]["run"]


def test_evaluate_gets_the_newest_officer_feedback():
    # #67: the newest officer_feedback version goes to evaluate like the production bundle.
    find = STEPS["Find the production bundle"]["run"]
    assert "az ml data list -n officer_feedback" in find and "FEEDBACK=" in find
    submit = STEPS["Submit the training pipeline"]["run"]
    assert "jobs.evaluate.inputs.feedback.path=azureml:officer_feedback:$FEEDBACK" in submit
    assert "feedback_officer_precision" in STEPS["Metrics table in the run summary"]["run"]
