"""Export the officer decisions from Postgres in the cluster to a local pull folder (#67).

Run from searchashouses/ on the laptop (or the self-hosted runner, export-feedback.yml):
  python ingest/export_feedback.py      -> data/raw/officer_feedback/<UTC time>/decisions.jsonl
  python ingest/register.py officer_feedback   -> data asset officer_feedback version N+1

The query runs inside the postgres pod (`kubectl exec ... psql`), so no database password
leaves the cluster. One record per decision, joined with its screening. The officer's free-text
comment is NOT exported (it may hold personal data); only whether there was one. Screenings
never store listing or note text (#55), so the export holds IDs, scores and decisions only.
"""

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]  # searchashouses/
RAW_DIR = PROJECT_DIR / "data" / "raw" / "officer_feedback"
DECISIONS = ("confirmed_match", "not_a_match", "needs_more_info")  # as gateway FeedbackIn
FIELDS = ("decision_id", "decided_at", "decision", "matched_alert_id", "risk_types",
          "has_comment", "screening_id", "listing_id", "screened_at", "verdict", "top_score",
          "verdict_threshold", "top_alerts", "bundle_version", "git_commit")
PSQL = 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -v ON_ERROR_STOP=1 -c "$0"'  # $0 = SQL
SQL = """select row_to_json(t) from (
  select d.id as decision_id, d.created_at as decided_at, d.decision, d.matched_alert_id,
         d.risk_types, coalesce(d.comment, '') <> '' as has_comment,
         s.id as screening_id, s.listing_id, s.created_at as screened_at, s.verdict,
         s.top_score, s.verdict_threshold, s.top_alerts, s.bundle_version, s.git_commit
  from officer_decisions d join screenings s on s.id = d.screening_id
  order by d.id) t"""


def to_records(lines: list[str]) -> list[dict]:
    """psql output (one JSON object per line) -> records with only the allowed fields."""
    records = []
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("decision") not in DECISIONS:
            raise ValueError(f"unknown decision {row.get('decision')!r} "
                             f"(decision {row.get('decision_id')})")
        records.append({field: row.get(field) for field in FIELDS})
    return records


def summary(records: list[dict]) -> dict:
    """Counts for export.json and the data asset tags."""
    counts = {d: sum(r["decision"] == d for r in records) for d in DECISIONS}
    return {"decisions": len(records), **counts,
            "screenings": len({r["screening_id"] for r in records}),
            "last_decision_id": max((r["decision_id"] for r in records), default=0),
            "bundle_versions": sorted({str(r["bundle_version"]) for r in records})}


def query_cluster(context: str, namespace: str) -> list[str]:
    """Run SQL in the postgres pod; its own env vars hold the user and database names."""
    command = ["kubectl", "--context", context, "-n", namespace, "exec", "postgres-0", "--",
               "sh", "-c", PSQL, SQL]
    result = subprocess.run(command, capture_output=True, check=True)
    return result.stdout.decode("utf-8").splitlines()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--context", default="k3d-searchashouses")
    parser.add_argument("--namespace", default="searchashouses")  # production (#60)
    args = parser.parse_args()

    records = to_records(query_cluster(args.context, args.namespace))
    if not records:
        raise SystemExit("no officer decisions in the database: nothing exported")
    now = datetime.now(timezone.utc)
    folder = RAW_DIR / now.strftime("%Y-%m-%dT%H%M")  # ISO names sort by time (register.py)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "decisions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    info = {"exported_at": now.isoformat(timespec="seconds"), "namespace": args.namespace,
            **summary(records)}
    (folder / "export.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{folder}: {json.dumps(info)}")


if __name__ == "__main__":
    main()
