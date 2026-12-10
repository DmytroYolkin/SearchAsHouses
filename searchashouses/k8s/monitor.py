"""Weekly drift and guardrail-rate check (#79), run by .github/workflows/monitor.yml.

Reads the screenings and guardrail events of the last 7 days from Postgres in the cluster. The
SQL runs inside the postgres pod (`kubectl exec ... psql`, like ingest/export_feedback.py), so
no database password leaves the cluster, and only counts come back. Two signals:

1. Drift: the share of screenings whose best alert is far away (top score < --low-score, or no
   alert at all). When BelBazaar starts sending other kinds of products, or its listing text
   changes, this share moves. It is compared with the 4 weeks before; a change of more than
   --max-shift (0.20 = 20 points) is an alarm. A fixed level cannot be set without real
   BelBazaar traffic, a change against the weeks before calibrates itself.
2. Guardrail rate: the share of last week's screenings that asked llm-guard for a note
   (note_source llm, template or unavailable) and triggered a guardrail other than G1
   cleaning: G2 injection, G4-G6 rejected LLM note, G7 fallback. Over --max-guardrail-rate is
   an alarm (attacks, or an LLM that stopped following the rules).
A signal needs at least --min-screenings screenings in each window; fewer gives "not enough
data", never an alarm.

Output: a short Markdown report (--report file and stdout). In GitHub Actions it also writes
alarm=true|false and title=... to GITHUB_OUTPUT; the workflow then opens an issue. The report
holds counts only (public repo): no listing IDs, no text.

Run from searchashouses/ (cluster running):
  python k8s/monitor.py [--max-guardrail-rate 0 --min-screenings 1]   (forced alarm, for a test)
"""

import argparse
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PSQL = 'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -At -v ON_ERROR_STOP=1 -c "$0"'  # $0 = SQL
NOTE_SOURCES = ("llm", "template", "unavailable")  # llm-guard was asked for a note
CLEANING = "G1"  # G1 only cleans the text: not a warning sign on its own
WEEK_DAYS, REFERENCE_DAYS = 7, 28
TITLE = "[monitoring] Weekly monitor: {} over the threshold"  # monitor.yml looks for it


def build_sql(low_score: float) -> str:
    """One query, one JSON line with all counts. low_score is a float, so it is safe in SQL."""
    low = f"(top_score is null or top_score < {float(low_score):.4f})"
    noted = ", ".join(f"'{s}'" for s in NOTE_SOURCES)
    return f"""with
  week as (select * from screenings
           where created_at >= now() - interval '{WEEK_DAYS} days'),
  reference as (select * from screenings
                where created_at >= now() - interval '{WEEK_DAYS + REFERENCE_DAYS} days'
                  and created_at < now() - interval '{WEEK_DAYS} days'),
  noted as (select id from week where note_source in ({noted})),
  events as (select * from guardrail_events
             where created_at >= now() - interval '{WEEK_DAYS} days')
select json_build_object(
  'screenings', (select count(*) from week),
  'low', (select count(*) from week where {low}),
  'reference_screenings', (select count(*) from reference),
  'reference_low', (select count(*) from reference where {low}),
  'notes', (select count(*) from noted),
  'flagged_notes', (select count(distinct e.screening_id) from events e
                    join noted n on n.id = e.screening_id where e.guardrail <> '{CLEANING}'),
  'events', (select coalesce(json_object_agg(guardrail, n), '{{}}')
             from (select guardrail, count(*) as n from events group by guardrail) g))"""


def query_cluster(context: str, namespace: str, sql: str) -> dict:
    command = ["kubectl", "--context", context, "-n", namespace, "exec", "postgres-0", "--",
               "sh", "-c", PSQL, sql]
    result = subprocess.run(command, capture_output=True, check=True)
    return json.loads(result.stdout.decode("utf-8").strip())


def share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def check(counts: dict, max_shift: float, max_guardrail_rate: float,
          min_screenings: int) -> tuple[list[str], dict]:
    """(alarms, signals) from the counts; an alarm is one sentence, signals are the numbers."""
    alarms = []
    low_share = share(counts["low"], counts["screenings"])
    reference_share = share(counts["reference_low"], counts["reference_screenings"])
    enough_drift = (counts["screenings"] >= min_screenings
                    and counts["reference_screenings"] >= min_screenings)
    shift = low_share - reference_share if enough_drift else None
    if shift is not None and abs(shift) > max_shift:
        alarms.append(f"drift: the share of listings without a close alert moved "
                      f"{shift * 100:+.1f} points ({reference_share:.2f} -> {low_share:.2f}), "
                      f"more than {max_shift * 100:.0f}")
    rate = share(counts["flagged_notes"], counts["notes"])
    if counts["notes"] >= min_screenings and rate is not None and rate > max_guardrail_rate:
        alarms.append(f"guardrails: {counts['flagged_notes']} of {counts['notes']} note "
                      f"screenings ({rate:.2f}) triggered G2-G7, more than "
                      f"{max_guardrail_rate:.2f}")
    signals = {"low_share": low_share, "reference_low_share": reference_share, "shift": shift,
               "guardrail_rate": rate}
    return alarms, signals


def number(value: float | None, digits: int = 2) -> str:
    return "not enough data" if value is None else f"{value:.{digits}f}"


def report(counts: dict, signals: dict, alarms: list[str], settings: dict) -> str:
    """Markdown for the run summary and the issue (ASCII only, counts only)."""
    events = ", ".join(f"{g} {n}" for g, n in sorted(counts["events"].items())) or "none"
    lines = [
        f"## Weekly monitor ({datetime.now(timezone.utc):%Y-%m-%d})", "",
        "| Signal | Value | Threshold |", "|---|---|---|",
        f"| Screenings, last 7 days / 4 weeks before | {counts['screenings']} / "
        f"{counts['reference_screenings']} | at least {settings['min_screenings']} each |",
        f"| Share without a close alert (top score < {settings['low_score']}) | "
        f"{number(signals['low_share'])} (before: {number(signals['reference_low_share'])}) "
        f"| |",
        f"| Drift: change of that share | {number(signals['shift'])} | "
        f"+/- {settings['max_shift']} |",
        f"| Guardrail rate (G2-G7 per note screening) | {number(signals['guardrail_rate'])} "
        f"({counts['flagged_notes']} of {counts['notes']}) | {settings['max_guardrail_rate']} |",
        f"| Guardrail events, last 7 days | {events} | |", ""]
    if alarms:
        lines += ["**Over the threshold:**", *[f"- {a}" for a in alarms], "",
                  "Check the listings of the last week (gateway logs, /model-info "
                  "guardrail_counts). The system keeps flagging for a human; nothing is "
                  "removed automatically."]
    else:
        lines.append("All signals within their thresholds (or not enough data).")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--context", default="k3d-searchashouses")
    parser.add_argument("--namespace", default="searchashouses")  # production (#60)
    parser.add_argument("--low-score", type=float, default=0.45)
    parser.add_argument("--max-shift", type=float, default=0.20)
    parser.add_argument("--max-guardrail-rate", type=float, default=0.20)
    parser.add_argument("--min-screenings", type=int, default=20)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    counts = query_cluster(args.context, args.namespace, build_sql(args.low_score))
    alarms, signals = check(counts, args.max_shift, args.max_guardrail_rate,
                            args.min_screenings)
    text = report(counts, signals, alarms, vars(args))
    print(text)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    if os.environ.get("GITHUB_OUTPUT"):
        kinds = " and ".join(a.split(":")[0] for a in alarms)
        title = TITLE.format(kinds)
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
            out.write(f"alarm={'true' if alarms else 'false'}\ntitle={title}\n")


if __name__ == "__main__":
    main()
