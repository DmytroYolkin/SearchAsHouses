# ingest

Scripts that pull source data and register it as versioned Azure ML data assets: `safetygate.py` (#13, #14), `abo.py` (#15, #16) and the officer-feedback export (#67). GitHub Actions runs them every Friday (`ingest.yml`, #65). Commands run from `searchashouses/`.

## safetygate.py
Pulls Safety Gate alerts from the official weekly report XML (CC0, see the data credits in `../README.md`). Standard library only.

Run: `python ingest/safetygate.py --since 2024-01-01`

1. Downloads the list of all weekly reports, then every report published on or after `--since` (one XML file per week, about 80-110 alerts).
2. Saves everything under `data/raw/safetygate/<pull date>/` (git-ignored):
   - `list.xml`: the report list as downloaded
   - `reports/<ref>.xml`: every weekly report as downloaded
   - `alerts.jsonl`: one flat record per alert (alert_id, publication_date, category, product, brand, name, model, batch, barcode, risk_types, danger, measures, description, notifying_country, country_of_origin, user_type, risk_level, pictures, report, ...)

A second run on the same day reuses the reports already downloaded. Test: `pytest tests/ingest/test_safetygate.py`.

Weekly update (#65): `python ingest/safetygate.py --since <date> --base <alerts.jsonl of the newest version>` keeps every base alert and adds the alerts whose ID is new, so each data asset version is a full snapshot (training needs one version only). `pull.json` in the pull folder holds `since`, `weekly_reports`, `pulled_alerts`, `base_alerts` and `new_alerts`.

## register.py
Uploads one local pull to its datastore and registers it as the next version of a data asset (type `uri_folder`), tagged with the pull date, counts, source and licence. A pull that is already registered is skipped. Uploads use the datastore's short-lived SAS token, 4 MB blocks and 8 files at a time.

| Source (argument) | Data asset | Datastore / folder | Files uploaded |
|---|---|---|---|
| `safetygate` (default) | `safetygate_alerts` | `alerts` / `safetygate/<pull date>/` | `alerts.jsonl`, `list.xml`, `reports/*.xml`, `pull.json` |
| `abo_listings` | `abo_listings` | `listings` / `abo/<pull date>/` | `listings.jsonl` |
| `abo_photos` | `abo_photos` | `images` / `abo/<pull date>/` | `photo_subset.csv`, `images/**/*.jpg` |
| `officer_feedback` | `officer_feedback` | `listings` / `officer_feedback/<UTC time>/` | `decisions.jsonl`, `export.json` |
| `handwritten_test` (#35) | `handwritten_test` | `listings` / `handwritten/<date>-<hash>/` | `nl.jsonl`, `fr.jsonl`, `README.md` from `data/samples/handwritten/` |

Needs `az login`, the filled `.env` and `pip install -r azureml/setup/requirements.txt`.

Run: `python ingest/register.py [safetygate|abo_listings|abo_photos|officer_feedback|handwritten_test] [--pull-date YYYY-MM-DD]` (default: the newest pull)
Check: `az ml data show -n <data asset> --version 1`. Test: `pytest tests/ingest/test_register.py`.

`handwritten_test` has no pull step: the files in git are copied with LF line endings into a folder named after the day and the first 8 characters of their content hash, and registration is skipped when the newest version has the same `content_sha` tag.

A weekly Safety Gate pull with `new_alerts` 0 in `pull.json` is not registered ("no new alerts"); otherwise the version gets the extra tag `new_alerts`. `python ingest/register.py --fetch-base FILE` downloads `alerts.jsonl` of the newest `safetygate_alerts` version and prints `since=<its last alert date>`.

## The Friday run (`.github/workflows/ingest.yml`, #65)
Fridays 18:00 UTC and by hand (Actions > Ingest > Run workflow), on a GitHub-hosted runner with the OIDC login (#1, environment `azure-ml`, main only):
1. `register.py --fetch-base ../base/alerts.jsonl` -> the newest version and `since`.
2. `safetygate.py --since $SINCE --base ../base/alerts.jsonl` -> the snapshot + `pull.json`.
3. `register.py safetygate` -> version N+1, or "no new alerts" and nothing registered.
The run summary shows the base version, `pull.json` and the result. Training keeps the version pinned in `train_pipeline.yml` until it is changed; new alerts reach the served index through the refresh-index CronJob (#66).

## abo.py
Downloads and parses the Amazon Berkeley Objects listings (CC BY 4.0, see the data credits in `../README.md`) and picks a reproducible photo subset. Standard library only; reuses `download()` from `safetygate.py`.

Run: `python ingest/abo.py` (options: `--photos 5000`, `--seed 42`, `--download-photos`)

1. Downloads the 16 listing files (`listings_<0-f>.json.gz`) and `images.csv.gz` from the public ABO bucket (about 95 MB) into `data/raw/abo/<pull date>/raw/`.
2. Writes `data/raw/abo/<pull date>/listings.jsonl`: one flat record per listing (item_id, language, title, titles per language, brand, model_name, model_number, category, category_path, color, description, main_image_id, country, domain_name). Language: English first, then Dutch, then French, else the first one.
3. Writes `photo_subset.csv` (item_id, image_id, path): `--photos` random main photos with a fixed `--seed`, one per product, small images only.
4. With `--download-photos`: downloads those photos (8 at a time, skipping files already there) into `data/raw/abo/<pull date>/images/`.

Test: `pytest tests/ingest/test_abo.py`.

## export_feedback.py (#67)
Officer decisions (POST /feedback, #56) -> data asset `officer_feedback`, so the next training run can report them.
1. `python ingest/export_feedback.py [--namespace searchashouses]` runs one SQL query inside the postgres pod (`kubectl exec postgres-0 -- psql`, the pod's own user; no password leaves the cluster) and writes `data/raw/officer_feedback/<UTC time>/decisions.jsonl` + `export.json` (counts).
2. `python ingest/register.py officer_feedback` uploads them to the `listings` datastore (`officer_feedback/<UTC time>/`) as the next version; skipped when the newest version already has the same last decision.

One record per decision: decision_id, decided_at, decision, matched_alert_id, risk_types, has_comment, screening_id, listing_id, screened_at, verdict, top_score, verdict_threshold, top_alerts, bundle_version, git_commit. Not exported: the officer's comment (free text, may hold personal data). Screenings never store listing text (#55), so the decisions cannot become training pairs yet; evaluate reports them as `feedback_*` metrics (officer precision of possible matches, missed matches).
On GitHub: Actions > Export officer feedback (`export-feedback.yml`, self-hosted runner, workflow_dispatch only). Tests: `pytest tests/ingest/test_export_feedback.py`.
