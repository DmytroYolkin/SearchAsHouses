# azureml/schedules

Azure ML schedules. `monthly_retrain.yml` (#78) makes Azure ML start the training pipeline (`../pipelines/train_pipeline.yml`) on the 1st of every month at 03:00 UTC, without GitHub. Every run spends credit: about $0.50 with a new alerts version, little when nothing changed (unchanged steps are reused).

`create_schedule.sh` creates or updates the schedule:
- It finds the newest `safetygate_alerts` version (ingest.yml registers one every Friday) and the current git commit, and passes both as inputs. The bundle is then tagged with real versions; `git_commit` stays `unknown` without the script, and `register_bundle` refuses that.
- It refuses uncommitted changes in `azureml/` and a commit that is not on GitHub. The schedule stores a snapshot of the code, so the commit tag must match it.
- Run it again after a new alerts version or a code change. Otherwise the monthly run keeps the versions it was created with.

Commands (repo root, after `az login`; az defaults for group + workspace):
- Create or update: `bash searchashouses/azureml/schedules/create_schedule.sh`
- Check: `az ml schedule show -n monthly-retrain`
- **After the hand-in:** `az ml schedule disable -n monthly-retrain` (or `az ml schedule delete -n monthly-retrain`).

Limits:
- A scheduled run gets no production bundle and no officer feedback input; train.yml adds those with `--set` on the step (#59, #67). Its deploy flag therefore compares with no production bundle.
- Nothing deploys automatically: a scheduled bundle goes through deploy.yml (staging -> approval -> production) by hand.
