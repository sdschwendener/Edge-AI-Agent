# AgenticSystem

Run commands from this directory, which contains both `AgenticSystem/` and
`AGENT-WORKSPACE/`. The agent resolves its workspace relative to the current
working directory. Keep `work.py` beside `agent.py` so benchmark jobs can import
the scorer.

## Set up on Linux

Use Python 3.12. Create a virtual environment and run the offline tests.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s AgenticSystem
python AgenticSystem/work_holdout.py --check
```

For local inference, install `llama-cpp-python[server]` with the backend
appropriate for your hardware. The default launcher expects two local files
in `AgenticSystem/models/`.

| Model file | API alias | Port |
| --- | --- | --- |
| `Qwen35-4BQ5.gguf` | `qwen3.5-4b` | 1234 |
| `Qwen35-9BQ6.gguf` | `qwen3.5-9b` | 1235 |

Set your filenames and GPU layer counts in `AgenticSystem/run-server.py`.
Both defaults request full GPU offload. If you change a port or model alias,
update the corresponding settings in `AgenticSystem/config/runtime.py`.
You can also use existing compatible model endpoints.

## Start the services

Start each process in a separate terminal with the environment active. For
the bundled launcher, wait for both models to be ready before starting the
agent. The loader is needed for natural-language requests and attachments.

```bash
python AgenticSystem/run-server.py
python AgenticSystem/agent.py
python AgenticSystem/job-loader.py serve
```

The agent listens on `127.0.0.1:8765` and the loader on `127.0.0.1:8766`.
Try the included sample from another terminal.

```bash
python AgenticSystem/job-loader.py submit "Sum the units in stock.csv and save a CSV with column total." --file stock.csv
python AgenticSystem/job-loader.py status REQUEST_ID
```

Replace `REQUEST_ID` with the identifier from the submission receipt.
The sample result should contain a column named `total` and one value, `10`.

## Benchmarks

Run one benchmark at a time with the loader idle so the agent has exclusive
use of the models. The standard suite has 200 tasks and 53 input folders.

| Command | Purpose |
| --- | --- |
| `python AgenticSystem/run_test.py` | Submit three focused table tests to the agent. |
| `python AgenticSystem/work.py` | Submit one 200-task job for the standard score, including shared-cache checks. |
| `python AgenticSystem/send-jobs.py tasks.json --eval` | Submit 200 individual jobs and collect combined run and trace logs. |
| `python AgenticSystem/work_holdout.py --check` | Validate the separate 200-task holdout and its input hashes offline. |
| `python AgenticSystem/work_holdout.py` | Run the holdout directly against the models with isolated outputs under `AgenticSystem/holdout_runs/`. |

The sender exits after receiving queue receipts. The agent processes jobs in
order. Four standard workflow checks require a previous task in the same job
to populate the answer cache. Use the single-job command to measure those checks.

## Workspace

Paths below are relative to `AGENT-WORKSPACE/`.

| Path | Contents |
| --- | --- |
| `JOB-INPUTS/<task_id>/` | Standard benchmark fixtures, including nested paths and intentionally invalid input cases. |
| `JOB-INPUTS/<request_id>/` | Uploaded files staged by the request loader. |
| `JOB-PRODUCTS/<task_id>/<run_id>/` | Published CSV, Markdown and text files. |
| `JOB-RESOURCES/<job_id>/` | Per-job `run.jsonl` and `trace.jsonl`. |
| `JOB-RESOURCES/eval/<eval_id>/` | Combined `eval_run.jsonl` and `eval_trace.jsonl` for one eval submission. |
| `jobs.jsonl` | Job transitions, task counts and the path to the answer file. |
| `requests.jsonl` | Local loader history including request text. Protect this file like the inputs. |
| `JOB-RESOURCES/<job_id>/answers.json` | Ordered task results, warnings, source references and artifact paths. |

A batch is `complete` when all tasks succeed, `failed` for a batch exception or all errors,
and `partial` otherwise, including insufficient evidence. Batch exceptions may prevent export.
Run one agent and one loader per workspace. Restarting the agent marks unfinished jobs failed.
After a one-hour wait (`P.job_timeout`), the loader pauses with `handoff_unknown`.
Check the agent and journal before restarting the loader. It resumes monitoring known job IDs
without resubmitting work. Requests interrupted before dispatch require resubmission.
For missing receipts, verify that the original job is no longer running before retrying.

Use trusted inputs only. The Linux child process limits memory and output file sizes,
but generated Python still runs with the agent user's permissions.

The planning documents under `docs/planning/` predate the workspace rename
and describe some proposed features. Use the paths above for this version.

## First Git commit

Run these commands from the directory containing this README. Review the
staged file list before committing.

```bash
git init -b main
git add .
git status --short
git commit -m "Import AgenticSystem and benchmark suites"
```

The ignore rules cover local models, generated logs, caches, request uploads,
products and virtual environments. The benchmark task files include answer keys.
