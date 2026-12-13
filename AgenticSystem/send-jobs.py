"""Submit each record in a TASKS JSON array as a separate agent job."""

import argparse
import json
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen
from uuid import uuid4


JOBS_URL = "http://127.0.0.1:8765/jobs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Path to tasks.json")
    parser.add_argument("--eval", action="store_true", help="Collect this submission's run and trace logs")
    args = parser.parse_args()
    try:
        tasks = json.loads(args.file.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot read {args.file}: {exc}\n")
    if not isinstance(tasks, list) or not tasks:
        parser.error("Expected a nonempty JSON array of tasks")
    for index, task in enumerate(tasks, 1):
        goal = task.get("goal") if isinstance(task, dict) else None
        if not isinstance(goal, str) or not goal.strip():
            parser.error(f"Record {index} requires a nonempty text goal")

    url = JOBS_URL
    if args.eval:
        eval_id = uuid4().hex
        url = f"{JOBS_URL}/eval/{eval_id}"
        print(f"Eval logs: JOB-RESOURCES/eval/{eval_id}/", flush=True)

    for index, task in enumerate(tasks, 1):
        label = f"[{index}/{len(tasks)}] {task.get('task_id', '(no task_id)')}"
        request = Request(url, data=json.dumps([task]).encode("utf-8"),
                          headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=10) as response:
                receipt = json.load(response)
                if response.status != 202 or not isinstance(receipt, dict):
                    raise ValueError("Invalid agent receipt")
                if type(receipt.get("task_count")) is not int or receipt["task_count"] != 1:
                    raise ValueError("Expected a receipt for one queued task")
                job_id = receipt.get("job_id")
                if not isinstance(job_id, str) or not job_id.strip():
                    raise ValueError("Missing job ID in receipt")
        except (OSError, HTTPException, ValueError) as exc:
            parser.exit(1, f"{label}: submission unconfirmed ({exc}). Stopped after {index - 1} receipts.\n")
        print(f"{label} -> queued job {job_id}", flush=True)
    print(f"Queued {len(tasks)} separate jobs.")


if __name__ == "__main__":
    main()
