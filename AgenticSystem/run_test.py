"""Run the three table-loader benchmark tasks. Place this file beside work.py."""

import work


TASK_IDS = (
    "resource-26-duplicate-header",
    "resource-32-list-tables-mixed",
    "resource-36-data-copy-table",
)


if __name__ == "__main__":
    selected = [dict(task, fresh=True) for task in work.TASKS if task["task_id"] in TASK_IDS]
    if sorted(task["task_id"] for task in selected) != sorted(TASK_IDS):
        raise SystemExit("Expected each of the three table-loader tasks exactly once in work.TASKS.")

    work.TASKS = selected
    raise SystemExit(work.main())
