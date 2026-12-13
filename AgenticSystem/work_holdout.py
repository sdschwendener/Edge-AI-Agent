
import argparse, json, re
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "holdout_200"
INPUTS = DATA / "inputs"
COUNTS = {"logic": 36, "compute": 52, "resource": 44, "publish": 28, "workflow": 20, "web": 20}
TASKS = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))


def validate():
    """Check the frozen questions, reference keys, and task-scoped files without model calls."""
    expected_files = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    actual_files = {path.relative_to(DATA).as_posix() for path in DATA.rglob("*")
                    if path.is_file() and path != DATA / "manifest.json"}
    if actual_files != set(expected_files):
        raise ValueError("Holdout data file inventory differs from the manifest")
    for name, digest in expected_files.items():
        if sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Holdout data changed: {name}")
    if Counter(t["group"] for t in TASKS) != COUNTS:
        raise ValueError("Unexpected category counts")
    ids = [t["task_id"] for t in TASKS]
    if len(set(ids)) != 200 or len({t["goal"].casefold() for t in TASKS}) != 200:
        raise ValueError("The 200 IDs and goals must be distinct")
    refs = json.loads((DATA / "web_references.json").read_text(encoding="utf-8"))
    if set(refs) != {t["task_id"] for t in TASKS if t["web"]}:
        raise ValueError("Web reference coverage differs from the task list")
    resource_ids = {t["task_id"] for t in TASKS if t.get("resources")}
    if {p.name for p in INPUTS.iterdir() if p.is_dir()} != resource_ids:
        raise ValueError("Task and resource directories do not match")
    for t in TASKS:
        key = t["task_id"]
        if not re.fullmatch(r"hx-" + t["group"] + r"-\d{2}", key):
            raise ValueError(f"Unexpected ID {key}")
        if not t["fresh"] or t["web"] != (t["group"] == "web"):
            raise ValueError(f"Incorrect execution settings for {key}")
        if t.get("resources") and not any(p.is_file() for p in (INPUTS / key).rglob("*")):
            raise ValueError(f"Missing inputs for {key}")
        checks = t.get("checks", {})
        if t.get("expected_verdict") is None and not any(k in checks for k in ("number", "exact", "json", "patterns")):
            raise ValueError(f"Missing answer check for {key}")
        if "columns" in t and t["columns"] != checks["json"]["columns"]:
            raise ValueError(f"Output schema differs from the key for {key}")
        for pattern in checks.get("patterns", []):
            re.compile(pattern)
    return len(TASKS)


def same_json(value, expected):
    """Honor JSON types while allowing equivalent JSON numbers such as 26 and 26.0."""
    if isinstance(expected, dict):
        return (isinstance(value, dict) and value.keys() == expected.keys()
                and all(same_json(value[k], item) for k, item in expected.items()))
    if isinstance(expected, list):
        return (isinstance(value, list) and len(value) == len(expected)
                and all(same_json(a, b) for a, b in zip(value, expected)))
    if type(expected) in (float, int):
        return type(value) in (int, float) and value == expected
    return type(value) is type(expected) and value == expected


def checked_assessor(original):
    def assess(task, result, seen, journals, resource_root, product_root):
        issues = original(task, result, seen, journals, resource_root, product_root)
        if result.status != "ok" or task["expected_status"] != "ok":
            return issues
        checks = task.get("checks", {})
        if "json" in checks and not issues:
            actual = result.value if isinstance(result.value, (list, dict)) else json.loads(result.final_output)
            if not same_json(actual, checks["json"]):
                issues.append("JSON type or value differs from the answer key")
        if "official_host" in checks:
            allowed = {checks["official_host"]}
            if "olympics.com" in allowed:
                allowed.add("olympic.org")
            found = set()
            for source in result.sources:
                if source.get("route") == "WEB":
                    try:
                        url = urlsplit(source.get("url") or "")
                        host = url.hostname
                    except ValueError:
                        continue
                    if url.scheme in ("http", "https") and host:
                        found.add(host.lower().rstrip("."))
            if not any(h == d or h.endswith("." + d) for h in found for d in allowed):
                issues.append("missing web source from the requested authority")
        return issues
    return assess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subset = parser.add_mutually_exclusive_group()
    subset.add_argument("--offline", action="store_true", help="run the 180 local tasks")
    subset.add_argument("--group", choices=COUNTS, help="run one category")
    subset.add_argument("--task", action="append", metavar="ID", help="run the named task; repeat for several")
    parser.add_argument("--check", action="store_true", help="validate package contents and exit before model initialization")
    args = parser.parse_args()
    validate()
    if args.check:
        print("Validated 200 unique tasks, frozen answer keys and all resource files. Model calls: 0.")
        return 0
    import work
    from agent import run_queue
    from config.runtime import P

    selected = TASKS
    if args.offline:
        selected = [t for t in TASKS if not t["web"]]
    elif args.group:
        selected = [t for t in TASKS if t["group"] == args.group]
    elif args.task:
        wanted = set(args.task)
        selected = [t for t in TASKS if t["task_id"] in wanted]
        missing = wanted - {t["task_id"] for t in selected}
        if missing:
            parser.error("unknown task IDs: " + ", ".join(sorted(missing)))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "holdout_runs" / f"{stamp}-{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    print(f"Running {len(selected)} holdout tasks. Journals and products: {output}", flush=True)
    settings = dict(resources_dir=str(INPUTS), workproducts_dir=str(output / "products"),
                    runs_cache=str(output / "run.jsonl"), trace_path=str(output / "trace.jsonl"),
                    search_cache=str(output / "search_cache.jsonl"), resource_cache=str(output / "resource_cache.jsonl"))
    with patch.multiple(P, **settings):
        matched = work.score_batch(selected, run_queue(selected), checked_assessor(work.assess))
    return 0 if matched == len(selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
