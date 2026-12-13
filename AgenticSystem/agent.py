# pip install "llama-cpp-python[server]" --force-reinstall --no-cache --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/vulkan
# pip install nvtop openai ddgs
# source ~/Documents/.venv/bin/activate

from collections import Counter
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from shutil import copyfileobj
from config.runtime import *
from config.apis import DDGBackend, WikiBackend, GoogleNewsRSSBackend, FallbackBackend
from config.orchestrator import EvaluatorProcess, WorkflowEngine, make_verify_worker, make_research_worker

from agents.binary_evaluator import BinaryEvaluator
from agents.researcher import Researcher
from agents.coder import Coder
from agents.manager import Manager

def build_solver(web: bool | None = None, *, load_run_history: bool = True, journals=None):
    use_web = P.web if web is None else web
    tier1 = BinaryEvaluator(P.tier1_url, P.tier1_model, P.tier1_think)
    tier2 = BinaryEvaluator(P.tier2_url, P.tier2_model, P.tier2_think)
    evaluator = EvaluatorProcess([tier1, tier2])
    researcher = Researcher(backend=FallbackBackend([DDGBackend(), WikiBackend(), GoogleNewsRSSBackend()])) if use_web else None
    coder = Coder(P.coder_url, P.coder_model, P.coder_think)
    manager = Manager()

    def logic_worker(task: str, ctx: str = "") -> StepResult:
        ev = evaluator.run(f"Context:\n{ctx}\n\nQuestion: {task}" if ctx else task)
        print(f"[LOGIC] {task} -> {ev.verdict} (P(YES)={ev.p_yes}, esc={ev.escalated})")
        return StepResult(output=ev.verdict, meta=ev.model_dump())

    def python_worker(task: str, ctx: str = "", validate=None, tables=None, check_answer=None) -> StepResult:
        r = coder.run(task, ctx, validate=validate, tables=tables, check_answer=check_answer)
        print(f"[PYTHON] {task} -> ok={r.ok} (iters={r.iters}) {r.output or r.error}")
        return StepResult(output=r.output, meta=r.model_dump())
    
    registry = {"VERIFY":   {"kind":"verdict", "desc": "Verify a real-world factual YES/NO claim using live web search", "search": True, "fn": make_verify_worker(researcher, evaluator, max_iters=P.max_iters)},
                "LOGIC":    {"kind":"verdict", "desc": "Answer a self-contained YES/NO logic or text inference question (not math or web facts)", "fn": logic_worker},
                "PYTHON":   {"desc": "Run Python for math, statistics, dates, regex, JSON/tables, or code tasks (not web facts)", "accepts_validate": True, "accepts_tables": True, "accepts_answer_check": True, "fn": python_worker},
                "RESEARCH": {"kind":"text", "desc": "Search the web for real-world facts, figures, or summaries", "search": True, "fn": make_research_worker(researcher, max_iters=P.max_iters)},}
    if not use_web:
        registry = {"LOGIC": registry["LOGIC"], "PYTHON": registry["PYTHON"]}
    run_path, trace_path = journals or (P.runs_cache, P.trace_path)
    return WorkflowEngine(manager, registry, evaluator=evaluator, max_depth=P.max_depth, cache_path=run_path,
                          trace_path=trace_path, load_run_history=load_run_history)


def run_queue(tasks: list[dict], *, journals=None):
    # Both solvers write to this batch's journals and start with fresh answer indexes.
    web_solver = build_solver(web=True, load_run_history=False, journals=journals)
    local_solver = build_solver(web=False, load_run_history=False, journals=journals)
    results = []
    for i, task in enumerate(tasks, 1):
        goal = task["goal"]
        solver = web_solver if task.get("web", True) else local_solver
        print(f"\n[{i}/{len(tasks)}] {goal}\n" + "-" * 60)
        res = solver.run(goal, use_cache=not task.get("fresh", False), output=task.get("output"),
                         columns=task.get("columns", []), resources=task.get("resources", task.get("RESOURCES")),
                         task_id=task.get("task_id"))
        results.append(res)
        print(f"Status: {res.status} | Time: {res.elapsed_s:.2f}s | Calls: {res.model_calls}")
        if (res.steps and res.steps[-1]["route"] not in {"RESEARCH", "PYTHON"}) or (not res.steps and res.verdict != "UNKNOWN"):
            print(f"Verdict: {res.verdict} (P(YES)={res.p_yes}, esc={res.escalated})")
        print(f"Output: {res.final_output}")
        if res.artifact:
            print(f"Saved: {res.artifact}")
    ok = sum(1 for r in results if r.status == "ok")
    print(f"\n{'=' * 60}\nCompleted {len(results)} tasks: {ok} ok, {len(results) - ok} non-ok.")
    if any("expected_status" in task or "expected_verdict" in task for task in tasks):
        passed = sum(r.status == task.get("expected_status", "ok") and r.verdict == task.get("expected_verdict", r.verdict)
                     for task, r in zip(tasks, results))
        print(f"Expected statuses and verdicts: {passed}/{len(results)} matched.")
    return results


def append_eval_logs(folder, logs):
    # The queue has one worker. Roll back both appends if either copy fails.
    with ExitStack() as files, ExitStack() as rollback:
        for name, source, offset in logs:
            dest = files.enter_context((folder / name).open("ab"))
            if any(path.samefile(dest.name) for _, path, _ in logs):
                raise ValueError("Eval files must be separate from the source journals")
            rollback.callback(dest.truncate, dest.tell())
            with source.open("rb") as stream:
                stream.seek(offset)
                copyfileobj(stream, dest)
            dest.flush()
        rollback.pop_all()


def process_job(job_id, tasks, journal, eval_id=None):
    try:
        job_dir = Path(journal.path).parent / JOB_RESOURCES_DIR.name / job_id

        def prepare_journal(setting):
            path = Path(setting)
            # Keep explicitly configured journal destinations.
            if path.parent == DIRECT_JOB_DIR:
                path = job_dir / path.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)
            return str(path)

        run_path = prepare_journal(P.runs_cache)
        trace_path = prepare_journal(P.trace_path)
        with ExitStack() as finished:
            if eval_id:
                folder = job_dir.parent / "eval" / eval_id
                folder.mkdir(parents=True, exist_ok=True)
                logs = []
                for name, source in (("eval_run.jsonl", Path(run_path)), ("eval_trace.jsonl", Path(trace_path))):
                    logs.append((name, source, source.stat().st_size))
                finished.callback(append_eval_logs, folder, logs)
            results = run_queue(tasks, journals=(run_path, trace_path))
        if all({"expected_status", "group", "task_id"} <= task.keys() for task in tasks):
            from work import score_batch
            score_batch(tasks, results, journal_path=run_path)
        fields = {"task_id", "run_id", "question", "status", "final_output", "value", "sources", "artifact", "warnings"}
        answers = [r.model_dump(mode="json", include=fields) for r in results]
        job_dir.mkdir(parents=True, exist_ok=True)
        export = job_dir / "answers.json"
        temp = export.with_suffix(".tmp")
        temp.write_text(json.dumps(answers, ensure_ascii=False), encoding="utf-8")
        temp.replace(export)
    except Exception as exc:
        journal.append({"job_id": job_id, "status": "failed", "error": str(exc)})
    else:
        counts = Counter(r.status for r in results)
        status = "complete" if counts["ok"] == len(tasks) else "partial"
        if counts["error"] == len(tasks):
            status = "failed"
        journal.append({"job_id": job_id, "status": status, "counts": dict(counts), "answers": str(export)})


def serve(address=("127.0.0.1", 8765), journal_path=WORKSPACE_DIR / "jobs.jsonl"):
    journal = JSONLCache(str(journal_path), key_field="job_id")

    class JobHandler(BaseHTTPRequestHandler):
        timeout = 10

        def do_POST(self):
            eval_route = re.fullmatch(r"/jobs/eval/([0-9a-f]{32})", self.path)
            if self.path != "/jobs" and not eval_route:
                return self.send_error(404)
            if self.headers.get_content_type() != "application/json":
                return self.send_error(415)
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                return self.send_error(411)
            if not 0 < size <= 16 * 1024 * 1024:
                return self.send_error(413)
            try:
                tasks = json.loads(self.rfile.read(size))
            except (ValueError, RecursionError):
                return self.send_error(400, "Invalid JSON")
            if not isinstance(tasks, list) or not tasks or not all(
                isinstance(t, dict) and isinstance(t.get("goal"), str) and t["goal"].strip() for t in tasks
            ):
                return self.send_error(400, "Expected an array of tasks with text goals")
            job_id = uuid4().hex
            journal.append({"job_id": job_id, "status": "pending"})
            worker.submit(process_job, job_id, tasks, journal, eval_route[1] if eval_route else None)
            self.send_response(202)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"job_id": job_id, "task_count": len(tasks)}).encode())

    with HTTPServer(address, JobHandler) as server, ThreadPoolExecutor(max_workers=1) as worker:
        for stale in journal.query(status="pending"):
            journal.append({"job_id": stale["job_id"], "status": "failed", "error": "Agent restarted before completion"})
        print(f"Agent listening at http://{address[0]}:{server.server_port}/jobs", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    q, fresh = load_cli()
    if not q:
        serve()
    else:
        res = build_solver().run(q, use_cache=not fresh, output=P.output, columns=[s.strip() for s in P.columns.split(",")] if P.columns else [], resources=P.resources or None, task_id=P.task_id or None)
        if (res.steps and res.steps[-1]["route"] not in {"RESEARCH", "PYTHON"}) or (not res.steps and res.verdict != "UNKNOWN"):
            print(f"\nVerdict: {res.verdict} | P(YES)={res.p_yes} | Escalated={res.escalated} | Iters={res.iters}")
        print(f"{res.status}: {res.final_output}")
        if res.artifact:
            print(res.artifact)
        if res.sources:
            print("Sources:\n" + "\n".join(f"  [{i}] ({s['route']}) {s['url']}" for i, s in enumerate(res.sources, 1)))
        if res.status == "error":
            sys.exit(1)
