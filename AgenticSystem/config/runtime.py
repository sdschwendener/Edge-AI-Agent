import os, sys, subprocess, time, math, re, json, csv, argparse, ast, threading
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, TypedDict
from pydantic import BaseModel
from openai import OpenAI, APIError, APIStatusError
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from contextvars import ContextVar
from urllib.parse import urlsplit
from uuid import uuid4
from tools.csv_writer import write_csv as _write_csv

Verdict = Literal["YES", "NO", "UNKNOWN"]
WORKSPACE_DIR = Path("AGENT-WORKSPACE")
WORKPRODUCTS_DIR = str(WORKSPACE_DIR / "JOB-PRODUCTS")
JOB_RESOURCES_DIR = WORKSPACE_DIR / "JOB-RESOURCES"
# A direct CLI invocation is one job, even without an HTTP receipt.
DIRECT_JOB_DIR = JOB_RESOURCES_DIR / uuid4().hex
RUNS_CACHE = str(DIRECT_JOB_DIR / "run.jsonl")

def source_label(url: str) -> str:
    return url if len(url) <= 96 else url[:48] + "~" + sha256(url.encode()).hexdigest()[:24]

def first_choice(response):
    if not response.choices:
        raise ValueError("Model returned no choices")
    return response.choices[0]

def resolve_product_path(path: Path | str, base_dir: str = WORKPRODUCTS_DIR) -> Path:
    target = Path(path)
    if target.suffix.lower() == ".jsonl" or target.is_absolute():
        return target
    base = Path(base_dir)
    base_resolved = base.resolve()
    try:
        target.resolve().relative_to(base_resolved)
        return target
    except ValueError:
        candidate = base / target
        try:
            candidate.resolve().relative_to(base_resolved)
        except ValueError as exc:
            raise ValueError(f"Output path escapes {base_dir}") from exc
        return candidate

class EvalResult(BaseModel):
    verdict: Verdict
    p_yes: float | None = None
    text_only: bool = False
    mass: float = 0.0
    escalated: bool = False

class ResearchResult(BaseModel):
    queries: list[str] = []
    context: str = ""
    sources: list[str] = []

class CodeResult(BaseModel):
    code: str = ""
    output: str = ""
    error: str = ""
    ok: bool = False
    iters: int = 1

class StepResult(BaseModel):
    output: str = ""
    sources: list[dict] = []
    meta: dict = {}

class SolveResult(BaseModel):
    schema_version: int = 1
    task_id: str = ""
    run_id: str = ""
    origin_run_id: str = ""
    reuse_key: str = ""
    model_calls: int = 0
    elapsed_s: float = 0
    value: object = None
    artifact: str | None = None
    warnings: list[str] = []
    requested_output: str | None = None
    resource_shard: str | None = None
    resource_path: str | None = None
    resource_hash: str | None = None
    ts: float = 0.0
    question: str = ""
    verdict: Verdict = "UNKNOWN"
    p_yes: float | None = None
    escalated: bool = False
    iters: int = 1
    synthesis: str = ""
    final_output: str = ""
    status: Literal["ok", "insufficient_evidence", "error"] = "ok"
    cache_tag: str = ""
    routes: list[str] = []
    queries: list[str] = []
    sources: list[dict] = []
    steps: list[dict] = []

class AgentState(TypedDict, total=False):
    evidence: str
    context: str
    queries: list[str]
    sources: list[dict]
    verdict: Verdict
    p_yes: float | None
    mass: float
    escalated: bool
    reasoning: str

class JSONLCache:
    def __init__(self, path: str = RUNS_CACHE, key_field: str = "question", *, load_existing: bool = True):
        self.path, self.key_field, self._index = path, key_field, {}
        self._lock = threading.Lock()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        if load_existing and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(row, dict) and (key := str(row.get(key_field, "")).strip().lower()):
                        self._index[key] = row

    def get(self, key: str, max_age: int | None = None) -> dict | None:
        with self._lock:
            row = self._index.get(key.strip().lower())
        if row is None or max_age is None:
            return row
        ts = row.get("ts")
        return row if isinstance(ts, (int, float)) and 0 <= time.time() - ts < max_age else None

    def append(self, record: BaseModel | dict) -> dict:
        row = record.model_dump() if isinstance(record, BaseModel) else dict(record)
        row.setdefault("ts", time.time())
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if key := str(row.get(self.key_field, "")).strip().lower():
                self._index[key] = row
        return row

    def query(self, **filters) -> list[dict]:
        with self._lock:
            return [r for r in self._index.values() if all(r.get(k) == v for k, v in filters.items())]

def _format_markdown_table(table: dict) -> str:
    def esc(val) -> str:
        return "" if val is None else " ".join(str(val).splitlines()).replace("|", "\\|")

    cols = table["columns"]
    header = "| " + " | ".join(esc(c) for c in cols) + " |"
    divider = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join(esc(v) for v in row) + " |" for row in table["rows"]]
    return "\n".join([header, divider, *body])

def publish(result, path, workproducts_dir: str = WORKPRODUCTS_DIR):
    path = resolve_product_path(path, workproducts_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w+", encoding="utf-8", newline="", dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            if path.suffix.lower() == ".csv":
                _write_csv(stream, result.value)
            else:
                if isinstance(result.value, dict) and "columns" in result.value and "rows" in result.value:
                    content = _format_markdown_table(result.value)
                else:
                    content = result.final_output
                stream.write(content + "\n")
                for i, source in enumerate(result.sources, 1):
                    stream.write(f"\n[{i}] {source['url']}\n")
            stream.close()
            os.replace(temp, path)
        finally:
            stream.close()
            temp.unlink(missing_ok=True)

class Params(BaseModel):
    api_key: str           = "local"
    template_hosts: str    = "localhost,127.0.0.1,::1"
    web: bool              = True
    cache_ttl: int         = 3600
    
    tier1_url: str         = "http://localhost:1234/v1"
    tier1_model: str       = "qwen3.5-4b"
    tier1_think: bool      = False

    tier2_url: str         = "http://localhost:1235/v1"
    tier2_model: str       = "qwen3.5-9b"
    tier2_think: bool      = True

    researcher_url: str    = "http://localhost:1234/v1"
    researcher_model: str  = "qwen3.5-4b"

    coder_url: str         = "http://localhost:1235/v1"
    coder_model: str       = "qwen3.5-9b"
    coder_think: bool      = False
    code_timeout: int      = 5
    code_max_tokens: int   = 512

    manager_url: str       = "http://localhost:1234/v1"
    manager_model: str     = "qwen3.5-4b"

    # Orchestration & synthesis
    max_steps: int         = 3
    max_iters: int         = 2
    max_depth: int         = 2
    synth_max_tokens: int  = 384

    # Researcher & web
    max_queries: int       = 3
    max_results: int       = 4
    max_chars: int         = 300
    max_context_chars: int = 2400
    deep_read_urls: int    = 1
    http_timeout: int      = 5
    search_timeout: int    = 15
    job_timeout: float     = 3600
    llm_timeout: int       = 30
    retries: int           = 1

    # Evaluator & confidence gating
    threshold: float       = 0.50
    eval_low: float        = 0.25
    eval_high: float       = 0.90
    min_mass: float        = 0.85
    think_max_tokens: int  = 1024
    top_logprobs: int      = 10
    think_temp: float      = 0.6
    think_top_p: float     = 0.95

    # Persistence & reproducibility
    trace_path: str        = str(DIRECT_JOB_DIR / "trace.jsonl")
    output: str            = ""
    task_id: str           = ""
    columns: str           = ""
    workproducts_dir: str  = WORKPRODUCTS_DIR
    resources_dir: str     = str(WORKSPACE_DIR / "JOB-INPUTS")
    resources: str         = ""
    resource_cache: str    = str(WORKSPACE_DIR / "resource_cache.jsonl")
    ocr_url: str           = ""
    ocr_model: str         = "glm-ocr"
    runs_cache: str        = RUNS_CACHE
    search_cache: str      = str(WORKSPACE_DIR / "search_cache.jsonl")
    seed: int              = 42

MODES = {
    "fast": dict(
        max_steps=1, max_iters=1, max_depth=1, max_queries=1, max_results=2,
        max_chars=200, max_context_chars=1200, deep_read_urls=0,
        eval_low=0.35, eval_high=0.80, min_mass=0.75,
        tier1_think=False, tier2_think=False, think_max_tokens=512, synth_max_tokens=150,),
    "default": {},
    "deep": dict(
        max_steps=5, max_iters=4, max_depth=3, max_queries=5, max_results=8,
        max_chars=500, max_context_chars=3600, deep_read_urls=2,
        eval_low=0.10, eval_high=0.95, min_mass=0.92,
        tier1_think=True, tier2_think=True, think_max_tokens=2048, synth_max_tokens=512,),}

P = Params()

def model_options(url: str, think: bool = False) -> dict:
    if urlsplit(url).hostname in {host.strip().lower() for host in P.template_hosts.split(",")}:
        return {"seed": P.seed, "extra_body": {"chat_template_kwargs": {"enable_thinking": think}}}
    return {}

def load_cli(argv: list[str] | None = None) -> tuple[str, bool]:
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--mode", choices=MODES.keys(), default="default")
    ap.add_argument("--fresh", action="store_true")
    for name, field in Params.model_fields.items():
        flag = f"--{name.replace('_', '-')}"
        if field.annotation is bool:
            ap.add_argument(flag, action=argparse.BooleanOptionalAction, default=None)
        else:
            ap.add_argument(flag, type=field.annotation, default=None)
    ap.add_argument("question", nargs="*")
    args = ap.parse_args(argv)

    settings = {**Params().model_dump(), **MODES[args.mode]}
    settings.update({k: v for k, v in vars(args).items() if k in Params.model_fields and v is not None})
    for name in ("retries", "deep_read_urls"):
        if settings[name] < 0:
            ap.error(f"--{name.replace('_', '-')} must be nonnegative")
    for name in ("max_steps", "max_iters", "max_depth", "max_queries", "max_results", "max_context_chars", "max_chars", "llm_timeout", "http_timeout", "search_timeout", "code_timeout", "code_max_tokens"):
        if settings[name] < 1:
            ap.error(f"--{name.replace('_', '-')} must be positive")
    for name, value in settings.items():
        setattr(P, name, value)

    return " ".join(args.question).strip(), args.fresh

active = ContextVar("active_run", default=None)

class Trace:
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.run_id = uuid4().hex
        self.step = "run"
        self.refs = []
        self.calls = 0

    def __enter__(self):
        self.token = active.set(self)
        return self

    def __exit__(self, *exc):
        active.reset(self.token)


def event(name, **data):
    trace = active.get()
    if trace is None:
        return
    ident = uuid4().hex
    row = dict(schema_version=1, run_id=trace.run_id, step_id=trace.step, event_id=ident,
               input_refs=trace.refs, ts=time.time(), event=name, **data)
    with open(trace.path, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    trace.refs = [ident]
    return ident


def complete(client, role, **request):
    trace = active.get()
    if trace:
        trace.calls += 1
    event("model_requested", role=role, request=request)
    start = time.monotonic()
    try:
        response = client.chat.completions.create(**request)
    except Exception as exc:
        event("model_failed", role=role, error=type(exc).__name__, elapsed_s=time.monotonic()-start)
        extra = request.get("extra_body")
        if isinstance(extra, dict) and "grammar" in extra and getattr(exc, "status_code", None) in (400, 422):
            cleaned = {k: v for k, v in extra.items() if k != "grammar"}
            return complete(client, role, **{**request, "extra_body": cleaned})
        raise
    event("model_returned", role=role, model=getattr(response, "model", None) or request["model"], elapsed_s=time.monotonic()-start,
          output=response.choices[0].message.content if response.choices else None,
          usage=response.usage.model_dump() if getattr(response, "usage", None) else None)
    return response
