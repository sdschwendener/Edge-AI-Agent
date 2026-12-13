# AgenticSystem Roadmap: Remaining Moderate & Architectural Upgrades

This document tracks the remaining upgrades after landing the **Easy (Quick Wins)**, **sharded `AGENT-RESOURCES`**, **`config/context.py`** shared retrieval/budgeting layer, **`DDG -> Wikipedia -> Google News RSS`** fallback chain, **full-page BM25 chunking**, **1-shot citation repair**, **traced OCR**, **persistent `resource_cache`**, **`RESEARCH` gap-checking**, and **conditional ceiling scaling**.

---

## Remaining Moderate Upgrades

1. **Deadline Enforcement & Caching for Deep-Read URL Fetches**
   * **Target:** `agents/researcher.py` (`_read_url`, `search`)
   * **Goal:** Pass remaining `deadline` into `_read_url()` HTTP timeouts and cache extracted page chunks keyed by URL in `search_cache.jsonl`.

2. **Additional Deliverable Formats in `publish()`**
   * **Target:** `config/schemas.py` (`publish`), `config/orchestrator.py` (`WorkflowEngine.run`)
   * **Goal:** Support `.json`, `.txt`, and `.xlsx` outputs alongside `.csv` and `.md` inside `./AGENT-WORKPRODUCTS/`.

3. **Persistent Unit & Resource Regression Suite**
   * **Target:** `test.py`, `work.py`
   * **Goal:** Persist mocked unit tests covering `Coder` sandbox, `BinaryEvaluator` gating, `FallbackBackend`, `config/context.py`, and `RESOURCES` shards directly inside `test.py`.

4. **Explicit Imports Across Modules**
   * **Target:** Modules using `from config.schemas import *`
   * **Goal:** Replace wildcard imports with explicit imports and enable `ruff`/`mypy`.

---

## Hard / Architectural Investments

1. **Migrate Serving Layer from `llama_cpp.server` to Native `llama-server`** (`run-server.py`, `config/params.py`): Native Qwen3.5 `enable_thinking`, `ggml-org/GLM-OCR-GGUF` (`--mmproj`) on port `1236`, and continuous batching.
2. **SQLite FTS5 + Hybrid Vector Retrieval (`sqlite-vec`)** (`config/resources.py`): Persistent local index with RRF, parent-child chunking, and query expansion for large shards.
3. **Out-of-Band Tabular Staging / Embedded DuckDB** (`agents/coder.py`, `config/resources.py`): Handle multi-megabyte CSV/Excel workbooks without `stdin` JSON serialization overhead.
4. **Thread-Safe Tracing & Concurrent DAG Execution** (`trace_run.py`, `config/orchestrator.py`, `agents/manager.py`): Parallelize independent workflow branches via `ContextVar` + `ThreadPoolExecutor`.
5. **OS-Level Container Sandbox & Visual Chart Artifacts** (`agents/coder.py`, `config/schemas.py`): Run `Coder` in a `--network=none` container to safely unlock `pandas`, `numpy`, `scipy`, and `matplotlib` `.png`/`.svg` deliverables.
