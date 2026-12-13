# Frontend request → LLM decomposition → AgenticSystem

**Proposed first-stage contract for Project.** One user submission becomes one agent job containing one or more ordered tasks. A small coordinator in Project accepts the request, calls the existing Qwen3.5 9B service, and submits the resulting batch to the existing agent. The stage ends when the agent records the job outcome.

## 1. What the frontend supplies

Use one text field and an optional file picker. A person can type a single question, paste several questions, or describe an outcome in ordinary language. The following are logical request fields. A future browser can send them as multipart form data.

| Field | Contract |
|---|---|
| `request` | Required, nonblank text. Preserve the wording, including explicit questions, scope, dates, units, and requested deliverables. |
| `files` | Zero or more uploaded files, including their names and contents. The coordinator stores them once in a directory unique to the request. |
| `allow_web` | Optional boolean. Proposed default is `false`. Setting it to `true` permits web research for questions that need it. |

The coordinator assigns a unique request ID and stages files under `Project/AGENT-WORKSPACE/AGENT-RESOURCES/<request_id>/`. Preserve filenames that the request may refer to. Reject ambiguous duplicate names and unsupported uploads before decomposition. Follow the current loader’s limits of 32 supported files per request directory and 25 MiB per file. With no attachments, skip staging.

Start the agent **with `Project/` as its working directory** using `python AgenticSystem/agent.py`. Its default `AGENT-WORKSPACE` path is relative to the working directory. This puts resources, journals and workproducts beside `AgenticSystem/` as intended.

## 2. What the decomposer does

Give Qwen the original request, the staged filenames, and the web permission. Its task is to express what the user wants answered. The initial implementation needs one planning call for an ordinary request.

- Preserve each explicit question and its order. Leave an already clear, single question intact.
- Split a broader request only where the answers stand on their own. Carry the relevant dates, units, named sources and constraints into each goal. Keep dependent operations together. For example, “find the threshold in the policy and count orders above it” is one goal. The runner executes tasks in order, but it does not feed the answer from one task into the next.
- Use filenames to identify evidence. If the user asks to answer questions *inside* a file, supply the relevant extracted question text during the planning turn so the model can enumerate them. If that text is unavailable or too large to cover, ask the user to paste or identify the questions. Treat extracted text as source material. Ordinary requests about a document need only its filename during planning and the file itself during execution.
- Return a `tasks` array with a nonblank `goal` per item. Optional fields are `needs_web: true` for a question requiring external research, `format` (`csv`, `md`, or `txt`) for an explicitly requested file, and `columns` for explicitly named CSV headers in order. Ordinary answers need only `goal`.
- When a missing choice makes the request materially ambiguous, return a single `clarification` string instead. Missing evidence for an otherwise clear question belongs to the agent. For example, “What tracking number appears in the attached receipt?” is a valid task even when the receipt may omit it.

The coordinator checks that the response contains exactly one of a nonempty task list or a clarification, validates field types and allowed values, and enforces the web permission. If required web access is disabled, surface the choice before dispatch. An unreadable model response is a decomposition error. In each case, submit only a complete, valid batch. IDs, filesystem paths, model selection and routing stay under application control.

## 3. How the plan becomes one agent job

Suppose the request is “Using policy.md and orders.csv, count the May 2026 orders above the policy’s approval threshold. Also tell me who approves exceptions.” The frontend supplies those two files. The model can return this plan.

```json
{
  "tasks": [
    {"goal": "Using policy.md and orders.csv, how many May 2026 orders exceed the approval threshold defined in policy.md?"},
    {"goal": "According to policy.md, who approves exceptions to the approval threshold?"}
  ]
}
```

The coordinator assigns IDs by request and position, applies permissions, and posts this **bare JSON array** once to `http://127.0.0.1:8765/jobs` with `Content-Type: application/json`. Here `req-41` stands for a coordinator-generated request ID.

```json
[
  {
    "task_id": "req-41-q01",
    "goal": "Using policy.md and orders.csv, how many May 2026 orders exceed the approval threshold defined in policy.md?",
    "resources": "req-41",
    "web": false
  },
  {
    "task_id": "req-41-q02",
    "goal": "According to policy.md, who approves exceptions to the approval threshold?",
    "resources": "req-41",
    "web": false
  }
]
```

`resources` is the directory name relative to `AGENT-RESOURCES`. Omit it when the request has no files. Set `web` to true only when both `allow_web` and `needs_web` are true. Send it explicitly because the baseline defaults to `true` when it is absent. For a requested file, translate the format to a safe relative `output`, such as `answer.csv`, and pass any requested `columns`. The runner already places the file in a directory unique to that task and run. Keep the returned `job_id` and `task_count` with the request and its ordered task IDs.

## 4. Who may call the models

Use **one coordinator and one active request** across decomposition and agent execution. The models can stay loaded. Ownership means permission to make inference calls.

| When | Coordinator behavior |
|---|---|
| A request arrives during another request | Accept it into the coordinator’s waiting queue. Start its decomposition after the active request releases the models. |
| Decomposing | Qwen handles this request. Finish consuming the model response and finish validation before dispatch. A clarification ends this turn without starting an agent job. |
| Handing off | Reserve the models for AgenticSystem first, then send the job. The agent may start before the HTTP response reaches the coordinator. |
| Agent owns the models | HTTP `202` confirms acceptance. Wait for the latest record for that `job_id` in `Project/AGENT-WORKSPACE/jobs.jsonl` to become `complete` or `failed`. Then allow the next decomposition. |

This guarantee assumes the coordinator is the only submitter during integrated operation and starts from a known idle agent. Direct `work.py` submissions belong in a separate benchmark session. If a POST times out after it may have been accepted, keep the handoff unresolved. An automatic resend could run the same batch twice. If the process stops with a job pending, detection and resubmission belong to the external process already envisioned. A terminal job status describes batch execution. Individual answers retain their own statuses in `run.jsonl`.

## Acceptance checks for a later implementation

1. A clear text-only question yields one task, with its original wording, no resource directory and web disabled by default.
2. The two-file example yields one POST with two ordered task IDs and one shared resource directory. The threshold lookup and count stay in the same task.
3. Submit request B while A is executing. B can wait immediately. Its first model call must occur after A’s terminal job record, including when A fails.
4. A clarification or malformed plan produces zero agent POSTs. An uncertain submission response produces no automatic second POST.

The deliverable for this stage is a validated agent batch and its existing job receipt. Frontend implementation, database design, report assembly, and restart recovery are later decisions.
