# Revised roadmap for AgenticSystem

## First milestone

A user attaches files, enters questions, and clicks **Send**. The backend runs the questions against those attachments. Once every question has an outcome, the backend’s processing layer calls **Qwen3.5 9B** to assemble one report from the answers. The milestone ends when the answers, requested agent artifacts, and report have been written and checked in `AGENT-WORKPRODUCTS`. The browser provides submission confirmation and progress. A reviewer inspects the files on disk.

Build this first as a local application alongside the existing runner. A small HTML form, one Python backend, one sequential worker, and a SQLite database are sufficient. The current runner scored **179/200** on the standard benchmark. Its existing Python interface is the integration point.

## Development sequence

### 1. Receive one submission from the browser

Give the form a file picker, an optional supporting-text field, repeatable question fields, optional report instructions, and a Send button. Keeping questions explicit preserves the user’s wording and order. A question can also request a CSV and name its columns. Supporting text is evidence available to the agent. Report instructions, such as “write for the operations lead,” belong to the report writer.

`POST /submissions` accepts the form, assigns a submission ID, and saves the files and any supporting text under that submission’s directory in the configured `AGENT-RESOURCES` root. Reuse the runner’s supported file types and limits. Preserve filenames that questions may refer to and surface duplicate names before accepting the batch.

Store the submission, instructions, and expected question count in SQLite. Store each question with its position, ID, and execution state. Return the submission ID as soon as the batch is queued. A small status endpoint lets the browser show progress after a refresh.

### 2. Run the questions and capture their outputs

The worker builds the existing solver and calls `WorkflowEngine.run` once per question. Pass a distinct `task_id` and the same explicit resource shard name to each call. Persist each returned `SolveResult` as it arrives, including its status, answer, structured value, sources, run ID, and artifact path. This preserves the evidence available to the report writer even if reporting needs a retry.

Count each distinct question once when it reaches `ok`, `insufficient_evidence`, or `error`. Report assembly becomes eligible when all expected question IDs have a terminal result. A missing fact or a failed question therefore appears in the batch record and cannot leave the worker waiting indefinitely.

Write the ordered results to `AGENT-WORKPRODUCTS/submissions/<id>/answers.json` using the backend’s JSON serializer. For a CSV request, pass a server-chosen relative `output` name and the requested `columns` to the runner. Record the actual artifact path it returns under `AGENT-WORKPRODUCTS/<task_id>/<run_id>/…`.

### 3. Have the processing layer assemble the report

The processing layer owns a **separate report-generation call** to the configured Qwen3.5 9B service. The project currently configures `qwen3.5-9b` at `http://localhost:1235/v1`. Reuse that endpoint and record the model name and submission ID for the reporting call.

Send the report instructions and the ordered question results. For each question, include its ID, wording, status, answer or diagnostic, and available source references. Qualify local citation numbers by question before sending them onward so that two answers citing `[1]` can refer to different documents.

Ask Qwen to write a brief summary and a finding for each question, preserving reported values and units. Questions with missing evidence or execution errors must be identifiable as unresolved. Have the model return findings keyed by question ID so the backend can check coverage and references before rendering the Markdown. If report generation fails, retry from the saved answers without repeating completed agent runs.

### 4. Validate the files and stop at the workproducts directory

Read back `answers.json` and verify one result per submitted question. For a successful question requesting a CSV, open the actual file at the returned path and compare its headers and rows with the structured result. Verify that each artifact belongs to its recorded run under the configured workproducts root. Check that the report covers every question exactly once and that its cited sources resolve to the corresponding answers.

Write the checked report atomically to `AGENT-WORKPRODUCTS/submissions/<id>/report.md`. Mark the submission complete after the file can be read back. A failed report check leaves the answers available and the submission marked for a reporting retry. The configured workproducts root defaults to `AGENT-WORKSPACE/AGENT-WORKPRODUCTS`.

## First end-to-end acceptance run

Use the real browser form, the running agentic, and the real 9B reporting endpoint. Attach a dispatch note naming **Nora Vale** as approver and a CSV listing **three cartons of six units and two loose units**. Ask who approved dispatch, request a one-row CSV with the total unit count, and ask for the carrier tracking ID, which neither attachment supplies.

The run passes when all three question records are present, the published CSV reads back as **20 units**, and the report names **Nora Vale**, preserves **20 units**, and identifies the tracking ID as unresolved. Check the reporting-call record as well as the files. This checks factual fidelity on known inputs in addition to the structural checks above.

## Small upgrades selected from the original roadmap

| Selected work | When to implement it |
|---|---|
| Persistent mocked regression tests | Add alongside each phase. Cover a shared attachment shard, a mixed-status batch, CSV readback, and a failed report call followed by a successful retry. Use the live acceptance run above to verify the actual model connection. |
| JSON output for batch inspection | Implement in phase 2 through the backend’s `answers.json` export. The agent’s existing CSV, Markdown, and text publishers cover this milestone’s per-question files. |
| Deadline propagation for web page reads | Take this small researcher change after the attachment workflow passes, when exercising web-enabled submissions. Pass the remaining search budget to each deep read and skip the fetch once that budget is exhausted. |
