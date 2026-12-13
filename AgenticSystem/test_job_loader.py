import asyncio
import importlib
import json
import tempfile
import time
import unittest
from contextlib import ExitStack
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

loader = importlib.import_module("job-loader")


class LoaderTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.object(loader, "WORKSPACE_DIR", self.root))
        stack.enter_context(patch.object(loader.P, "resources_dir", str(self.root / "JOB-INPUTS")))
        self.calls, self.batches, self.replies = [], [], []
        self.drop, self.release = False, Event()
        self.client = stack.enter_context(TestClient(loader.create_app(httpx.MockTransport(self.upstream))))

    async def upstream(self, request):
        body = json.loads(request.content)
        if request.url.path == "/v1/chat/completions":
            self.calls.append(json.loads(body["messages"][-1]["content"]))
            choice = {"index": 0, "finish_reason": "stop",
                      "message": {"role": "assistant", "content": json.dumps(self.replies.pop(0))}}
            return httpx.Response(200, json={"id": "test", "object": "chat.completion", "created": 0,
                                             "model": body["model"], "choices": [choice]})
        self.assertEqual(request.url.path, "/jobs")
        self.batches.append(body)
        if self.drop:
            await asyncio.to_thread(self.release.wait, 3)
            raise httpx.ReadTimeout("lost receipt")
        return httpx.Response(202, json={"job_id": f"{len(self.batches):032x}", "task_count": len(body)})

    def submit(self, request, **kwargs):
        response = self.client.post("/requests", data={"request": request}, **kwargs)
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()["request_id"]

    def wait(self, rid, status):
        until = time.monotonic() + 4
        while time.monotonic() < until:
            row = self.client.get(f"/requests/{rid}").json()
            if row["status"] == status:
                return row
            time.sleep(0.01)
        self.fail(f"Expected {status}, got {row}")

    def test_one_owner_across_both_stages(self):
        self.replies = [{"tasks": [{"goal": "rewritten"}]}, {"tasks": [{"goal": "B?"}]}]
        first = self.submit("A?")
        row = self.wait(first, "pending")
        second = self.submit("B?")
        self.wait(second, "queued")
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.batches[0], [{"goal": "A?", "web": False, "task_id": f"{first}-q01"}])
        self.assertFalse((self.root / "JOB-INPUTS").exists())
        journal = self.root / "jobs.jsonl"
        with journal.open("w") as stream:
            stream.write(json.dumps({"job_id": row["job_id"], "status": "failed", "error": "test failure"}))
        time.sleep(0.3)
        self.assertEqual(len(self.calls), 1)
        with journal.open("a") as stream:
            stream.write("\n")
        self.assertEqual(self.wait(first, "failed")["detail"], "test failure")
        row = self.wait(second, "pending")
        with journal.open("a") as stream:
            stream.write(json.dumps({"job_id": row["job_id"], "status": "complete"}) + "\n")
        self.wait(second, "complete")

    def test_attachment_question_extraction_and_csv(self):
        self.replies = [{"read_files": ["questions.md"]}, {"tasks": [
            {"goal": "Count the rows in costs.csv", "format": "csv", "columns": ["count"]},
            {"goal": "Name the currency in costs.csv"}]}]
        rid = self.submit("Answer the attached questions.", files=[
            ("files", ("questions.md", b"Count rows as CSV. Name the currency.")),
            ("files", ("costs.csv", b"cost,currency\n2,USD\n"))])
        row = self.wait(rid, "pending")
        self.assertEqual(row["task_ids"], [f"{rid}-q01", f"{rid}-q02"])
        self.assertNotIn("question_text", self.calls[0])
        self.assertEqual(set(self.calls[1]["question_text"]), {"questions.md"})
        self.assertEqual((self.root / "JOB-INPUTS" / rid / "costs.csv").read_bytes(), b"cost,currency\n2,USD\n")
        self.assertTrue(all(t["resources"] == rid for t in self.batches[0]))
        self.assertEqual(self.batches[0][0]["output"], "answer.csv")
        self.assertEqual(self.batches[0][0]["columns"], ["count"])

    def test_rejections_and_clarifications_do_not_dispatch(self):
        for plan, status in [({"clarification": "Which month?"}, "clarification_required"),
                             ({"tasks": [{"goal": "Research", "needs_web": True}]}, "clarification_required"),
                             ({"tasks": [{"goal": "Q", "columns": ["bad"]}]}, "failed"),
                             ({"tasks": [], "clarification": "Ambiguous schema"}, "failed"),
                             ({"tasks": [{"goal": "Q", "needs_web": "false"}]}, "failed")]:
            self.replies.append(plan)
            self.wait(self.submit("Test"), status)
        response = self.client.post("/requests", data={"request": "Read"}, files=[
            ("files", ("a.csv", b"A")), ("files", ("A.csv", b"B"))])
        self.assertEqual(response.status_code, 422)
        self.assertEqual(self.client.get("/requests/missing").status_code, 404)
        self.assertFalse(self.batches)

    def test_timeout_then_reconcile_without_resubmitting(self):
        self.replies = [{"tasks": [{"goal": "Count"}]}]
        with patch.object(loader.P, "job_timeout", 0.05):
            rid = self.submit("Count")
            row = self.wait(rid, "handoff_unknown")
        self.assertIn("No completion", row["detail"])
        event = {"job_id": row["job_id"], "status": "partial", "counts": {"insufficient_evidence": 1}}
        (self.root / "jobs.jsonl").write_text(json.dumps(event) + "\n")
        with TestClient(loader.create_app(httpx.MockTransport(self.upstream))) as client:
            self.client = client
            recovered = self.wait(rid, "partial")
            self.assertEqual(recovered["counts"], event["counts"])
            self.assertNotIn("detail", recovered)
        self.assertEqual(len(self.batches), 1)

    def test_lost_receipt_stops_queue(self):
        self.drop = True
        self.replies = [{"tasks": [{"goal": "Count"}]}]
        first = self.submit("Count")
        self.wait(first, "dispatching")
        second = self.submit("Wait")
        self.release.set()
        self.wait(first, "handoff_unknown")
        self.assertEqual(self.wait(second, "blocked")["blocked_by"], first)
        self.assertEqual(self.client.post("/requests", data={"request": "Later"}).status_code, 503)
        self.assertEqual((len(self.calls), len(self.batches)), (1, 1))


if __name__ == "__main__":
    unittest.main()
