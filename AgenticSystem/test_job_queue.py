
import json, tempfile, threading, unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import agent


class QueueTest(unittest.TestCase):
    def test_submissions_run_once_in_order_and_continue_after_a_failure(self):
        ready = threading.Event()
        entered = threading.Event()
        release = threading.Event()
        executions = []
        journal_paths = []
        servers = []

        def listen(server):
            servers.append(server)
            ready.set()
            serve_forever(server, poll_interval=0.02)

        def run(tasks, *, journals):
            goals = [task["goal"] for task in tasks]
            executions.append(goals)
            journal_paths.append(tuple(Path(path) for path in journals))
            entered.set()
            if not release.wait(5):
                raise TimeoutError("First job was never released")
            if goals == ["fail"]:
                raise RuntimeError("batch failed")
            return [agent.SolveResult(question=g, status="error" if g == "bad" else "ok") for g in goals]

        def submit(*goals):
            data = json.dumps([{"goal": goal} for goal in goals]).encode()
            url = f"http://127.0.0.1:{servers[0].server_port}/jobs"
            with urlopen(Request(url, data=data, headers={"Content-Type": "application/json"}), timeout=3) as response:
                self.assertEqual(response.status, 202)
                return json.load(response)["job_id"]

        serve_forever = agent.HTTPServer.serve_forever
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(agent, "run_queue", run),
            patch.object(agent.HTTPServer, "serve_forever", listen),
        ):
            journal = Path(tmp) / "jobs.jsonl"
            journal.write_text('{"job_id":"old","status":"pending"}\n')
            thread = threading.Thread(target=agent.serve, args=(("127.0.0.1", 0), journal))
            thread.start()
            try:
                self.assertTrue(ready.wait(5))
                with self.assertRaises(HTTPError) as invalid:
                    submit("")
                self.assertEqual(invalid.exception.code, 400)
                self.assertEqual(json.loads(journal.read_text().splitlines()[-1])["status"], "failed")
                a = submit("first", "second")
                self.assertTrue(entered.wait(5))
                b = submit("fail")
                c = submit("first", "bad")
                d = submit("bad")
                self.assertEqual(executions, [["first", "second"]])
                pending = [json.loads(line) for line in journal.read_text().splitlines()[2:]]
                self.assertEqual([(r["job_id"], r["status"]) for r in pending], [(i, "pending") for i in (a, b, c, d)])
            finally:
                release.set()
                if servers:
                    servers[0].shutdown()
                thread.join(5)
            self.assertFalse(thread.is_alive())
            records = [json.loads(line) for line in journal.read_text().splitlines()][2 + len(pending):]
            terminal = [(r["job_id"], r["status"]) for r in records]
            self.assertEqual(terminal, [(a, "complete"), (b, "failed"), (c, "partial"), (d, "failed")])
            self.assertEqual(records[1]["error"], "batch failed")
            self.assertEqual(len({a, b, c, d}), 4)
            self.assertEqual(executions, [["first", "second"], ["fail"], ["first", "bad"], ["bad"]])
            for job_id, paths in zip((a, b, c, d), journal_paths, strict=True):
                folder = Path(tmp) / "JOB-RESOURCES" / job_id
                self.assertEqual(paths, (folder / "run.jsonl", folder / "trace.jsonl"))
                expected = {"run.jsonl", "trace.jsonl"}
                if job_id != b:
                    expected.add("answers.json")
                self.assertEqual({p.name for p in folder.iterdir()}, expected)
            self.assertEqual(records[2]["counts"], {"ok": 1, "error": 1})
            answers = json.loads(Path(records[2]["answers"]).read_text())
            self.assertEqual([(r["question"], r["status"]) for r in answers], [("first", "ok"), ("bad", "error")])


if __name__ == "__main__":
    unittest.main()
