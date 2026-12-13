import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from openai.resources.chat.completions import Completions

from config.runtime import P
from config.resources import _dedup_headers
from agent import build_solver, Coder, Researcher


class RepairAndHeaderTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        fields = ("resources_dir", "workproducts_dir", "runs_cache", "resource_cache", "search_cache", "trace_path")
        paths = patch.multiple(P, **{name: str(self.root / name) for name in fields})
        paths.start()
        self.addCleanup(paths.stop)
        self.engine = build_solver(web=False)

    def solve(self, goal, attempts, **options):
        replies = []
        for code, review in attempts:
            for text in ("PYTHON | Calculate the requested result", code, "COMPLETE", review):
                message = SimpleNamespace(content=text)
                replies.append(SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None))
        with patch.object(Completions, "create", side_effect=replies):
            return self.engine.run(goal, **options)

    def test_incomplete_resources_are_reported(self):
        folder = Path(P.resources_dir) / "inputs"
        folder.mkdir(parents=True)
        (folder / "data.csv").write_text("qty\n3,extra\n")
        (folder / "broken.json").write_text("{")
        (folder / "rows.jsonl").write_text('{"qty":3}\ninvalid\n')
        result = self.solve("Return three", [("print(3)", "ACCEPT")], resources="inputs")
        self.assertEqual(result.status, "ok")
        self.assertEqual({w.split(":")[0] for w in result.warnings}, {"data.csv", "broken.json", "rows.jsonl"})

    def test_oversized_stdout_is_rejected_before_whitespace_stripping(self):
        message = SimpleNamespace(content="print(' ' * 2000000 + 'ok')")
        with patch.object(Coder, "query", return_value=SimpleNamespace(choices=[SimpleNamespace(message=message)])):
            result = Coder().run("Print a large answer")
        self.assertFalse(result.ok)
        self.assertIn("exceeds", result.error)

    def test_expired_research_budget_skips_page(self):
        with patch("agents.researcher.urlopen") as fetch:
            self.assertEqual(Researcher()._read_url("https://example.org", "test", 0), [])
            fetch.assert_not_called()

    def test_header_allocation(self):
        cases = [
            (["value", "value", "value_2"], ["value", "value_3", "value_2"]),
            (["x", "x", "x_2", "x_3", "x"], ["x", "x_4", "x_2", "x_3", "x_5"]),
            ([None, "qty", "qty", ""], ["col_1", "qty", "qty_2", "col_4"]),
            ([" id ", "id_2", "item"], ["id", "id_2", "item"]),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(_dedup_headers(raw), expected)

    def test_repair_feedback_and_publication(self):
        note = "Use both operands from the question."
        result = self.solve("Add two and three.", [
            ("print(2)", f"REPAIR | {note}"), ("print(2 + 3)", "ACCEPT")], output="answer.txt")
        self.assertEqual((result.status, result.final_output), ("ok", "5"))
        self.assertEqual(Path(result.artifact).read_text().strip(), "5")
        trace = [json.loads(line) for line in Path(P.trace_path).read_text().splitlines()]
        plans = [e["request"]["messages"] for e in trace if e.get("event") == "model_requested" and e["role"] == "plan"]
        self.assertNotIn(note, plans[0][-1]["content"])
        self.assertIn(note, plans[1][-1]["content"])
        reviews = [e["request"] for e in trace if e.get("event") == "model_requested" and e["role"] == "quality_review"]
        evidence = json.loads(reviews[1]["messages"][-1]["content"])["worker_results"]
        self.assertNotIn(note, "\n".join(evidence))
        self.assertEqual(sum(e["event"] == "published" for e in trace), 1)

    def test_combined_repair_and_cached_result(self):
        shard = Path(P.resources_dir) / "input"
        shard.mkdir()
        (shard / "values.csv").write_text("value,value,value_2\n7,13,19\n")
        goal = "Sum every numeric cell in the first data row of values.csv."
        correct = "print(sum(load_table('values.csv')[0].values()))"
        result = self.solve(goal, [("print(7)", "REPAIR | Count every column."), (correct, "ACCEPT")],
                            resources="input")
        self.assertEqual((result.status, result.final_output), ("ok", "39"))
        hit = self.solve(goal, [], resources="input")
        self.assertEqual((hit.final_output, hit.origin_run_id, hit.model_calls), ("39", result.run_id, 0))

    def test_second_repair_stops(self):
        result = self.solve("Add two and three.", [("print(2)", "REPAIR | Include the second operand.")] * 2,
                            output="answer.txt")
        self.assertEqual(result.status, "insufficient_evidence")
        self.assertIsNone(result.artifact)
        self.assertEqual(list(Path(P.workproducts_dir).rglob("answer.txt")), [])


if __name__ == "__main__":
    unittest.main()
