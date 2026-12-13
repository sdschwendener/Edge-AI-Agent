import json
import unittest

from config.orchestrator import _csv_table_text, _parse_table


def wrap(value, depth):
    for _ in range(depth):
        value = [value]
    return value


class CsvWrapperTests(unittest.TestCase):
    def test_table_row_and_cell_wrappers_preserve_records(self):
        examples = [
            (["total"], [[10]]),
            (["name"], [["one"], ["two"], ["[literal brackets]"]]),
            (["item", "delta"], [["A", 3], ["B", -3]]),
            (["empty", "flag", "label"], [[None, False, 'a,"b"\nc']]),
            (["total"], []),
        ]
        for headers, rows in examples:
            for depth in (0, 1, 3, 16, 64):
                with self.subTest(headers=headers, depth=depth):
                    inner = [wrap([wrap(cell, depth) for cell in row], depth) for row in rows]
                    table = {"columns": headers, "rows": wrap(inner, depth)}
                    text = json.dumps(wrap(table, depth), indent=2)
                    output = _csv_table_text(text)
                    self.assertEqual(_parse_table(output, headers, "", {})["rows"], rows)
                    self.assertEqual(_csv_table_text(output), output)
                    if depth == 0:
                        self.assertEqual(output, text)

    def test_invalid_shapes_cannot_reassign_or_discard_values(self):
        for rows in ([[1, 2], [3]], [[1, [2, 3]]], [[{"key": 1}, 2]], [1, 2, 3], [[1, 2, 3, 4]]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                text = json.dumps({"columns": ["a", "b"], "rows": wrap(rows, 3)})
                _parse_table(_csv_table_text(text), ["a", "b"], "", {})


if __name__ == "__main__":
    unittest.main()
