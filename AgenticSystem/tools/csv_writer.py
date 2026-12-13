import csv
import json


def _unbox(value):
    while isinstance(value, list) and len(value) == 1:
        value = value[0]
    return value


def _csv_record(row, width):
    if not isinstance(row, list):
        return None
    while len(row) == 1 and isinstance(row[0], list):
        row = row[0]
    if len(row) == width:
        cells = [_unbox(cell) for cell in row]
        if not any(isinstance(cell, (dict, list)) for cell in cells):
            return cells
    return None


def normalize_table_text(text: str) -> str:
    """Remove redundant singleton arrays while preserving CSV record and column boundaries."""
    payload = json.loads(text)
    data = _unbox(payload)
    if not isinstance(data, dict) or not isinstance(data.get("columns"), list):
        return text
    rows = data.get("rows")
    if not isinstance(rows, list):
        return text
    # First honor the original row boundaries. A singleton may also enclose the whole table.
    for candidate in (rows, _unbox(rows)):
        if isinstance(candidate, list):
            records = [_csv_record(row, len(data["columns"])) for row in candidate]
            if all(record is not None for record in records):
                if data is payload and records == rows:
                    return text
                data["rows"] = records
                return json.dumps(data, ensure_ascii=False)
    return text


def write_csv(stream, table: dict) -> None:
    rows = [table["columns"], *[["" if v is None else str(v) for v in row] for row in table["rows"]]]
    csv.writer(stream).writerows(rows)
    stream.seek(0)
    if list(csv.reader(stream)) != rows:
        raise ValueError("CSV readback failed")
