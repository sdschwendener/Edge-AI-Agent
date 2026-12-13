from config.runtime import *
from config.context import clean_html, chunk_text, rank_passages, pack_passages
from urllib.parse import quote
import base64

DOC_EXTS   = {".txt", ".md", ".html", ".htm", ".pdf", ".docx", ".pptx"}
TABLE_EXTS = {".csv", ".tsv", ".xlsx", ".json", ".jsonl"}
MAX_RESOURCE_FILES = 32
MAX_RESOURCE_BYTES = 25 * 1024 * 1024

def resolve_resource_dir(shard: str, base_dir: str | None = None) -> Path:
    root = Path(P.resources_dir if base_dir is None else base_dir).resolve()
    if not isinstance(shard, str) or not shard.strip() or Path(shard.strip()).is_absolute():
        raise ValueError(f"Invalid resource shard path: {shard}")
    rel = Path(shard.strip())
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Resource path escapes {root.name}: {shard}") from exc
    if target == root or not target.is_dir():
        raise ValueError(f"Resource shard directory not found: {shard}")
    return target

def _coerce_cell(val):
    if val is None or isinstance(val, (bool, int)):
        return val
    if isinstance(val, float):
        return None if (math.isnan(val) or math.isinf(val)) else val
    if hasattr(val, "isoformat"):
        return val.isoformat()
    s = str(val).strip()
    if not s or (len(s) > 1 and s[0] == "0" and s[1].isdigit()):
        return s
    if re.fullmatch(r"[+-]?\d+", s):
        return int(s)
    return float(s) if re.fullmatch(r"[+-]?\d+\.\d+", s) else s

def _ocr_png(png_bytes: bytes, ocr_url: str) -> str:
    client = OpenAI(base_url=ocr_url, api_key=P.api_key, timeout=P.llm_timeout)
    b64 = base64.b64encode(png_bytes).decode("ascii")
    res = complete(client, "ocr",
        model=P.ocr_model, temperature=0.0, max_tokens=2048,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": "Text Recognition:"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]}],
    )
    return (first_choice(res).message.content or "").strip()

def _parse_doc_sections(fpath: Path, rel: str, ocr_url: str) -> tuple[list[tuple[str, str]], bool]:
    ext, size, ocr_failed = fpath.suffix.lower(), max(P.max_chars, 500), False
    raw_sections = []
    if ext in {".txt", ".md", ".json"}:
        raw_sections.append(("", fpath.read_text(encoding="utf-8", errors="ignore")))
    elif ext in {".html", ".htm"}:
        raw_sections.append(("", clean_html(fpath.read_text(encoding="utf-8", errors="ignore"))))
    elif ext == ".pdf":
        try:
            import fitz
            with fitz.open(fpath) as doc:
                for i, page in enumerate(doc, 1):
                    txt, loc = page.get_text("text").strip(), f"p{i}"
                    if len(txt) < 80 or (bool(getattr(page, "get_images", lambda: [])()) and len(txt) < 250):
                        if ocr_url:
                            try:
                                txt, loc = _ocr_png(page.get_pixmap(dpi=150).tobytes("png"), ocr_url), f"p{i}[OCR]"
                            except Exception as exc:
                                ocr_failed, txt = True, ""
                                event("ocr_page_error", file=rel, page=i, error=str(exc))
                        else:
                            event("sparse_page_skipped", file=rel, page=i)
                    if txt:
                        raw_sections.append((loc, txt))
        except ImportError:
            from pypdf import PdfReader
            for i, page in enumerate(PdfReader(str(fpath)).pages, 1):
                txt = (page.extract_text() or "").strip()
                if len(txt) < 50:
                    event("sparse_page_skipped", file=rel, page=i)
                if txt:
                    raw_sections.append((f"p{i}", txt))
    elif ext == ".docx":
        import docx
        doc = docx.Document(str(fpath))
        parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        for tbl in doc.tables:
            parts.extend(" | ".join(c.text.strip() for c in row.cells) for row in tbl.rows)
        raw_sections.append(("", "\n\n".join(parts)))
    elif ext == ".pptx":
        from pptx import Presentation
        for i, slide in enumerate(Presentation(str(fpath)).slides, 1):
            parts = []
            for shape in slide.shapes:
                if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                    parts.append(shape.text_frame.text.strip())
                if getattr(shape, "has_table", False):
                    parts.extend(" | ".join(c.text.strip() for c in row.cells) for row in shape.table.rows)
            if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
                note = slide.notes_slide.notes_text_frame.text.strip()
                if note:
                    parts.append(f"Notes: {note}")
            if parts:
                raw_sections.append((f"s{i}", "\n\n".join(parts)))
    return [(loc, c) for loc, text in raw_sections for c in chunk_text(text, size=size)], ocr_failed

def _dedup_headers(raw_headers) -> list[str]:
    names = [str(h).strip() if h is not None and str(h).strip() else f"col_{i}"
             for i, h in enumerate(raw_headers, 1)]
    reserved = set(names)
    headers, seen = [], {}
    for name in names:
        count = seen.get(name, 0) + 1
        while count > 1 and f"{name}_{count}" in reserved:
            count += 1
        seen[name] = count
        headers.append(name if count == 1 else f"{name}_{count}")
    return headers

def _parse_table_file(fpath: Path, warnings=None) -> dict[str, tuple[list[str], list[dict]]]:
    ext = fpath.suffix.lower()
    if ext in {".csv", ".tsv"}:
        with open(fpath, encoding="utf-8-sig", errors="replace", newline="") as stream:
            raw = [r for r in csv.reader(stream, delimiter="\t" if ext == ".tsv" else ",") if any(c.strip() for c in r)]
        if not raw:
            return {}
        headers = _dedup_headers(raw[0])
        if warnings is not None and any(len(row) > len(headers) for row in raw[1:]):
            warnings.append(f"{fpath.name}: ignored cells beyond the header width")
        return {"": (headers, [{h: _coerce_cell(r[i] if i < len(r) else "") for i, h in enumerate(headers)} for r in raw[1:]])}
    if ext == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(str(fpath), read_only=True, data_only=True)
        out = {}
        try:
            for name in wb.sheetnames:
                raw = [list(r) for r in wb[name].iter_rows(values_only=True) if any(v is not None and str(v).strip() for v in r)]
                if not raw:
                    continue
                headers = _dedup_headers(raw[0])
                out[name] = (headers, [{h: _coerce_cell(r[i] if i < len(r) else None) for i, h in enumerate(headers)} for r in raw[1:]])
        finally:
            wb.close()
        return out
    if ext == ".jsonl":
        rows = []
        skipped = 0
        for line in fpath.read_text(encoding="utf-8", errors="ignore").splitlines():
            try:
                rec = json.loads(line) if line.strip() else None
            except json.JSONDecodeError:
                rec = None
            if isinstance(rec, dict):
                rows.append({k: _coerce_cell(v) for k, v in rec.items()})
            elif line.strip():
                skipped += 1
        if skipped and warnings is not None:
            warnings.append(f"{fpath.name}: skipped {skipped} invalid JSONL records")
        return {"": (list(dict.fromkeys(k for r in rows for k in r)), rows)} if rows else {}
    data = json.loads(fpath.read_text(encoding="utf-8", errors="ignore"))
    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        rows = [{k: _coerce_cell(v) for k, v in r.items()} for r in data]
        return {"": (list(dict.fromkeys(k for r in rows for k in r)), rows)}
    if isinstance(data, dict) and isinstance(data.get("columns"), list) and isinstance(data.get("rows"), list):
        headers = _dedup_headers(data["columns"])
        return {"": (headers, [{h: _coerce_cell(r[i] if i < len(r) else None) for i, h in enumerate(headers)} for r in data["rows"] if isinstance(r, list)])}
    return {}

def load_resource_shard(shard: str, base_dir: str | None = None, cache_path: str | None = None, ocr_url: str = "", cache: JSONLCache | None = None) -> dict:
    root = Path(P.resources_dir if base_dir is None else base_dir).resolve()
    shard_dir = resolve_resource_dir(shard, str(root))
    shard_rel = shard_dir.relative_to(root).as_posix()
    files = []
    for fpath in sorted(shard_dir.rglob("*")):
        rel_parts = fpath.relative_to(shard_dir).parts
        if fpath.is_dir() or any(p.startswith(".") or p.startswith("~$") for p in rel_parts):
            continue
        resolved = fpath.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Symlink escapes {root.name}: {fpath.name}") from exc
        if fpath.suffix.lower() not in (DOC_EXTS | TABLE_EXTS):
            continue
        if resolved.stat().st_size > MAX_RESOURCE_BYTES:
            raise ValueError(f"Resource file exceeds size limit: {fpath.name}")
        files.append((fpath.relative_to(shard_dir).as_posix(), resolved))
    if not files or len(files) > MAX_RESOURCE_FILES:
        raise ValueError(f"Expected 1 to {MAX_RESOURCE_FILES} supported resource files in {shard_rel}")

    cache = cache if cache is not None else JSONLCache(P.resource_cache if cache_path is None else cache_path, key_field="cache_key")
    chunks, tables, doc_notes, table_notes, digest_items = [], {}, [], [], []
    warnings = []
    for rel, fpath in files:
        fhash = sha256(fpath.read_bytes()).hexdigest()
        digest_items.append([rel, fhash])
        uri_base = f"res://{quote(f'{shard_rel}/{rel}', safe='/')}"
        ext = fpath.suffix.lower()
        try:
            parsed_table = _parse_table_file(fpath, warnings) if ext in TABLE_EXTS else {}
            if parsed_table:
                sheets = list(parsed_table)
                first_cols, first_rows = parsed_table[sheets[0]]
                tables[rel] = first_rows
                for sname, (_, rows) in parsed_table.items():
                    if sname:
                        tables[f"{rel}::{sname}"] = rows
                sample = [{k: (v[:40] + "…" if isinstance(v, str) and len(v) > 40 else v) for k, v in r.items()} for r in first_rows[:2]]
                sample_s = str(sample)[:180] + ("…" if len(str(sample)) > 180 else "")
                info = ", ".join(f"{s}({len(parsed_table[s][1])}r:{parsed_table[s][0]})" for s in sheets) if len(sheets) > 1 else f"{len(first_rows)} rows; cols={first_cols}"
                table_notes.append(f"{rel} ({info}; sample={sample_s})")
                continue
            ckey = f"{fhash}::{max(P.max_chars, 500)}::{bool(ocr_url)}"
            hit = cache.get(ckey)
            if hit and isinstance(hit.get("sections"), list):
                sections = [tuple(s) for s in hit["sections"]]
            else:
                sections, ocr_failed = _parse_doc_sections(fpath, rel, ocr_url)
                if ocr_failed:
                    warnings.append(f"{rel}: incomplete OCR")
                if sections and not ocr_failed:
                    cache.append({"cache_key": ckey, "file": rel, "sections": [list(s) for s in sections]})
            if sections:
                for loc, body in sections:
                    uri = f"{uri_base}#{loc}" if loc else uri_base
                    title = f"{rel} ({loc})" if loc else rel
                    chunks.append((uri, title, body))
                doc_notes.append(f"{rel} ({len(sections)} chunks)")
            else:
                warnings.append(f"{rel}: no readable content")
        except Exception as exc:
            warnings.append(f"{rel}: unable to parse ({type(exc).__name__})")
            event("resource_parse_error", file=rel, error=str(exc))

    if not chunks and not tables:
        raise ValueError(f"No readable content found in resource shard: {shard_rel}")
    lines = [f"Attached local resources ({root.name}/{shard_rel}):"]
    if doc_notes:
        lines.append("- DOCS: " + ", ".join(doc_notes))
    if table_notes:
        lines.append("- TABLES (use load_table(name, sheet=None) in PYTHON): " + "; ".join(table_notes))
    shard_hash = sha256(json.dumps([shard_rel, digest_items, bool(ocr_url)]).encode()).hexdigest()
    return {"warnings": warnings, "shard": shard_rel, "shard_hash": shard_hash, "chunks": chunks, "tables": tables, "manifest": "\n".join(lines)[:min(2400, max(900, P.max_context_chars // 2))]}

def make_docs_worker(chunks: list[tuple[str, str, str]]):
    def _docs(task: str, ctx: str = "", use_cache: bool = True) -> StepResult:
        output, sources = pack_passages(rank_passages(task, chunks), P.max_context_chars, route="RESOURCE")
        return StepResult(output=output, sources=sources, meta={"chunks": len(output.splitlines()) if output else 0})
    return _docs
