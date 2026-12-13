from config.runtime import *
from html import unescape

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "has", "have", "how", "in", "is", "it", "of", "on", "or",
    "that", "the", "their", "there", "these", "this", "to", "was", "were",
    "what", "when", "where", "which", "who", "why", "with",
}

def strip_model_markup(raw: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S | re.I)
    return re.sub(r"^\s*```[^\n]*$", "", text, flags=re.M).strip()

def clean_html(raw: str) -> str:
    cleaned = re.sub(
        r"<(head|script|style|noscript|nav|header|footer|aside|svg)[^>]*>.*?</\1>",
        " ",
        raw or "",
        flags=re.S | re.I,
    )
    return " ".join(unescape(re.sub(r"<[^>]+>|<[^>]*$", " ", cleaned)).split())

def chunk_text(text: str, size: int = 500) -> list[str]:
    clean = re.sub(r"\r\n?", "\n", text or "").strip()
    if not clean:
        return []
    chunks, buf = [], ""
    for para in re.split(r"\n{2,}", clean):
        para = " ".join(para.split())
        if not para:
            continue
        if len(para) > size:
            if buf:
                chunks.append(buf)
                buf = ""
            step = max(200, size - 80)
            chunks.extend(para[i:i + size] for i in range(0, len(para), step))
        elif buf and len(buf) + 1 + len(para) > size:
            chunks.append(buf)
            buf = para
        else:
            buf = f"{buf} {para}".strip()
    if buf:
        chunks.append(buf)
    return chunks

def rank_passages(query: str, passages: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    raw_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    terms = (raw_terms - STOPWORDS) or raw_terms
    if not terms or len(passages) <= 1:
        return passages
    docs = [re.findall(r"[a-z0-9]+", f"{title} {body}".lower()) for _, title, body in passages]
    avgdl = (sum(len(d) for d in docs) / len(docs)) or 1.0
    df = {t: sum(1 for d in docs if t in d) for t in terms}
    scored = []
    for idx, (passage, doc) in enumerate(zip(passages, docs)):
        dl = len(doc) or 1
        score = sum(
            math.log((len(docs) - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            * (tf * 2.2)
            / (tf + 1.2 * (0.25 + 0.75 * dl / avgdl))
            for t in terms
            if (tf := doc.count(t))
        )
        scored.append((score, -idx, passage))
    return [p for _, _, p in sorted(scored, reverse=True)]

def pack_passages(ranked: list[tuple[str, str, str]], max_chars: int, route: str | None = None, strip_fragment: bool = False) -> tuple[str, list]:
    snippets, sources, seen_src, seen_lines, total = [], [], set(), set(), 0
    for url, title, body in ranked:
        rid = url.partition("#")[0] if strip_fragment else url
        line = f"<{source_label(url)}> {title}: {body}"
        if line in seen_lines:
            continue
        if total + len(line) > max_chars:
            if snippets:
                continue
            line = line[:max_chars]
        seen_lines.add(line)
        if rid not in seen_src:
            seen_src.add(rid)
            sources.append({"route": route, "url": url} if route else url)
        snippets.append(line)
        total += len(line)
    return "\n".join(snippets), sources

def allocate_blocks(blocks: list[str], max_chars: int) -> list[int]:
    if not blocks:
        return []
    caps, pending, remaining = [0] * len(blocks), set(range(len(blocks))), max_chars
    while pending:
        share = remaining // len(pending)
        small = [i for i in pending if len(blocks[i]) <= share]
        if not small:
            for i in pending:
                caps[i] = share
            break
        for i in small:
            caps[i] = len(blocks[i])
            remaining -= caps[i]
            pending.remove(i)
    return caps
