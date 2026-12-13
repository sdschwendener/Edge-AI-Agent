from config.runtime import *
from config.context import clean_html
from urllib.parse import quote, quote_plus, urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

class DDGBackend:
    prompt      = "Generate 1 to 3 concise web search queries to verify the user's question. Output ONLY the queries, one per line, no numbering or quotes."
    max_workers = 1
    delay       = 0.5

    def fetch(self, query: str, max_results: int, timeout: int) -> list[dict]:
        from ddgs import DDGS
        from ddgs.exceptions import DDGSException
        with DDGS(timeout=timeout) as ddgs:
            try:
                rows = ddgs.text(query, max_results=max_results) or []
            except DDGSException as exc:
                if "no results" in str(exc).lower():
                    return []
                raise
        return [{"id": r["href"].split("#", 1)[0],
                 "title": r.get("title", ""),
                 "body": r.get("body", ""),
                 "source": r["href"]}
                for r in rows if r.get("href")]

class WikiBackend:
    prompt      = DDGBackend.prompt
    max_workers = 2
    delay       = 0.0

    def fetch(self, query: str, max_results: int, timeout: int) -> list[dict]:
        params = urlencode({"action": "query", "list": "search", "srsearch": query, "srlimit": max_results, "format": "json", "utf8": 1})
        req = Request(f"https://en.wikipedia.org/w/api.php?{params}", headers={"User-Agent": "AgenticSystem/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read(131072).decode("utf-8", errors="ignore")).get("query", {}).get("search", [])
        results = []
        for item in items:
            title = item.get("title", "").strip()
            snippet = clean_html(item.get("snippet", ""))
            if not title or not snippet:
                continue
            url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            results.append({"id": url, "title": f"{title} - Wikipedia", "body": snippet, "source": url})
        return results

class GoogleNewsRSSBackend:
    prompt      = DDGBackend.prompt
    max_workers = 2
    delay       = 0.0

    def fetch(self, query: str, max_results: int, timeout: int) -> list[dict]:
        url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
        req = Request(url, headers={"User-Agent": "Mozilla/5.0 AgenticSystem/1.0"})
        with urlopen(req, timeout=timeout) as resp:
            root = ET.fromstring(resp.read(131072))
        results = []
        for item in root.findall("./channel/item")[:max_results]:
            link = (item.findtext("link") or "").strip()
            title = clean_html(item.findtext("title") or "")
            desc = clean_html(item.findtext("description") or "")
            pub = (item.findtext("pubDate") or "").strip()
            body = f"{pub} · {desc or title}".strip(" ·")
            if link and body:
                results.append({"id": link.split("#", 1)[0], "title": title, "body": body, "source": link})
        return results

class FallbackBackend:
    def __init__(self, backends: list):
        if not backends:
            raise ValueError("At least one search backend is required")
        self.backends    = list(backends)
        self.prompt      = getattr(backends[0], "prompt", DDGBackend.prompt)
        self.max_workers = getattr(backends[0], "max_workers", 1)
        self.delay       = getattr(backends[0], "delay", 0.0)

    def fetch(self, query: str, max_results: int, timeout: int) -> list[dict]:
        first_err, saw_ok = None, False
        for backend in self.backends:
            try:
                rows = backend.fetch(query, max_results, timeout) or []
                saw_ok = True
                if rows:
                    return rows
            except Exception as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None and not saw_ok:
            raise first_err
        return []
