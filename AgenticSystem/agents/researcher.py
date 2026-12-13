from config.runtime import *
from config.apis import DDGBackend
from config.context import STOPWORDS, clean_html, chunk_text, rank_passages, pack_passages, strip_model_markup
from urllib.request import Request, urlopen

_rank_passages = rank_passages

class Researcher:
    def __init__(self, backend=None):
        self.backend           = backend or DDGBackend()
        self.url               = P.researcher_url
        self.api_key           = P.api_key
        self.model             = P.researcher_model
        self.max_results       = P.max_results
        self.max_queries       = P.max_queries
        self.max_chars         = P.max_chars
        self.max_context_chars = P.max_context_chars
        self.deep_read_urls    = P.deep_read_urls
        self.http_timeout      = P.http_timeout
        self.search_timeout    = P.search_timeout
        self.llm_timeout       = P.llm_timeout
        self.retries           = P.retries
        self.temp              = 0.0
        self.max_tokens        = max(75, 25 * P.max_queries)
        self.think             = False
        self._cache            = JSONLCache(P.search_cache, key_field="cache_key")
        self.client            = OpenAI(base_url=self.url, api_key=self.api_key, timeout=self.llm_timeout)

    def make_queries(self, question: str, feedback: str = "") -> list[str]:
        prompt = self.backend.prompt.replace("1 to 3", f"1 to {self.max_queries}")
        user = f"{question}\nNote: {feedback}" if feedback else question
        try:
            res = complete(self.client, "queries",
                model=self.model, messages=[{"role": "system", "content": f"Today: {time.strftime('%Y-%m-%d')}. {prompt}"}, {"role": "user", "content": user}],
                temperature=self.temp, max_tokens=max(self.max_tokens, 25 * self.max_queries), **model_options(self.url, self.think),)
            raw = strip_model_markup(first_choice(res).message.content or "")
            lines = [re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", l.strip()).strip(" \"'") for l in raw.splitlines() if l.strip()]
            queries = list(dict.fromkeys(q for q in lines if q))[:self.max_queries]
            if not queries:
                raise ValueError("Query generator returned no queries")
            return queries
        except APIError as exc:
            raise ValueError("Query generation failed") from exc

    def _fetch(self, q: str, use_cache: bool = True) -> list[dict]:
        ckey = f"{q.strip().lower()}::{self.max_results}"
        hit = self._cache.get(ckey, P.cache_ttl) if use_cache else None
        if hit and hit.get("results"):
            return hit["results"]
        for attempt in range(self.retries + 1):
            try:
                if getattr(self.backend, "delay", 0):
                    time.sleep(self.backend.delay)
                res = self.backend.fetch(q, self.max_results, self.http_timeout) or []
                if res:
                    self._cache.append({"cache_key": ckey, "query": q, "results": res, "limit": self.max_results})
                    return res
                if attempt < self.retries:
                    time.sleep(attempt + 1)
            except Exception as e:
                if attempt == self.retries:
                    raise RuntimeError("Search request failed") from e
                time.sleep(attempt + 1)
        return []

    def _read_url(self, url: str, query: str, deadline: float) -> list[str]:
        if not url.startswith(("http://", "https://")):
            return []
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0 AgenticSystem/1.0"})
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return []
            with urlopen(req, timeout=min(self.http_timeout, remaining)) as resp:
                if "text" not in resp.headers.get("Content-Type", "").lower():
                    return []
                raw = resp.read(131072).decode("utf-8", errors="ignore")
            chunks = [c for c in chunk_text(clean_html(raw), size=max(self.max_chars, 400)) if len(c) > 40]
            if query and len(chunks) > 3:
                chunks = [c for _, _, c in rank_passages(query, [(url, "", c) for c in chunks])[:3]]
            return chunks[:3]
        except Exception:
            return []

    def search(self, queries: list[str], use_cache: bool = True, question: str = "") -> tuple[str, list[str]]:
        workers = max(1, min(len(queries), getattr(self.backend, "max_workers", 4)))
        pool = ThreadPoolExecutor(max_workers=workers)
        deadline = time.monotonic() + self.search_timeout
        try:
            futs = [pool.submit(self._fetch, q, use_cache) for q in queries]
            batches, failures = [], []
            for f in futs:
                try:
                    batches.append(f.result(timeout=max(0.0, deadline - time.monotonic())))
                except Exception as e:
                    failures.append(e)
            if failures and not any(batches):
                raise RuntimeError("Search failed before returning usable results") from failures[0]
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        passages, seen = [], set()
        for batch in batches:
            for r in batch:
                url = r.get("source") or r.get("id") or ""
                rid = url.partition("#")[0]
                body = " ".join((r.get("body") or "").split())[:self.max_chars]
                if not rid or rid in seen or not body:
                    continue
                seen.add(rid)
                passages.append((url, (r.get("title") or "")[:100].strip(), body))
        rank_query = question or " ".join(queries)
        ranked = rank_passages(rank_query, passages)
        if self.deep_read_urls > 0 and ranked:
            extra = [(url, title, chunk) for url, title, _ in ranked[:self.deep_read_urls] for chunk in self._read_url(url, rank_query, deadline)]
            if extra:
                ranked = rank_passages(rank_query, [*ranked, *extra])
        return pack_passages(ranked, self.max_context_chars, strip_fragment=True)

    def run(self, question: str, feedback: str = "", use_cache: bool = True) -> ResearchResult:
        queries = self.make_queries(question, feedback)
        context, sources = self.search(queries, use_cache=use_cache, question=question)
        event("evidence_collected", queries=queries, context=context, sources=sources)
        return ResearchResult(queries=queries, context=context, sources=sources)

    def __call__(self, state: AgentState) -> dict:
        return self.run(state["evidence"]).model_dump()
