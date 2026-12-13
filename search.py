"""The agent's one tool: search academic papers.

Tries three free sources in order: OpenAlex, Semantic Scholar, then arXiv (no key ever needed).
A source that rate-limits us (HTTP 429) is skipped for a few minutes, so a busy API doesn't stall the demo.
"""
import hashlib
import os
import re
import time
import xml.etree.ElementTree as ET

import requests
from dotenv import load_dotenv

load_dotenv()

OPENALEX = "https://api.openalex.org/works"
S2 = "https://api.semanticscholar.org/graph/v1/paper/search"
ARXIV = "https://export.arxiv.org/api/query"

COOLDOWN = 300  # seconds to skip a source after it rate-limits us
_blocked_until = {}  # source url -> time it may be tried again


class SearchRateLimited(RuntimeError):
    pass


def short_id(source_id):
    """An 8-character id the LLM can cite, e.g. [ab12cd34]."""
    return hashlib.md5(source_id.encode()).hexdigest()[:8]


def rebuild_abstract(inverted_index):
    """OpenAlex stores abstracts as {word: [positions]}; turn that back into text."""
    if not inverted_index:
        return ""
    positions = [(pos, word) for word, poss in inverted_index.items() for pos in poss]
    return " ".join(word for _, word in sorted(positions))


def get(url, params, headers=None):
    """GET with a couple of quick retries. Returns the response, or None on failure / rate limit."""
    if time.time() < _blocked_until.get(url, 0):
        return None
    for attempt in range(2):
        try:
            r = requests.get(url, params=params, headers=headers or {}, timeout=20)
        except requests.RequestException:
            time.sleep(2)
            continue
        if r.status_code == 429:  # rate limited: one short wait, then give up on this source for a while
            time.sleep(2)
            continue
        return r if r.ok else None
    _blocked_until[url] = time.time() + COOLDOWN
    return None


def search_openalex(query, limit):
    params = {
        "search": query,
        "per-page": limit,
        "filter": "has_abstract:true",
        "select": "id,title,publication_year,abstract_inverted_index",
    }
    if os.getenv("OPENALEX_API_KEY"):  # free key from https://openalex.org/settings/api
        params["api_key"] = os.getenv("OPENALEX_API_KEY")
    if os.getenv("CONTACT_EMAIL"):  # optional: OpenAlex gives faster service with an email
        params["mailto"] = os.getenv("CONTACT_EMAIL")
    r = get(OPENALEX, params)
    papers = []
    for w in (r.json() if r else {}).get("results", []):
        abstract = rebuild_abstract(w.get("abstract_inverted_index"))
        if abstract and w.get("title"):
            papers.append({"id": short_id(w["id"]), "title": w["title"], "year": w.get("publication_year"), "abstract": abstract})
    return papers


def search_s2(query, limit):
    headers = {"x-api-key": os.getenv("S2_API_KEY")} if os.getenv("S2_API_KEY") else {}
    r = get(S2, {"query": query, "limit": limit, "fields": "paperId,title,year,abstract"}, headers)
    return [
        {"id": short_id(p["paperId"]), "title": p["title"], "year": p.get("year"), "abstract": p["abstract"]}
        for p in (r.json() if r else {}).get("data", [])
        if p.get("abstract")
    ]


STOP = {"a", "an", "and", "the", "of", "in", "on", "for", "to", "with", "by", "or", "is", "are", "how", "what", "does"}


def search_arxiv(query, limit):
    words = [w for w in re.findall(r"[A-Za-z0-9-]+", query.lower()) if w not in STOP][:6]
    if not words:
        return []
    params = {"search_query": " AND ".join(f"all:{w}" for w in words), "max_results": limit, "sortBy": "relevance"}
    r = get(ARXIV, params)
    if not r:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers = []
    for e in ET.fromstring(r.content).findall("a:entry", ns):
        title = " ".join((e.findtext("a:title", "", ns)).split())
        abstract = " ".join((e.findtext("a:summary", "", ns)).split())
        if title and abstract:
            papers.append({
                "id": short_id(e.findtext("a:id", "", ns)),
                "title": title,
                "year": (e.findtext("a:published", "", ns) or "")[:4] or None,
                "abstract": abstract,
            })
    return papers


def search_papers(query, limit=8):
    """Return papers with an abstract: id (short), title, year, abstract."""
    papers = search_openalex(query, limit) or search_s2(query, limit) or search_arxiv(query, limit)
    if not papers and all(time.time() < _blocked_until.get(u, 0) for u in (OPENALEX, S2, ARXIV)):
        raise SearchRateLimited(
            "Paper search is rate limited by every source (OpenAlex, Semantic Scholar, arXiv). "
            "Wait a few minutes, or add a free OPENALEX_API_KEY to .env (https://openalex.org/settings/api)."
        )
    return papers


if __name__ == "__main__":
    for q in ["retrieval augmented generation hallucination", "CRISPR off-target effects", "remote work productivity"]:
        papers = search_papers(q)
        print(f"\n{q}: {len(papers)} papers")
        for p in papers[:3]:
            print(f"  [{p['id']}] {p['title']} ({p['year']})")
