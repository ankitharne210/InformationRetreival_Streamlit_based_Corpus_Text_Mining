"""
crawler.py
Polite BFS web crawler satisfying assignment requirement B:
  ✔ configurable crawl depth
  ✔ multiple seed URLs
  ✔ duplicate URL handling (visited-set)
  ✔ duplicate document handling (content-hash set)
  ✔ metadata (url, title, depth, fetch-time, link-count) stored SEPARATELY
    from document content (two distinct return structures)
"""

import hashlib
import time
from collections import deque
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

HEADERS = {"User-Agent": "IR-Assignment2-Crawler/1.0 (educational)"}


def _visible_text(soup: BeautifulSoup) -> str:
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header"]):
        tag.decompose()
    return " ".join(soup.get_text(separator=" ").split())


def _same_domain(url: str, allowed: set) -> bool:
    return not allowed or any(d in urlparse(url).netloc.lower() for d in allowed)


def crawl(
    seed_urls,
    max_depth: int = 1,
    max_pages: int = 30,
    restrict_domain: bool = True,
    delay: float = 0.3,
    timeout: int = 10,
    progress_cb=None,
):
    """
    Returns
    -------
    documents : list[dict]  – {doc_id, text, title, source, depth}
    metadata  : list[dict]  – {doc_id, url, depth, status, fetched_at, n_outlinks}
                              (stored separately from text content)
    stats     : dict        – crawl-summary counters
    """
    if isinstance(seed_urls, str):
        seed_urls = [seed_urls]
    seed_urls = [u.strip() for u in seed_urls if u.strip()]

    allowed_domains = set()
    if restrict_domain:
        allowed_domains = {urlparse(u).netloc.lower() for u in seed_urls}

    visited_urls: set = set()
    seen_hashes: set = set()
    queue: deque = deque([(u, 0) for u in seed_urls])

    documents, metadata = [], []
    dup_url = dup_content = errors = 0
    counter = 0

    while queue and len(documents) < max_pages:
        url, depth = queue.popleft()

        if url in visited_urls:
            dup_url += 1
            continue
        visited_urls.add(url)

        try:
            r = requests.get(url, headers=HEADERS, timeout=timeout)
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "html.parser")
            text = _visible_text(soup)
            title = (soup.title.string.strip()
                     if soup.title and soup.title.string else url)

            chash = hashlib.md5(text.strip().lower().encode()).hexdigest()
            if chash in seen_hashes:
                dup_content += 1
                metadata.append({"doc_id": None, "url": url, "depth": depth,
                                  "status": "duplicate_content", "n_outlinks": 0,
                                  "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S")})
                continue
            seen_hashes.add(chash)

            doc_id = f"web_{counter}"
            counter += 1
            documents.append({"doc_id": doc_id, "text": text,
                               "title": title, "source": url, "depth": depth})

            outlinks = []
            if depth < max_depth:
                for a in soup.find_all("a", href=True):
                    link = urljoin(url, a["href"])
                    if (link.startswith("http")
                            and link not in visited_urls
                            and _same_domain(link, allowed_domains)):
                        outlinks.append(link)
                        queue.append((link, depth + 1))

            metadata.append({"doc_id": doc_id, "url": url, "depth": depth,
                              "status": "ok", "n_outlinks": len(outlinks),
                              "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S")})

            if progress_cb:
                progress_cb(len(documents), max_pages, url)
            time.sleep(delay)

        except Exception as exc:
            errors += 1
            metadata.append({"doc_id": None, "url": url, "depth": depth,
                              "status": f"error: {exc}", "n_outlinks": 0,
                              "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S")})

    stats = {
        "pages_fetched": len(documents),
        "urls_visited": len(visited_urls),
        "duplicate_urls_skipped": dup_url,
        "duplicate_content_skipped": dup_content,
        "errors": errors,
    }
    return documents, metadata, stats
