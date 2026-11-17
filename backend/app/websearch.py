"""Optional internet source discovery.

The module is independent from local retrieval.  It respects robots.txt, never
bypasses access controls, caches fetched pages in SQLite, and reports provider
and access status so results can never imply the whole internet was checked.
"""

from __future__ import annotations

import html
import logging
import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Protocol
from urllib.parse import urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpx

from .config import Settings, get_settings

logger = logging.getLogger(__name__)

_ROBOTS_CACHE: dict[str, RobotFileParser | None] = {}


@dataclass
class SearchHit:
    title: str
    url: str
    snippet: str = ""
    provider: str = "unknown"

    def as_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "snippet": self.snippet,
            "provider": self.provider,
        }


@dataclass
class WebPage:
    url: str
    title: str | None
    text: str | None
    status: str
    error: str | None = None
    metadata: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "url": self.url,
            "title": self.title,
            "text": self.text,
            "status": self.status,
            "error": self.error,
            "metadata": self.metadata,
        }


class SearchProvider(Protocol):
    name: str

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        ...


class NullSearchProvider:
    name = "none"

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        return []


class OpenAlexProvider:
    """Academic source discovery through the public OpenAlex API."""

    name = "openalex"
    endpoint = "https://api.openalex.org/works"

    def __init__(self, timeout: float = 12.0) -> None:
        self.timeout = timeout
        self.mailto = os.environ.get("OPENALEX_MAILTO")

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        params = {
            "search": query[:500],
            "per-page": min(max(1, max_results), 25),
            "select": "id,title,doi,primary_location,publication_year",
        }
        if self.mailto:
            params["mailto"] = self.mailto
        try:
            response = httpx.get(self.endpoint, params=params, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            logger.warning("OpenAlex search failed: %s", exc)
            return []
        hits: list[SearchHit] = []
        for work in payload.get("results", []):
            location = work.get("primary_location") or {}
            url = location.get("landing_page_url") or work.get("doi") or work.get("id")
            if not url:
                continue
            hits.append(
                SearchHit(
                    title=work.get("title") or "Untitled work",
                    url=url,
                    snippet=f"OpenAlex work ({work.get('publication_year', 'n.d.')})",
                    provider=self.name,
                )
            )
        return hits


class TavilyProvider:
    """Optional web search through Tavily when an API key is configured."""

    name = "tavily"
    endpoint = "https://api.tavily.com/search"

    def __init__(self, api_key: str, timeout: float = 12.0) -> None:
        self.api_key = api_key
        self.timeout = timeout

    def search(self, query: str, max_results: int) -> list[SearchHit]:
        try:
            response = httpx.post(
                self.endpoint,
                json={
                    "api_key": self.api_key,
                    "query": query[:400],
                    "max_results": max(1, min(max_results, 20)),
                    "search_depth": "basic",
                    "include_raw_content": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except Exception as exc:
            logger.warning("Tavily search failed: %s", exc)
            return []
        return [
            SearchHit(
                title=item.get("title") or "Untitled result",
                url=item.get("url") or "",
                snippet=item.get("content") or "",
                provider=self.name,
            )
            for item in payload.get("results", [])
            if item.get("url")
        ]


def get_search_provider(settings: Settings | None = None) -> SearchProvider:
    settings = settings or get_settings()
    provider = (settings.web_provider or "none").lower()
    if provider in {"none", "", "disabled", "off"}:
        return NullSearchProvider()
    if provider == "openalex":
        return OpenAlexProvider(timeout=settings.web_timeout_seconds)
    if provider == "tavily":
        api_key = os.environ.get("TAVILY_API_KEY")
        if not api_key:
            logger.warning("IRIS_WEB_PROVIDER=tavily but TAVILY_API_KEY is not set; disabling web search.")
            return NullSearchProvider()
        return TavilyProvider(api_key, timeout=settings.web_timeout_seconds)
    logger.warning("Unknown IRIS_WEB_PROVIDER '%s'; internet discovery disabled.", provider)
    return NullSearchProvider()


class _TextExtractor(HTMLParser):
    """Very small fallback HTML-to-text extractor."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title_parts: list[str] = []
        self._in_title = False
        self._skip = 0
        self._skip_tags = {"script", "style", "noscript", "svg", "head"}
        self.title = ""

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag in self._skip_tags:
            self._skip += 1
        if tag == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in self._skip_tags and self._skip > 0:
            self._skip -= 1
        if tag == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        elif self._skip == 0 and data.strip():
            self.parts.append(data.strip())


def _fallback_extract(html_text: str) -> tuple[str | None, str]:
    parser = _TextExtractor()
    try:
        parser.feed(html_text)
    except Exception:
        return None, ""
    title = " ".join(parser.title_parts).strip() or None
    text = "\n".join(parser.parts)
    return title, text


def _extract_content(html_text: str, url: str) -> tuple[str | None, str]:
    try:
        import trafilatura  # type: ignore

        extracted = trafilatura.extract(
            html_text,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
            url=url,
        )
        if extracted and extracted.strip():
            metadata = trafilatura.extract_metadata(html_text, default_url=url)
            title = getattr(metadata, "title", None) if metadata else None
            return title, extracted.strip()
    except Exception as exc:
        logger.debug("Trafilatura extraction failed for %s: %s", url, exc)
    return _fallback_extract(html_text)


def canonical_url(url: str) -> str:
    parts = urlsplit(url)
    path = parts.path or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def _robots_allowed(url: str, user_agent: str, timeout: float) -> bool:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"}:
        return False
    base = f"{parts.scheme}://{parts.netloc}"
    parser = _ROBOTS_CACHE.get(base, "missing")
    if parser == "missing":
        robots_url = base + "/robots.txt"
        try:
            response = httpx.get(robots_url, timeout=timeout, headers={"User-Agent": user_agent})
            if response.status_code == 200:
                parser = RobotFileParser()
                parser.parse(response.text.splitlines())
            else:
                parser = None
        except Exception:
            parser = None
        _ROBOTS_CACHE[base] = parser
    if parser is None:
        return True
    try:
        return parser.can_fetch(user_agent, url)
    except Exception:
        return True


def fetch_page(url: str, settings: Settings | None = None) -> WebPage:
    settings = settings or get_settings()
    canonical = canonical_url(url)
    parts = urlsplit(canonical)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return WebPage(url=canonical, title=None, text=None, status="invalid_url", error="Only HTTP(S) URLs are supported.")

    if not _robots_allowed(canonical, settings.web_user_agent, settings.web_timeout_seconds):
        return WebPage(
            url=canonical,
            title=None,
            text=None,
            status="blocked_by_robots",
            error="robots.txt disallows retrieval for this user agent.",
        )

    try:
        with httpx.stream(
            "GET",
            canonical,
            timeout=settings.web_timeout_seconds,
            follow_redirects=True,
            headers={"User-Agent": settings.web_user_agent},
        ) as response:
            content_type = response.headers.get("content-type", "")
            if response.status_code >= 400:
                return WebPage(
                    url=canonical,
                    title=None,
                    text=None,
                    status="unavailable",
                    error=f"HTTP {response.status_code}",
                )
            if "html" not in content_type and "text/" not in content_type and "xml" not in content_type:
                return WebPage(
                    url=canonical,
                    title=None,
                    text=None,
                    status="unsupported_content",
                    error=f"Unsupported content type: {content_type or 'unknown'}",
                )
            payload = bytearray()
            for chunk in response.iter_bytes():
                payload.extend(chunk)
                if len(payload) > min(settings.max_upload_bytes, 4 * 1024 * 1024):
                    break
            charset = response.encoding or "utf-8"
    except Exception as exc:
        return WebPage(url=canonical, title=None, text=None, status="fetch_failed", error=str(exc))

    try:
        html_text = payload.decode(charset, errors="replace")
    except LookupError:
        html_text = payload.decode("utf-8", errors="replace")

    title, text = _extract_content(html_text, canonical)
    text = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", text)).strip()
    if not text:
        return WebPage(
            url=canonical,
            title=title,
            text=None,
            status="no_text",
            error="No extractable main text was found.",
        )
    return WebPage(
        url=canonical,
        title=html.unescape(title) if title else parts.netloc,
        text=text,
        status="retrieved",
        metadata={"content_type": content_type, "bytes": len(payload)},
    )


def queries_from_text(text: str, max_queries: int = 2, excerpt_chars: int = 220) -> list[str]:
    """Build a small number of representative search queries from a document."""

    compact = re.sub(r"\s+", " ", text).strip()
    if not compact:
        return []
    sentences = re.split(r"(?<=[.!?؟۔…])\s+", compact)
    queries: list[str] = []
    buffer = ""
    for sentence in sentences:
        if not sentence:
            continue
        if not buffer:
            buffer = sentence
        elif len(buffer) + len(sentence) <= excerpt_chars:
            buffer = f"{buffer} {sentence}"
        else:
            queries.append(buffer[:excerpt_chars])
            buffer = sentence
        if len(queries) >= max_queries:
            break
    if buffer and len(queries) < max_queries:
        queries.append(buffer[:excerpt_chars])
    return queries[:max_queries]
