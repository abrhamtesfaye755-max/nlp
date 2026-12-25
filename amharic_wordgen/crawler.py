"""Polite, resumable public-web crawler for Ethiopic corpus discovery.

The crawler does not ship a seed list and never starts network work on import.
URLs are fetched only after a local user starts a crawl from the dashboard.
"""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.message import Message
import http.client
from html import unescape
from html.parser import HTMLParser
import hashlib
import ipaddress
import json
import logging
import re
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Protocol, Sequence
from urllib.error import URLError
from urllib.parse import parse_qsl, quote, unquote, urlencode, urljoin, urlsplit, urlunsplit
from urllib.request import Request
import uuid
import unicodedata

from .learning import CorpusLearner
from .normalization import Normalizer, is_ethiopic_letter
from .storage import CandidateStore, is_storage_full, utc_now


USER_AGENT = "FidelCorpusBot/0.1 (+local research; robots.txt respected)"
TRACKING_KEYS = {"fbclid", "gclid", "dclid", "msclkid", "ref_src", "mc_cid", "mc_eid"}
SKIP_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".gif", ".webp", ".svg", ".ico", ".mp3", ".mp4",
    ".avi", ".mov", ".zip", ".gz", ".rar", ".7z", ".woff", ".woff2", ".ttf",
    ".css", ".js", ".exe", ".dmg", ".apk", ".doc", ".docx", ".pdf",
}
PREFERRED_TERMS = ("amharic", "ethiopia", "ethiopian", "አማርኛ", "ኢትዮጵያ", "ቋንቋ", "ዜና")
logger = logging.getLogger("fidel.crawler")


def decode_http_body(raw: bytes, content_type: str = "") -> str:
    """Decode web content using its declared charset, with a UTF-8 fallback."""
    message = Message()
    if content_type:
        message["content-type"] = content_type
    encodings = [message.get_content_charset(), "utf-8-sig", "utf-8"]
    tried: set[str] = set()
    for encoding in encodings:
        if not encoding or encoding.casefold() in tried:
            continue
        tried.add(encoding.casefold())
        try:
            return raw.decode(encoding, errors="strict")
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")


class CrawlPolicyError(ValueError):
    """URL violates local crawler safety or scope policy."""


def canonicalize_url(value: str, base_url: str | None = None) -> str:
    """Canonicalize an HTTP(S) URL and strip common analytics parameters."""
    raw = urljoin(base_url, value.strip()) if base_url else value.strip()
    parts = urlsplit(raw)
    scheme = parts.scheme.casefold()
    if scheme not in {"http", "https"}:
        raise CrawlPolicyError("Only HTTP and HTTPS URLs can enter the crawl frontier.")
    if parts.username is not None or parts.password is not None:
        raise CrawlPolicyError("URLs containing user credentials are not allowed.")
    if not parts.hostname:
        raise CrawlPolicyError("URL is missing a hostname.")
    try:
        hostname = parts.hostname.encode("idna").decode("ascii").casefold().rstrip(".")
        port = parts.port
    except (UnicodeError, ValueError) as exc:
        raise CrawlPolicyError("URL hostname or port is malformed.") from exc
    if not hostname:
        raise CrawlPolicyError("URL is missing a hostname.")
    if port is not None and port not in {80, 443}:
        raise CrawlPolicyError("Only public HTTP/HTTPS default ports are allowed.")
    netloc = hostname
    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{hostname}:{port}"

    path = unquote(parts.path or "/")
    path = re.sub(r"/{2,}", "/", path)
    # Preserve a trailing slash because many servers distinguish directory URLs.
    if path != "/" and path.endswith("/"):
        path = path.rstrip("/") + "/"
    path = quote(path, safe="/%:@!$&'()*+,;=-._~")
    query_items = []
    for key, val in parse_qsl(parts.query, keep_blank_values=True):
        lower = key.casefold()
        if lower.startswith("utm_") or lower in TRACKING_KEYS:
            continue
        query_items.append((key, val))
    query = urlencode(sorted(query_items, key=lambda item: (item[0].casefold(), item[1])), doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def _public_resolution(url: str) -> tuple[str, int, str, list[ipaddress.IPv4Address | ipaddress.IPv6Address]]:
    parts = urlsplit(canonicalize_url(url))
    host = str(parts.hostname)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    try:
        addresses = [ipaddress.ip_address(host.strip("[]"))]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise CrawlPolicyError(f"DNS lookup failed for {host}.") from exc
        addresses = []
        for info in infos:
            try:
                address = ipaddress.ip_address(info[4][0].split("%", 1)[0])
            except ValueError:
                continue
            if address not in addresses:
                addresses.append(address)
    if not addresses:
        raise CrawlPolicyError(f"DNS returned no usable address for {host}.")
    if any(not address.is_global for address in addresses):
        raise CrawlPolicyError("Private, loopback, link-local, or reserved IP destinations are blocked.")
    return host, port, parts.scheme, addresses


def assert_public_url(url: str) -> None:
    """Reject private, loopback, link-local, reserved, and unsafe destinations."""
    parts = urlsplit(canonicalize_url(url))
    host = str(parts.hostname or "").casefold()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal")):
        raise CrawlPolicyError("Local and internal hostnames are blocked by the SSRF guard.")
    host, _port, _scheme, _addresses = _public_resolution(url)
    host = host.casefold()
    if host in {"localhost", "localhost.localdomain"} or host.endswith((".localhost", ".local", ".internal")):
        raise CrawlPolicyError("Local and internal hostnames are blocked by the SSRF guard.")


def url_digest(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def ethiopic_script_score(text: str) -> dict[str, float | int]:
    ethiopic = sum(is_ethiopic_letter(char) for char in text)
    letters = sum(unicodedata.category(char).startswith("L") for char in text)
    return {
        "ethiopic_letters": ethiopic,
        "all_letters": letters,
        "ratio": (ethiopic / letters) if letters else 0.0,
    }


@dataclass(frozen=True)
class CrawlConfig:
    max_depth: int = 2
    max_pages: int = 1000
    max_pages_per_domain: int = 200
    max_domains: int = 10
    concurrency: int = 3
    per_domain_delay: float = 2.0
    timeout_seconds: float = 15.0
    max_response_bytes: int = 5_000_000
    min_ethiopic_letters: int = 20
    min_script_ratio: float = 0.10
    retry_limit: int = 2
    disk_quota_mb: int = 2048
    use_browser_fallback: bool = False

    def validate(self) -> None:
        if not 0 <= self.max_depth <= 20:
            raise ValueError("Depth must be between 0 and 20.")
        if not 1 <= self.max_pages <= 1_000_000:
            raise ValueError("Page limit must be between 1 and 1,000,000.")
        if not 1 <= self.max_pages_per_domain <= self.max_pages:
            raise ValueError("Per-domain page limit must be positive and no greater than the total page limit.")
        if not 1 <= self.max_domains <= 500:
            raise ValueError("Domain limit must be between 1 and 500.")
        if not 1 <= self.concurrency <= 16:
            raise ValueError("Concurrency must be between 1 and 16.")
        if not 0.5 <= self.per_domain_delay <= 120:
            raise ValueError("Per-domain delay must be between 0.5 and 120 seconds.")
        if not 2 <= self.timeout_seconds <= 120:
            raise ValueError("Timeout must be between 2 and 120 seconds.")
        if not 10_000 <= self.max_response_bytes <= 50_000_000:
            raise ValueError("Response limit must be between 10 KB and 50 MB.")
        if not 0.01 <= self.min_script_ratio <= 1:
            raise ValueError("Ethiopic ratio must be between 0.01 and 1.")
        if not 0 <= self.retry_limit <= 8:
            raise ValueError("Retry count must be between 0 and 8.")
        if not 64 <= self.disk_quota_mb <= 1_000_000:
            raise ValueError("Disk quota must be between 64 MB and 1,000,000 MB.")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "CrawlConfig":
        allowed = {field for field in cls.__dataclass_fields__}
        config = cls(**{key: value[key] for key in value if key in allowed})
        config.validate()
        return config


@dataclass(frozen=True)
class FetchResult:
    url: str
    status_code: int
    content_type: str
    body: bytes
    location: str | None = None


class SeedProvider(Protocol):
    """Optional offline/approved discovery adapter, such as a sitemap or RSS source."""

    def seeds(self) -> Iterable[str]: ...


class DomainRateLimiter:
    def __init__(self, delay: float) -> None:
        self.delay = delay
        self._locks: dict[str, asyncio.Lock] = {}
        self._last_request: dict[str, float] = {}

    async def wait(self, domain: str) -> None:
        lock = self._locks.setdefault(domain, asyncio.Lock())
        async with lock:
            now = asyncio.get_running_loop().time()
            elapsed = now - self._last_request.get(domain, 0.0)
            if elapsed < self.delay:
                await asyncio.sleep(self.delay - elapsed)
            self._last_request[domain] = asyncio.get_running_loop().time()


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Use checked peer IP while retaining hostname for TLS SNI and certificate checks."""

    def __init__(self, host: str, port: int, peer_ip: str, timeout: float) -> None:
        super().__init__(host, port, timeout=timeout)
        self.peer_ip = peer_ip

    def connect(self) -> None:
        raw = socket.create_connection((self.peer_ip, self.port), timeout=self.timeout)
        self.sock = self._context.wrap_socket(raw, server_hostname=self.host)


class SafeHTTPFetcher:
    def __init__(self, config: CrawlConfig, limiter: DomainRateLimiter) -> None:
        self.config = config
        self.limiter = limiter

    def _once(self, url: str) -> FetchResult:
        host, port, scheme, addresses = _public_resolution(url)
        peer_ip = str(addresses[0])
        if scheme == "https":
            connection: http.client.HTTPConnection = _PinnedHTTPSConnection(
                host, port, peer_ip, self.config.timeout_seconds
            )
        else:
            connection = http.client.HTTPConnection(host, port, timeout=self.config.timeout_seconds)
            connection.sock = socket.create_connection(
                (peer_ip, port), timeout=self.config.timeout_seconds
            )
        parts = urlsplit(url)
        path = parts.path or "/"
        if parts.query:
            path += "?" + parts.query
        request = Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml,text/xml,application/rss+xml;q=0.9,*/*;q=0.1",
                "Accept-Language": "am,en;q=0.4",
            },
            method="GET",
        )
        try:
            connection.request("GET", path, headers=dict(request.header_items()))
            response = connection.getresponse()
            body = response.read(self.config.max_response_bytes + 1)
            if len(body) > self.config.max_response_bytes:
                raise ValueError("Response exceeded configured byte limit.")
            return FetchResult(
                url,
                int(response.status),
                str(response.getheader("Content-Type", "")),
                body,
                response.getheader("Location"),
            )
        finally:
            connection.close()

    async def fetch(self, url: str, max_redirects: int = 5) -> FetchResult:
        current = canonicalize_url(url)
        for _redirect in range(max_redirects + 1):
            await asyncio.to_thread(assert_public_url, current)
            domain = str(urlsplit(current).hostname)
            await self.limiter.wait(domain)
            try:
                result = await asyncio.to_thread(self._once, current)
            except (OSError, URLError, TimeoutError) as exc:
                raise RuntimeError(f"request failed: {type(exc).__name__}: {exc}") from exc
            if result.status_code not in {301, 302, 303, 307, 308}:
                return FetchResult(current, result.status_code, result.content_type, result.body)
            if not result.location:
                raise RuntimeError("redirect omitted a Location header")
            current = canonicalize_url(result.location, current)
        raise RuntimeError("redirect limit exceeded")


class RobotsManager:
    def __init__(self, fetcher: SafeHTTPFetcher) -> None:
        self.fetcher = fetcher
        self._cache: dict[str, tuple[float, Any]] = {}
        self._lock = asyncio.Lock()

    async def allowed(self, url: str) -> bool:
        from urllib.robotparser import RobotFileParser

        parts = urlsplit(url)
        origin = urlunsplit((parts.scheme, parts.netloc, "", "", ""))
        cached = self._cache.get(origin)
        if cached and cached[0] > time.monotonic():
            return bool(cached[1].can_fetch(USER_AGENT, url))
        async with self._lock:
            cached = self._cache.get(origin)
            if cached and cached[0] > time.monotonic():
                return bool(cached[1].can_fetch(USER_AGENT, url))
            robots_url = origin + "/robots.txt"
            parser = RobotFileParser(robots_url)
            try:
                result = await self.fetcher.fetch(robots_url, max_redirects=2)
                if result.status_code in {404, 410}:
                    parser.parse([])
                elif result.status_code == 200:
                    text = decode_http_body(result.body, result.content_type)
                    parser.parse(text.splitlines())
                else:
                    # Fail closed on access denied, server errors, and unfamiliar responses.
                    parser.parse(["User-agent: *", "Disallow: /"])
            except Exception:
                parser.parse(["User-agent: *", "Disallow: /"])
            self._cache[origin] = (time.monotonic() + 1800, parser)
            return bool(parser.can_fetch(USER_AGENT, url))


class _VisibleHTMLParser(HTMLParser):
    SKIP_TAGS = {"script", "style", "nav", "footer", "header", "aside", "form", "noscript", "svg", "canvas", "template"}
    SKIP_HINTS = {"nav", "menu", "footer", "header", "sidebar", "advert", "cookie", "banner", "social", "breadcrumb"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text_parts: list[str] = []
        self.links: list[tuple[str, str]] = []
        self.title_parts: list[str] = []
        self._tag_stack: list[tuple[str, bool]] = []
        self._blocked = 0
        self._in_title = False
        self._anchor_href: str | None = None
        self._anchor_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {key.casefold(): value or "" for key, value in attrs}
        hints = " ".join((values.get("class", ""), values.get("id", ""))).casefold()
        blocked = tag.casefold() in self.SKIP_TAGS or any(hint in hints for hint in self.SKIP_HINTS)
        self._tag_stack.append((tag.casefold(), blocked))
        if blocked:
            self._blocked += 1
        if tag.casefold() == "title":
            self._in_title = True
        if tag.casefold() == "a" and values.get("href"):
            self._anchor_href = values["href"]
            self._anchor_parts = []

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        target = tag.casefold()
        for index in range(len(self._tag_stack) - 1, -1, -1):
            frame_tag, blocked = self._tag_stack[index]
            if blocked:
                self._blocked = max(0, self._blocked - 1)
            self._tag_stack.pop()
            if frame_tag == target:
                break
        if target == "title":
            self._in_title = False
        if target == "a" and self._anchor_href:
            self.links.append((self._anchor_href, " ".join(self._anchor_parts).strip()))
            self._anchor_href = None
            self._anchor_parts = []

    def handle_data(self, data: str) -> None:
        value = data.strip()
        if not value:
            return
        if self._in_title:
            self.title_parts.append(value)
            return
        if self._anchor_href is not None:
            self._anchor_parts.append(value)
        if not self._blocked:
            self.text_parts.append(value)


def extract_web_document(body: bytes, content_type: str) -> tuple[str, str, list[tuple[str, str]]]:
    text = decode_http_body(body, content_type)
    if "xml" in content_type.casefold() or "rss" in content_type.casefold() or "sitemap" in content_type.casefold():
        links: list[tuple[str, str]] = []
        for match in re.finditer(r"<(?:loc|link|guid)\b[^>]*>(.*?)</(?:loc|link|guid)\s*>", text, re.I | re.S):
            value = unescape(re.sub(r"<[^>]+>", "", match.group(1))).strip()
            if value.startswith(("http://", "https://")):
                links.append((value, "feed or sitemap entry"))
        for match in re.finditer(r"<link\b[^>]*href=['\"]([^'\"]+)['\"][^>]*>", text, re.I):
            links.append((unescape(match.group(1)), "feed link"))
        return "", "", links
    parser = _VisibleHTMLParser()
    parser.feed(text)
    parser.close()
    return " ".join(parser.text_parts), " ".join(parser.title_parts), parser.links


def priority_for(url: str, anchor: str = "", title: str = "", depth: int = 0) -> float:
    evidence = f"{url} {anchor} {title}".casefold()
    priority = max(0.0, 4.0 - 0.5 * depth)
    if any(term.casefold() in evidence for term in PREFERRED_TERMS):
        priority += 4.0
    if any(is_ethiopic_letter(char) for char in anchor + " " + title):
        priority += 3.0
    suffix = urlsplit(url).path.casefold()
    if suffix.endswith(tuple(SKIP_EXTENSIONS)):
        priority -= 20.0
    if any(word in suffix for word in ("privacy", "terms", "login", "register", "contact")):
        priority -= 2.0
    return priority


class OptionalPlaywrightRenderer:
    """Lazy JS fallback. Requires `pip install 'amharic-wordgen[crawler]'` and a browser install."""

    async def render(self, url: str, robots: RobotsManager, limiter: DomainRateLimiter,
                     timeout_seconds: float) -> bytes:
        try:
            from playwright.async_api import async_playwright  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("JS rendering needs the optional crawler extra and Playwright Chromium.") from exc
        async with async_playwright() as playwright:
            browser = await playwright.chromium.launch(headless=True)
            try:
                context = await browser.new_context(user_agent=USER_AGENT, accept_downloads=False)
                page = await context.new_page()

                async def guard(route: Any) -> None:
                    request_url = route.request.url
                    if not request_url.startswith(("http://", "https://")):
                        await route.abort()
                        return
                    try:
                        await asyncio.to_thread(assert_public_url, request_url)
                        if not await robots.allowed(request_url):
                            await route.abort()
                            return
                        domain = str(urlsplit(request_url).hostname)
                        await limiter.wait(domain)
                    except Exception:
                        await route.abort()
                        return
                    if route.request.resource_type in {"image", "font", "media"}:
                        await route.abort()
                    else:
                        await route.continue_()

                await page.route("**/*", guard)
                await page.goto(url, wait_until="domcontentloaded", timeout=int(timeout_seconds * 1000))
                await page.wait_for_timeout(750)
                content = await page.content()
                return content.encode("utf-8")
            finally:
                await browser.close()


class CrawlerEngine:
    def __init__(self, store: CandidateStore, normalizer: Normalizer,
                 config: CrawlConfig, run_id: str,
                 stop_event: threading.Event, pause_event: threading.Event) -> None:
        self.store = store
        self.normalizer = normalizer
        self.config = config
        self.run_id = run_id
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.limiter = DomainRateLimiter(config.per_domain_delay)
        self.fetcher = SafeHTTPFetcher(config, self.limiter)
        self.robots = RobotsManager(self.fetcher)
        self.browser_renderer = OptionalPlaywrightRenderer()
        self._domain_sem: dict[str, asyncio.Semaphore] = {}

    def _save_page(self, item: Mapping[str, Any], **fields: Any) -> None:
        self.store.save_crawl_page({
            "url_hash": item["url_hash"],
            "run_id": self.run_id,
            "canonical_url": item["canonical_url"],
            "status_code": 0,
            "content_type": "",
            **fields,
        })

    def _disk_quota_exceeded(self) -> bool:
        root = self.store.path
        if root == ":memory:":
            return False
        directory = Path(root).resolve().parent
        try:
            usage = shutil.disk_usage(directory)
            workspace_bytes = sum(
                path.stat().st_size
                for path in directory.rglob("*")
                if path.is_file() and not path.is_symlink()
            )
        except OSError:
            return False
        return usage.free < 128 * 1024 * 1024 or workspace_bytes > self.config.disk_quota_mb * 1024 * 1024

    async def _wait_until_running(self) -> bool:
        while self.pause_event.is_set() and not self.stop_event.is_set():
            await asyncio.sleep(0.2)
        return not self.stop_event.is_set()

    async def _fetch_html(self, url: str) -> FetchResult:
        result = await self.fetcher.fetch(url)
        if (self.config.use_browser_fallback and result.status_code == 200
                and "html" in result.content_type.casefold()):
            visible, _title, _links = extract_web_document(result.body, result.content_type)
            if len(visible) < 400:
                rendered = await self.browser_renderer.render(
                    result.url, self.robots, self.limiter, self.config.timeout_seconds
                )
                if len(rendered) > self.config.max_response_bytes:
                    raise ValueError("Rendered page exceeded configured byte limit.")
                return FetchResult(result.url, result.status_code, result.content_type, rendered)
        return result

    async def _process(self, item: Mapping[str, Any]) -> None:
        if not await self._wait_until_running():
            self.store.set_crawl_frontier_status(str(item["url_hash"]), "queued")
            return
        url = str(item["canonical_url"])
        domain = str(item["domain"])
        if self._disk_quota_exceeded():
            raise RuntimeError("disk_quota_exceeded")
        semaphore = self._domain_sem.setdefault(domain, asyncio.Semaphore(1))
        async with semaphore:
            if self.store.crawl_domain_page_count(self.run_id, domain) >= self.config.max_pages_per_domain:
                self.store.set_crawl_frontier_status(str(item["url_hash"]), "skipped")
                self._save_page(item, rejection_reason="domain_page_limit_reached")
                return
            if not await self.robots.allowed(url):
                self.store.set_crawl_frontier_status(str(item["url_hash"]), "rejected")
                self._save_page(item, content_type="robots.txt", accepted=False,
                                rejection_reason="disallowed_by_robots")
                return
            try:
                result = await self._fetch_html(url)
            except CrawlPolicyError as exc:
                self.store.set_crawl_frontier_status(str(item["url_hash"]), "rejected")
                self._save_page(item, accepted=False, rejection_reason=str(exc))
                return
            except Exception as exc:
                attempt = int(item["retries"]) + 1
                next_status = "queued" if attempt <= self.config.retry_limit else "failed"
                if next_status == "queued":
                    await asyncio.sleep(min(20.0, 0.5 * (2 ** (attempt - 1))))
                self.store.set_crawl_frontier_status(str(item["url_hash"]), next_status)
                if next_status == "failed":
                    self._save_page(item, accepted=False,
                                    rejection_reason=f"network_error:{type(exc).__name__}")
                return

            if result.status_code in {429, 500, 502, 503, 504}:
                attempt = int(item["retries"]) + 1
                next_status = "queued" if attempt <= self.config.retry_limit else "failed"
                if next_status == "queued":
                    await asyncio.sleep(min(30.0, 2.0 ** attempt))
                self.store.set_crawl_frontier_status(str(item["url_hash"]), next_status)
                if next_status == "failed":
                    self._save_page(item, status_code=result.status_code,
                                    content_type=result.content_type, accepted=False,
                                    rejection_reason="retry_limit_exceeded")
                return
            if result.status_code != 200:
                self.store.set_crawl_frontier_status(str(item["url_hash"]), "failed")
                self._save_page(item, status_code=result.status_code,
                                content_type=result.content_type, accepted=False,
                                rejection_reason="http_status_not_ok")
                return

            content_type = result.content_type.casefold()
            if not any(mime in content_type for mime in ("text/html", "application/xhtml+xml", "xml", "rss")):
                self.store.set_crawl_frontier_status(str(item["url_hash"]), "skipped")
                self._save_page(item, canonical_url=result.url, status_code=200,
                                content_type=result.content_type, accepted=False,
                                rejection_reason="unsupported_content_type")
                return
            raw_hash = hashlib.sha256(result.body).hexdigest()
            extracted, title, links = extract_web_document(result.body, result.content_type)
            link_items: list[dict[str, Any]] = []
            for href, anchor in links:
                try:
                    target = canonicalize_url(href, result.url)
                    assert_public_url(target)
                    if urlsplit(target).path.casefold().endswith(tuple(SKIP_EXTENSIONS)):
                        continue
                    link_items.append({
                        "canonical_url": target,
                        "url_hash": url_digest(target),
                        "domain": str(urlsplit(target).hostname),
                        "depth": int(item["depth"]) + 1,
                        "priority": priority_for(target, anchor, title, int(item["depth"]) + 1),
                        "anchor_text": anchor,
                        "discovered_from": result.url,
                    })
                except (ValueError, CrawlPolicyError):
                    continue

            script_score = ethiopic_script_score(extracted)
            text = self.normalizer.clean_text(
                extracted,
                ethiopic_only=True,
                preserve_punctuation=True,
                preserve_newlines=True,
            )
            tokens = self.normalizer.tokenize(text)
            accepted = (
                int(script_score["ethiopic_letters"]) >= self.config.min_ethiopic_letters
                and float(script_score["ratio"]) >= self.config.min_script_ratio
                and bool(tokens)
            )
            lower_content = (title + " " + extracted[:5000]).casefold()
            challenge = any(term in lower_content for term in (
                "captcha", "verify you are human", "access denied", "soft 404", "page not found"
            ))
            if challenge:
                accepted = False
            reason = "captcha_or_soft_404" if challenge else (None if accepted else "ethiopic_script_ratio_below_threshold")
            token_counts: dict[str, tuple[str, int]] = {}
            quarantine = []
            for token in tokens:
                if len(token) < 2:
                    quarantine.append({"token_key": token, "surface_form": token,
                                       "source_url": result.url, "reason": "single_fidel_token"})
                    continue
                if len(token) > 40:
                    quarantine.append({"token_key": token, "surface_form": token,
                                       "source_url": result.url, "reason": "overlong_token"})
                    continue
                token_counts[token] = (token, token_counts.get(token, (token, 0))[1] + 1)
            if accepted:
                metadata = {
                    "crawler_run_id": self.run_id,
                    "source_url": result.url,
                    "page_title": title,
                    "content_hash": raw_hash,
                    "lang_score": script_score,
                    "user_agent": USER_AGENT,
                    "license_status": "not_inferred; source terms must be reviewed by operator",
                }
                self.store.ingest_document(
                    result.url, raw_hash, "text/html", metadata, token_counts,
                    cleaned_text=text, token_count=len(tokens),
                    normalization_profile=self.normalizer.profile_id,
                )
                self.store.save_quarantine_tokens(quarantine)
            if not challenge and int(item["depth"]) < self.config.max_depth:
                self.store.add_crawl_frontier(link_items, self.config.max_domains, self.run_id)
            self._save_page(
                item, canonical_url=result.url, status_code=result.status_code,
                content_type=result.content_type, content_hash=raw_hash,
                lang_score=script_score["ratio"], title=title, text_chars=len(extracted),
                token_count=len(tokens), distinct_token_count=len(token_counts),
                accepted=accepted, rejection_reason=reason,
            )
            self.store.set_crawl_frontier_status(
                str(item["url_hash"]), "fetched" if accepted else "rejected"
            )

    async def run(self) -> None:
        while not self.stop_event.is_set():
            if not await self._wait_until_running():
                break
            stats = self.store.crawl_stats(self.run_id)
            processed = self.store.crawl_run_processed(self.run_id)
            if processed >= self.config.max_pages:
                break
            remaining = self.config.max_pages - processed
            items = self.store.claim_crawl_frontier(min(self.config.concurrency, remaining), self.run_id)
            if not items:
                if stats["fetching"] == 0:
                    break
                await asyncio.sleep(0.1)
                continue
            await asyncio.gather(*(self._process(item) for item in items))


def crawl_error_notice(message: str | None) -> dict[str, str]:
    """Translate stored worker errors into actions a page visitor can take."""
    detail = str(message or "")
    lowered = detail.casefold()
    if is_storage_full(detail):
        limit = re.search(r"project size limit \((\d+\s*mb)\)", detail, re.IGNORECASE)
        capacity = f" ({limit.group(1)})" if limit else ""
        return {
            "kind": "storage",
            "title": "Database storage limit reached",
            "message": (
                f"The database could not save more crawl data because its storage limit{capacity} was reached. "
                "Free space in Neon or increase the project storage limit, then select Resume. "
                "Queued URLs remain available."
            ),
        }
    if "disk_quota_exceeded" in lowered:
        return {
            "kind": "quota", "title": "Crawler disk quota reached",
            "message": "Increase the configured disk quota or free local space before resuming the crawl.",
        }
    return {
        "kind": "processing", "title": "Crawl stopped during processing",
        "message": "The worker encountered an error. Resume can retry queued URLs if work remains.",
    }


class CrawlerController:
    """Single-process worker controller; database frontier survives restarts."""

    def __init__(self, store: CandidateStore, normalizer: Normalizer) -> None:
        self.store = store
        self.normalizer = normalizer
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._pause = threading.Event()
        self._thread: threading.Thread | None = None
        self._run_id: str | None = None
        self._config: CrawlConfig | None = None
        self._finalizing_run_id: str | None = None
        self._worker_error: tuple[str, str] | None = None
        try:
            self.store.recover_crawl_run()
        except Exception as exc:
            if not is_storage_full(exc):
                raise
            latest = self.store.latest_crawl_run()
            if latest and latest["state"] in {"running", "stopping"}:
                self._worker_error = (str(latest["run_id"]), f"{type(exc).__name__}: {exc}")
            logger.warning("crawl recovery deferred because database storage is full")

    def _prepare_items(self, urls: Sequence[str], depth: int = 0) -> list[dict[str, Any]]:
        items = []
        for value in urls:
            canonical = canonicalize_url(value)
            assert_public_url(canonical)
            items.append({
                "canonical_url": canonical,
                "url_hash": url_digest(canonical),
                "domain": str(urlsplit(canonical).hostname),
                "depth": depth,
                "priority": priority_for(canonical),
                "anchor_text": "seed URL",
                "discovered_from": None,
            })
        return items

    def _latest_run(self) -> dict[str, Any] | None:
        latest = self.store.latest_crawl_run()
        if latest and self._worker_error and self._worker_error[0] == latest["run_id"]:
            latest = dict(latest)
            detail = self._worker_error[1]
            latest["error_message"] = detail
            latest["state"] = "complete" if detail.startswith("crawl complete;") else "error"
        return latest

    def start(self, seeds: Sequence[str], config: CrawlConfig) -> tuple[str, int, int]:
        config.validate()
        if not seeds:
            raise ValueError("Enter at least one public HTTP or HTTPS seed URL.")
        items = self._prepare_items(seeds)
        if len({item["domain"] for item in items}) > config.max_domains:
            raise ValueError("Seed URLs exceed the configured domain cap.")
        with self._lock:
            if self._thread and self._thread.is_alive():
                if self._finalizing_run_id == self._run_id:
                    raise RuntimeError(
                        "The crawl is finishing its final model update. Wait for it to finish before starting another crawl."
                    )
                raise RuntimeError("A crawl worker is active. Wait for it to finish before starting another crawl.")
            run_id = str(uuid.uuid4())
            self.store.create_crawl_run(run_id, asdict(config))
            inserted, capped = self.store.add_crawl_frontier(items, config.max_domains, run_id)
            if not inserted:
                self.store.update_crawl_run(run_id, "stopped", "all seeds already exist in the active frontier")
                raise ValueError("All seed URLs were already present in the frontier.")
            self._run_id, self._config = run_id, config
            self._worker_error = None
            logger.info("crawl started run_id=%s seeds=%s max_pages=%s", run_id, inserted, config.max_pages)
            self._stop.clear()
            self._pause.clear()
            self._launch(run_id, config)
            return run_id, inserted, capped

    def add_seeds(self, seeds: Sequence[str]) -> tuple[int, int]:
        if not seeds:
            raise ValueError("Enter one or more seed URLs.")
        with self._lock:
            if self._config is None:
                latest = self.store.latest_crawl_run()
                if latest is None:
                    raise RuntimeError("Start a crawl before adding more seeds.")
                self._run_id = str(latest["run_id"])
                self._config = CrawlConfig.from_mapping(latest["config"])
            latest = self.store.latest_crawl_run()
            if latest and latest["state"] in {"complete", "stopping"}:
                raise RuntimeError("This run is complete. Start a new crawl to use new seed URLs.")
            items = self._prepare_items(seeds)
            return self.store.add_crawl_frontier(items, self._config.max_domains, str(self._run_id))

    def _launch(self, run_id: str, config: CrawlConfig) -> None:
        self._thread = threading.Thread(
            target=self._thread_main,
            args=(run_id, config),
            name="fidel-crawler",
            daemon=True,
        )
        self._thread.start()

    def _thread_main(self, run_id: str, config: CrawlConfig) -> None:
        try:
            engine = CrawlerEngine(self.store, self.normalizer, config, run_id, self._stop, self._pause)
            asyncio.run(engine.run())
            with self._lock:
                self._finalizing_run_id = run_id
            queued = self.store.crawl_run_queued(run_id)
            processed = self.store.crawl_run_processed(run_id)
            if self._stop.is_set():
                state = "stopped"
            elif queued == 0 or processed >= config.max_pages:
                state = "complete"
            elif self._pause.is_set():
                state = "paused"
            else:
                state = "stopped"
            self.store.update_crawl_run(run_id, state)
            logger.info(
                "crawl finished run_id=%s state=%s pages=%s amharic_pages=%s queued=%s",
                run_id, state, self.store.crawl_stats(run_id)["pages"],
                self.store.crawl_stats(run_id)["amharic_pages"],
                self.store.crawl_run_queued(run_id),
            )
            if state == "complete" and self.store.lexicon_size():
                try:
                    CorpusLearner(self.store, self.normalizer).rebuild()
                except Exception as exc:
                    logger.exception("crawl model refresh failed run_id=%s", run_id)
                    self._record_worker_error(run_id, exc, completed=True)
        except Exception as exc:
            logger.exception("crawl failed run_id=%s error_type=%s", run_id, type(exc).__name__)
            self._record_worker_error(run_id, exc)
        finally:
            with self._lock:
                if self._finalizing_run_id == run_id:
                    self._finalizing_run_id = None

    def _record_worker_error(self, run_id: str, exc: Exception, completed: bool = False) -> None:
        detail = f"{type(exc).__name__}: {exc}"
        if completed:
            detail = f"crawl complete; model refresh failed: {detail}"
        with self._lock:
            self._worker_error = (run_id, detail)
        try:
            self.store.update_crawl_run(run_id, "complete" if completed else "error", detail)
        except Exception:
            # A full database may also reject the status update. Keep the error
            # visible in this process until the database can accept writes.
            logger.exception("could not persist crawl error run_id=%s", run_id)

    def pause(self) -> bool:
        with self._lock:
            latest = self.store.latest_crawl_run()
            if (
                latest is None
                or latest["state"] != "running"
                or self._finalizing_run_id == str(latest["run_id"])
            ):
                return False
            self._pause.set()
            self.store.update_crawl_run(str(latest["run_id"]), "paused")
            return True

    def resume(self) -> bool:
        with self._lock:
            latest = self._latest_run()
            if latest is None:
                return False
            if self._thread and self._thread.is_alive():
                if (
                    latest["state"] != "paused"
                    or self._finalizing_run_id == str(latest["run_id"])
                ):
                    return False
                self._pause.clear()
                self.store.update_crawl_run(str(latest["run_id"]), "running")
                return True
            if latest["state"] not in {"paused", "stopped", "error"}:
                return False
            config = CrawlConfig.from_mapping(latest["config"])
            pending = self.store.crawl_stats(str(latest["run_id"]))
            if pending["queued"] + pending["fetching"] == 0:
                return False
            if self.store.crawl_run_processed(str(latest["run_id"])) >= config.max_pages:
                return False
            run_id = str(latest["run_id"])
            self.store.reset_fetching_frontier()
            self.store.update_crawl_run(run_id, "running")
            self._run_id, self._config = run_id, config
            self._worker_error = None
            self._stop.clear()
            self._pause.clear()
            self._launch(run_id, config)
            return True

    def stop(self) -> bool:
        with self._lock:
            latest = self.store.latest_crawl_run()
            if (
                latest is None
                or latest["state"] not in {"running", "paused"}
                or self._finalizing_run_id == str(latest["run_id"])
            ):
                return False
            self._stop.set()
            self._pause.clear()
            self.store.update_crawl_run(str(latest["run_id"]), "stopping")
            return True

    def status(self) -> dict[str, Any]:
        with self._lock:
            latest = self._latest_run()
            worker_active = bool(self._thread and self._thread.is_alive())
            finalizing = bool(
                worker_active and latest
                and self._finalizing_run_id == str(latest["run_id"])
            )
            metrics = self.store.crawl_stats(str(latest["run_id"]) if latest else None)
            state = str(latest["state"]) if latest else None
            queued = int(metrics["queued"])
            processed = int(latest.get("processed_pages", 0)) if latest else 0
            max_pages = (
                int(CrawlConfig.from_mapping(latest["config"]).max_pages)
                if latest else 0
            )
            resumable_work = bool((queued + int(metrics["fetching"])) and processed < max_pages)
            controls = {
                "start": not worker_active and state not in {"running", "stopping"},
                "pause": worker_active and state == "running" and not finalizing,
                "resume": (
                    worker_active and state == "paused" and not finalizing
                ) or (
                    not worker_active and resumable_work
                    and state in {"paused", "stopped", "error"}
                ),
                "stop": worker_active and state in {"running", "paused"} and not finalizing,
            }
        status: dict[str, Any] = {"run": latest, "metrics": metrics}
        status["worker_active"] = worker_active
        status["finalizing"] = finalizing
        status["controls"] = controls
        detail = str(latest.get("error_message") or "") if latest else ""
        status["notice"] = None
        if latest and (latest["state"] == "error" or detail.startswith("crawl complete;")):
            notice = crawl_error_notice(detail)
            if detail.startswith("crawl complete;"):
                notice["title"] = "Crawl completed, model update failed"
                notice["message"] = (
                    "The crawl data was saved, but the learned model could not be updated. "
                    + ("Free database space or increase the Neon storage limit, then rebuild the model."
                       if notice["kind"] == "storage" else "Rebuild the model from the Learned model page.")
                )
            elif not controls["resume"] and notice["kind"] == "processing":
                notice["message"] = "The worker encountered an error. Start a new crawl if no queued work remains."
            if notice["kind"] == "storage" and not queued and not metrics["fetching"] and latest["state"] == "error":
                notice["message"] = (
                    "The database could not save more crawl data because its storage limit was reached. "
                    "Free space in Neon or increase the project storage limit before starting another crawl."
                )
            status["notice"] = notice
        status["display_state"] = (
            "FINALIZING" if finalizing else
            "STORAGE LIMIT" if status["notice"] and status["notice"]["kind"] == "storage"
            and latest and latest["state"] == "error" else
            str(latest["state"]).upper() if latest else "IDLE"
        )
        if latest:
            try:
                start = datetime.fromisoformat(str(latest["started_at_utc"]))
                elapsed = max((datetime.now(timezone.utc) - start).total_seconds(), 1.0)
            except (ValueError, TypeError):
                elapsed = 1.0
            status["pages_per_second"] = round(int(latest.get("processed_pages", 0)) / elapsed, 3)
            status["amharic_hit_rate"] = round(metrics["amharic_pages"] / max(metrics["pages"], 1), 4)
        else:
            status["pages_per_second"] = 0.0
            status["amharic_hit_rate"] = 0.0
        status["lexicon_words"] = self.store.lexicon_size()
        return status
