"""Polite HTTP for the literature APIs (NCBI E-utilities and LitVar2, Europe PMC, bioRxiv).

- Per-service minimum interval between live requests: NCBI 3 requests/s (10 with an
  `NCBI_API_KEY` from the environment or `.env`), Europe PMC and bioRxiv 1 request/s (the
  intervals of Google DeepMind's science-skills literature skills).
- Retries with back-off on 429 and server errors (the server's Retry-After, else 2, 4, 8 s...).
- Every response (404s too) is cached on disk under `cache/literature/<service>/`, keyed by the
  request URL and POST body *without* secrets: the NCBI key is added only to the live request
  and is never part of a cache key, a cache file, an output or a log.
- Requests carry a generic tool name (`tool=veritum` for NCBI) and User-Agent; no email.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from veritum.tools.base import ToolContext, ToolError

USER_AGENT = "veritum (research software; literature tools)"
NCBI_TOOL = "veritum"
RETRY_STATUS = (429, 500, 502, 503, 504)


@dataclass(frozen=True)
class Service:
    name: str
    base: str
    interval: float  # seconds between live requests


SERVICES = {
    "ncbi": Service("ncbi", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils", 1 / 3),
    "litvar": Service("litvar", "https://www.ncbi.nlm.nih.gov/research/litvar2-api", 1 / 3),
    "europepmc": Service("europepmc", "https://www.ebi.ac.uk/europepmc/webservices/rest", 1.0),
    "biorxiv": Service("biorxiv", "https://api.biorxiv.org", 1.0),
}
NCBI_SERVICES = ("ncbi", "litvar")
NCBI_INTERVAL_WITH_KEY = 0.1


class NotFoundHTTP(ToolError):
    """HTTP 404."""


# fetch(url, post_body) -> response body; raises NotFoundHTTP on 404.
Fetch = Callable[[str, bytes | None], bytes]


def retry_delay(attempt: int, retry_after: str | None, cap: float = 60.0) -> float:
    if retry_after is not None and retry_after.strip().isdigit():
        return min(float(retry_after), cap)
    return min(2.0 * float(1 << attempt), cap)


def http_fetch(
    url: str,
    data: bytes | None = None,
    attempts: int = 6,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes:
    """GET (or POST when `data` is given) with retries; 404 -> NotFoundHTTP. Error messages
    never include the URL's query string (it may hold a key)."""
    request = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
    where = url.split("?", 1)[0]
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body: bytes = response.read()
                return body
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise NotFoundHTTP(f"404 for {where}") from None
            if exc.code not in RETRY_STATUS or attempt == attempts - 1:
                raise ToolError(f"request failed ({exc.code}) for {where}") from None
            sleep(retry_delay(attempt, exc.headers.get("Retry-After") if exc.headers else None))
        except urllib.error.URLError as exc:
            if attempt == attempts - 1:
                raise ToolError(f"request failed ({exc.reason}) for {where}") from None
            sleep(retry_delay(attempt, None))
    raise ToolError(f"request failed for {where}")  # pragma: no cover


def env_value(name: str, env_file: Path = Path(".env")) -> str | None:
    """A setting from the environment, else from `.env` (never printed or logged)."""
    value = os.environ.get(name)
    if not value and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, _, raw = line.partition("=")
            if key.strip() == name:
                value = raw.strip().strip("'\"")
    return value or None


@dataclass
class LiteratureClient:
    """Rate-limited, disk-cached access to the literature services."""

    cache_dir: Path | None
    fetch: Fetch = http_fetch
    ncbi_api_key: str | None = None
    intervals: dict[str, float] | None = None
    _memory: dict[str, bytes | None] = field(default_factory=dict)
    _last: dict[str, float] = field(default_factory=dict)
    live_requests: int = 0

    def interval(self, service: str) -> float:
        if self.intervals is not None and service in self.intervals:
            return self.intervals[service]
        if service in NCBI_SERVICES and self.ncbi_api_key:
            return NCBI_INTERVAL_WITH_KEY
        return SERVICES[service].interval

    def url(self, service: str, path: str, params: Mapping[str, Any] | None = None) -> str:
        """The request URL without secrets (the cache key)."""
        query = dict(params or {})
        if service == "ncbi":
            query.setdefault("tool", NCBI_TOOL)
        text = urllib.parse.urlencode(query)
        return f"{SERVICES[service].base}{path}" + (f"?{text}" if text else "")

    def get(
        self,
        service: str,
        path: str,
        params: Mapping[str, Any] | None = None,
        post: Mapping[str, Any] | None = None,
    ) -> bytes:
        url = self.url(service, path, params)
        body = None if post is None else urllib.parse.urlencode(post).encode()
        key = url if body is None else f"{url}\nPOST {body.decode()}"
        if key not in self._memory:
            self._memory[key] = self._cached_or_fetch(service, key, url, body)
        result = self._memory[key]
        if result is None:
            raise NotFoundHTTP(f"404 for {url.split('?', 1)[0]}")
        return result

    def json(self, service: str, path: str, **kw: Any) -> Any:
        return json.loads(self.get(service, path, **kw))

    def _path(self, service: str, key: str) -> Path | None:
        if self.cache_dir is None:
            return None
        return self.cache_dir / service / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def _cached_or_fetch(
        self, service: str, key: str, url: str, body: bytes | None
    ) -> bytes | None:
        cached = self._path(service, key)
        if cached is not None and cached.is_file():
            stored = json.loads(cached.read_text(encoding="utf-8"))["body"]
            return None if stored is None else str(stored).encode("utf-8")
        wait = self._last.get(service, 0.0) + self.interval(service) - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last[service] = time.monotonic()
        live = url
        if service == "ncbi" and self.ncbi_api_key:  # E-utilities only; LitVar2 takes no key
            live += ("&" if "?" in url else "?") + urllib.parse.urlencode(
                {"api_key": self.ncbi_api_key}
            )
        self.live_requests += 1
        try:
            result: bytes | None = self.fetch(live, body)
        except NotFoundHTTP:
            result = None
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "request": key,
                "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "body": None if result is None else result.decode("utf-8"),
            }
            cached.write_text(json.dumps(record), encoding="utf-8")
        return result


_CLIENTS: dict[Path | None, LiteratureClient] = {}


def client_for(ctx: ToolContext) -> LiteratureClient:
    directory = None if ctx.cache_path is None else ctx.cache_path.parent / "literature"
    if directory not in _CLIENTS:
        _CLIENTS[directory] = LiteratureClient(directory, ncbi_api_key=env_value("NCBI_API_KEY"))
    return _CLIENTS[directory]
