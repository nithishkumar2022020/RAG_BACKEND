import json
import ssl
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from threading import BoundedSemaphore, Lock
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit, urlunsplit
from xml.etree import ElementTree

from app.research.models import (
    ResearchAuthor,
    ResearchSourceKind,
    SourceAccessLevel,
    SourceCandidate,
)

MAX_PROVIDER_RESPONSE_BYTES = 4_000_000
ATOM_NAMESPACE = "{http://www.w3.org/2005/Atom}"
ARXIV_NAMESPACE = "{http://arxiv.org/schemas/atom}"


class ConnectorError(Exception):
    pass


class SourceSearchProvider(Protocol):
    provider_name: str

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]: ...


ResponseLoader = Callable[[str, float, int, str], tuple[str, bytes]]


class ProviderHttpClient:
    def __init__(
        self,
        *,
        user_agent: str = "SYNQRA-ResearchBot/1.0",
        timeout_seconds: float = 10,
        cache_seconds: int = 300,
        minimum_interval_seconds: float = 1,
        maximum_concurrency: int = 4,
        response_loader: ResponseLoader | None = None,
    ) -> None:
        if timeout_seconds <= 0 or cache_seconds < 0:
            raise ValueError("Provider timeout must be positive and cache duration non-negative")
        if minimum_interval_seconds < 0 or maximum_concurrency <= 0:
            raise ValueError("Provider rate and concurrency limits are invalid")
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.cache_seconds = cache_seconds
        self.minimum_interval_seconds = minimum_interval_seconds
        self._response_loader = response_loader or self._load_response
        self._cache: OrderedDict[str, tuple[float, str, bytes]] = OrderedDict()
        self._cache_lock = Lock()
        self._pace_lock = Lock()
        self._next_host_request: dict[str, float] = {}
        self._slots = BoundedSemaphore(maximum_concurrency)

    def get_json(self, url: str, allowed_origin: str) -> dict[str, Any] | list[Any]:
        content_type, body = self._get(url, allowed_origin)
        if "json" not in content_type.casefold():
            raise ConnectorError("Research provider returned a non-JSON response")
        try:
            response = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ConnectorError("Research provider returned invalid JSON") from error
        if not isinstance(response, (dict, list)):
            raise ConnectorError("Research provider returned an invalid JSON shape")
        return response

    def get_xml(self, url: str, allowed_origin: str) -> bytes:
        content_type, body = self._get(url, allowed_origin)
        if "xml" not in content_type.casefold() and "atom" not in content_type.casefold():
            raise ConnectorError("Research provider returned a non-XML response")
        return body

    def _get(self, url: str, allowed_origin: str) -> tuple[str, bytes]:
        _require_same_origin(url, allowed_origin)
        now = time.monotonic()
        with self._cache_lock:
            cached = self._cache.get(url)
            if cached is not None and cached[0] > now:
                self._cache.move_to_end(url)
                return cached[1], cached[2]
            if cached is not None:
                self._cache.pop(url)
        host = urlsplit(url).hostname
        if host is None:
            raise ConnectorError("Provider URL must include a hostname")
        self._pace_host(host)
        if not self._slots.acquire(timeout=self.timeout_seconds):
            raise ConnectorError("Research provider concurrency limit reached")
        try:
            content_type, body = self._response_loader(
                url,
                self.timeout_seconds,
                MAX_PROVIDER_RESPONSE_BYTES,
                self.user_agent,
            )
        except urllib.error.HTTPError as error:
            raise ConnectorError(
                f"Research provider returned HTTP {error.code}"
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise ConnectorError("Research provider request failed or timed out") from error
        finally:
            self._slots.release()
        if len(body) > MAX_PROVIDER_RESPONSE_BYTES:
            raise ConnectorError("Research provider response exceeded the byte limit")
        if self.cache_seconds:
            with self._cache_lock:
                self._cache[url] = (
                    time.monotonic() + self.cache_seconds,
                    content_type,
                    body,
                )
                self._cache.move_to_end(url)
                while len(self._cache) > 512:
                    self._cache.popitem(last=False)
        return content_type, body

    def _pace_host(self, host: str) -> None:
        with self._pace_lock:
            now = time.monotonic()
            allowed_at = self._next_host_request.get(host, now)
            self._next_host_request[host] = max(now, allowed_at) + self.minimum_interval_seconds
        delay = max(0, allowed_at - now)
        if delay:
            time.sleep(delay)

    def _load_response(
        self,
        url: str,
        timeout_seconds: float,
        max_bytes: int,
        user_agent: str,
    ) -> tuple[str, bytes]:
        origin = _origin(url)
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/json, application/atom+xml, application/xml",
                "User-Agent": user_agent,
            },
        )
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _SameOriginRedirectHandler(origin),
            urllib.request.HTTPSHandler(context=ssl.create_default_context()),
        )
        with opener.open(request, timeout=timeout_seconds) as response:
            response_origin = _origin(response.geturl())
            if response_origin != origin:
                raise ConnectorError("Research provider redirected to a different origin")
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > max_bytes:
                        raise ConnectorError("Research provider response exceeded the byte limit")
                except ValueError as error:
                    raise ConnectorError("Research provider returned invalid Content-Length") from error
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise ConnectorError("Research provider response exceeded the byte limit")
            return response.headers.get("Content-Type", ""), body


class _SameOriginRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, origin: str) -> None:
        super().__init__()
        self.origin = origin

    def redirect_request(self, request, fp, code, message, headers, new_url):
        if _origin(new_url) != self.origin:
            raise urllib.error.HTTPError(
                request.full_url,
                code,
                "Cross-origin provider redirect blocked",
                headers,
                fp,
            )
        return super().redirect_request(request, fp, code, message, headers, new_url)


class OpenAlexProvider:
    provider_name = "openalex"
    origin = "https://api.openalex.org"
    endpoint = f"{origin}/works"
    select_fields = (
        "id,doi,title,publication_year,authorships,primary_location,open_access,"
        "best_oa_location,abstract_inverted_index"
    )

    def __init__(
        self,
        client: ProviderHttpClient | None = None,
        contact_email: str | None = None,
    ) -> None:
        self.client = client or ProviderHttpClient()
        self.contact_email = contact_email.strip() if contact_email else ""

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        _validate_search(query, limit)
        parameters = {
            "search": query.strip(),
            "per-page": limit,
            "select": self.select_fields,
        }
        if self.contact_email:
            parameters["mailto"] = self.contact_email
        response = self.client.get_json(
            f"{self.endpoint}?{urlencode(parameters)}",
            self.origin,
        )
        results = response.get("results") if isinstance(response, dict) else None
        if not isinstance(results, list):
            raise ConnectorError("OpenAlex returned an invalid works response")
        return [candidate for item in results if (candidate := self._candidate(item))]

    @staticmethod
    def _candidate(item: Any) -> SourceCandidate | None:
        if not isinstance(item, dict):
            raise ConnectorError("OpenAlex returned an invalid work record")
        title = item.get("title")
        record_url = item.get("id")
        if not isinstance(title, str) or not title.strip() or not isinstance(record_url, str):
            return None
        doi = item.get("doi")
        if isinstance(doi, str):
            canonical_url = doi
        else:
            best_location = item.get("best_oa_location") or {}
            canonical_url = (
                best_location.get("landing_page_url")
                if isinstance(best_location, dict)
                else None
            ) or record_url
        best_location = item.get("best_oa_location") or {}
        primary_location = item.get("primary_location") or {}
        if not isinstance(best_location, dict):
            best_location = {}
        if not isinstance(primary_location, dict):
            primary_location = {}
        source_metadata = primary_location.get("source") or {}
        if not isinstance(source_metadata, dict):
            source_metadata = {}
        year = item.get("publication_year")
        published_at = date(year, 1, 1) if isinstance(year, int) and 1500 <= year <= 2200 else None
        abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))
        access_level = SourceAccessLevel.ABSTRACT if abstract else SourceAccessLevel.METADATA
        authors = _openalex_authors(item.get("authorships"))
        return SourceCandidate(
            provider=OpenAlexProvider.provider_name,
            external_id=record_url.rsplit("/", 1)[-1],
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title=title.strip(),
            canonical_url=canonical_url,
            doi=doi,
            authors=authors,
            publisher=source_metadata.get("display_name"),
            published_at=published_at,
            access_level=access_level,
            license=best_location.get("license"),
            open_access_url=best_location.get("pdf_url"),
            abstract=abstract,
        )


class CrossrefProvider:
    provider_name = "crossref"
    origin = "https://api.crossref.org"
    endpoint = f"{origin}/works"

    def __init__(
        self,
        client: ProviderHttpClient | None = None,
        contact_email: str | None = None,
    ) -> None:
        self.client = client or ProviderHttpClient()
        self.contact_email = contact_email.strip() if contact_email else ""

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        _validate_search(query, limit)
        parameters = {
            "query.bibliographic": query.strip(),
            "rows": limit,
            "select": (
                "DOI,title,author,published,published-print,published-online,container-title,"
                "publisher,URL,license,abstract"
            ),
        }
        if self.contact_email:
            parameters["mailto"] = self.contact_email
        response = self.client.get_json(
            f"{self.endpoint}?{urlencode(parameters)}",
            self.origin,
        )
        message = response.get("message") if isinstance(response, dict) else None
        items = message.get("items") if isinstance(message, dict) else None
        if not isinstance(items, list):
            raise ConnectorError("Crossref returned an invalid works response")
        return [candidate for item in items if (candidate := self._candidate(item))]

    @staticmethod
    def _candidate(item: Any) -> SourceCandidate | None:
        if not isinstance(item, dict):
            raise ConnectorError("Crossref returned an invalid work record")
        titles = item.get("title")
        doi = item.get("DOI")
        if not isinstance(titles, list) or not titles or not isinstance(titles[0], str):
            return None
        title = titles[0].strip()
        if not title or not isinstance(doi, str):
            return None
        url = item.get("URL") or f"https://doi.org/{doi}"
        if not isinstance(url, str):
            return None
        authors = []
        for author in item.get("author", []):
            if not isinstance(author, dict):
                continue
            name = " ".join(
                part
                for part in (author.get("given"), author.get("family"))
                if isinstance(part, str) and part.strip()
            )
            if name:
                authors.append(
                    ResearchAuthor(name=name, identifier=author.get("ORCID"))
                )
        published_at = _crossref_date(item)
        container = item.get("container-title") or []
        publisher = item.get("publisher")
        license_items = item.get("license") or []
        license_url = (
            license_items[0].get("URL")
            if license_items and isinstance(license_items[0], dict)
            else None
        )
        abstract = item.get("abstract")
        if isinstance(abstract, str):
            abstract = _strip_markup(abstract)[:100_000] or None
        else:
            abstract = None
        return SourceCandidate(
            provider=CrossrefProvider.provider_name,
            external_id=doi,
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title=title,
            canonical_url=url,
            doi=doi,
            authors=authors,
            publisher=container[0] if container and isinstance(container[0], str) else publisher,
            published_at=published_at,
            access_level=SourceAccessLevel.ABSTRACT if abstract else SourceAccessLevel.METADATA,
            license=license_url if isinstance(license_url, str) else None,
            abstract=abstract,
        )


class ArxivProvider:
    provider_name = "arxiv"
    origin = "https://export.arxiv.org"
    endpoint = f"{origin}/api/query"

    def __init__(self, client: ProviderHttpClient | None = None) -> None:
        self.client = client or ProviderHttpClient()

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        _validate_search(query, limit)
        parameters = {
            "search_query": f"all:{query.strip()}",
            "start": 0,
            "max_results": limit,
        }
        body = self.client.get_xml(
            f"{self.endpoint}?{urlencode(parameters)}",
            self.origin,
        )
        try:
            root = ElementTree.fromstring(body)
        except ElementTree.ParseError as error:
            raise ConnectorError("arXiv returned invalid Atom XML") from error
        return [self._candidate(entry) for entry in root.findall(f"{ATOM_NAMESPACE}entry")]

    @staticmethod
    def _candidate(entry: ElementTree.Element) -> SourceCandidate:
        title = _atom_text(entry, "title")
        identifier = _atom_text(entry, "id")
        summary = _atom_text(entry, "summary")
        if not title or not identifier:
            raise ConnectorError("arXiv returned an entry without a title or identifier")
        arxiv_id = identifier.rsplit("/", 1)[-1]
        doi_element = entry.find(f"{ARXIV_NAMESPACE}doi")
        published = _atom_text(entry, "published")
        published_at = None
        if published:
            try:
                published_at = datetime.fromisoformat(published).date()
            except ValueError:
                published_at = None
        authors = []
        for author in entry.findall(f"{ATOM_NAMESPACE}author"):
            name = _atom_text(author, "name")
            if name:
                authors.append(ResearchAuthor(name=name))
        return SourceCandidate(
            provider=ArxivProvider.provider_name,
            external_id=arxiv_id,
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title=" ".join(title.split()),
            canonical_url=f"https://arxiv.org/abs/{arxiv_id}",
            open_access_url=f"https://arxiv.org/pdf/{arxiv_id}",
            doi=doi_element.text if doi_element is not None else None,
            authors=authors,
            published_at=published_at,
            access_level=SourceAccessLevel.ABSTRACT if summary else SourceAccessLevel.METADATA,
            abstract=" ".join(summary.split()) if summary else None,
        )


class SearxngProvider:
    provider_name = "searxng"

    def __init__(
        self,
        base_url: str,
        client: ProviderHttpClient | None = None,
    ) -> None:
        self.base_url = _validate_searxng_base_url(base_url)
        self.origin = _origin(self.base_url)
        parsed = urlsplit(self.base_url)
        self.endpoint = urlunsplit(
            (parsed.scheme, parsed.netloc, f"{parsed.path.rstrip('/')}/search", "", "")
        )
        self.client = client or ProviderHttpClient()

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        _validate_search(query, limit)
        parameters = {
            "q": query.strip(),
            "format": "json",
            "pageno": 1,
        }
        response = self.client.get_json(
            f"{self.endpoint}?{urlencode(parameters)}",
            self.origin,
        )
        results = response.get("results") if isinstance(response, dict) else None
        if not isinstance(results, list):
            raise ConnectorError("SearXNG returned an invalid search response")
        candidates: list[SourceCandidate] = []
        for item in results[:limit]:
            if not isinstance(item, dict):
                raise ConnectorError("SearXNG returned an invalid result record")
            title = item.get("title")
            result_url = item.get("url")
            if not isinstance(title, str) or not title.strip() or not isinstance(result_url, str):
                continue
            published_at = _parse_date(item.get("publishedDate"))
            snippet = item.get("content")
            candidates.append(
                SourceCandidate(
                    provider=SearxngProvider.provider_name,
                    external_id=item.get("id"),
                    kind=ResearchSourceKind.WEB_PAGE,
                    title=title.strip(),
                    canonical_url=result_url,
                    published_at=published_at,
                    access_level=SourceAccessLevel.METADATA,
                    snippet=snippet[:20_000] if isinstance(snippet, str) else None,
                )
            )
        return candidates


def _validate_search(query: str, limit: int) -> None:
    if not query.strip() or len(query) > 2000:
        raise ValueError("Search query must contain 1 to 2000 characters")
    if not 1 <= limit <= 100:
        raise ValueError("Search result limit must be between 1 and 100")


def _validate_searxng_base_url(base_url: str) -> str:
    parsed = urlsplit(base_url.strip())
    try:
        port = parsed.port
    except ValueError as error:
        raise ValueError("SearXNG URL port is invalid") from error
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("SearXNG base URL must be an HTTP(S) URL without credentials/query")
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("SearXNG URL port is invalid")
    return urlunsplit((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", ""))


def _require_same_origin(url: str, allowed_origin: str) -> None:
    if _origin(url) != _origin(allowed_origin):
        raise ConnectorError("Research provider URL is outside its configured origin")


def _origin(url: str) -> str:
    parsed = urlsplit(url)
    scheme = parsed.scheme.casefold()
    hostname = parsed.hostname
    if not hostname:
        raise ConnectorError("Provider URL must include a hostname")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError as error:
        raise ConnectorError("Provider URL port is invalid") from error
    return f"{scheme}://{hostname.casefold()}:{port}"


def _openalex_authors(authorships: Any) -> list[ResearchAuthor]:
    if not isinstance(authorships, list):
        return []
    authors: list[ResearchAuthor] = []
    for authorship in authorships:
        author = authorship.get("author") if isinstance(authorship, dict) else None
        if not isinstance(author, dict):
            continue
        name = author.get("display_name")
        if isinstance(name, str) and name.strip():
            identifier = author.get("id")
            authors.append(
                ResearchAuthor(
                    name=name.strip(),
                    identifier=identifier if isinstance(identifier, str) else None,
                )
            )
    return authors


def _reconstruct_abstract(inverted_index: Any) -> str | None:
    if not isinstance(inverted_index, dict):
        return None
    words_by_position: dict[int, str] = {}
    for word, positions in inverted_index.items():
        if not isinstance(word, str) or not isinstance(positions, list):
            continue
        for position in positions:
            if isinstance(position, int) and position >= 0:
                words_by_position[position] = word
    if not words_by_position:
        return None
    abstract = " ".join(words_by_position[position] for position in sorted(words_by_position))
    return abstract[:100_000] or None


def _crossref_date(item: dict[str, Any]) -> date | None:
    for key in ("published-print", "published-online", "published"):
        date_parts = item.get(key)
        date_parts = date_parts.get("date-parts") if isinstance(date_parts, dict) else None
        parts = date_parts[0] if isinstance(date_parts, list) and date_parts else None
        if not isinstance(parts, list) or not parts or not isinstance(parts[0], int):
            continue
        try:
            return date(
                parts[0],
                parts[1] if len(parts) > 1 and isinstance(parts[1], int) else 1,
                parts[2] if len(parts) > 2 and isinstance(parts[2], int) else 1,
            )
        except ValueError:
            continue
    return None


def _strip_markup(value: str) -> str:
    from html.parser import HTMLParser

    class TextExtractor(HTMLParser):
        def __init__(self) -> None:
            super().__init__(convert_charrefs=True)
            self.parts: list[str] = []

        def handle_data(self, data: str) -> None:
            self.parts.append(data)

    parser = TextExtractor()
    parser.feed(value)
    return " ".join(" ".join(parser.parts).split())


def _atom_text(element: ElementTree.Element, tag: str) -> str | None:
    child = element.find(f"{ATOM_NAMESPACE}{tag}")
    return child.text.strip() if child is not None and child.text else None


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return parsedate_to_datetime(value).date()
    except (TypeError, ValueError):
        try:
            return date.fromisoformat(value)
        except ValueError:
            return None
