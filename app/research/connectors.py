import json
import re
import ssl
import time
import urllib.error
import urllib.request
import zlib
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
    ResearchSource,
    ResearchSourceKind,
    SourceAccessLevel,
    SourceCandidate,
)

MAX_PROVIDER_RESPONSE_BYTES = 4_000_000
ATOM_NAMESPACE = "{http://www.w3.org/2005/Atom}"
ARXIV_NAMESPACE = "{http://arxiv.org/schemas/atom}"
SUPPORTED_PROVIDER_ENCODINGS = {"", "identity", "gzip", "x-gzip", "deflate"}
OPENALEX_ID_PATTERN = re.compile(
    r"^(?:https?://(?:api\.)?openalex\.org/(?:works/)?)?(W\d+)$",
    re.IGNORECASE,
)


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
                "Accept-Encoding": "gzip, deflate, identity",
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
            content_encoding = (
                response.headers.get("Content-Encoding", "identity").strip().casefold()
            )
            if content_encoding not in SUPPORTED_PROVIDER_ENCODINGS:
                raise ConnectorError(
                    f"Research provider returned unsupported Content-Encoding: {content_encoding}"
                )
            is_compressed = content_encoding in {"gzip", "x-gzip", "deflate"}
            wire_limit = max(max_bytes * 2, max_bytes + 65536) if is_compressed else max_bytes
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    if int(content_length) > wire_limit:
                        raise ConnectorError("Research provider response exceeded the byte limit")
                except ValueError as error:
                    raise ConnectorError(
                        "Research provider returned invalid Content-Length"
                    ) from error
            body = _read_provider_stream(response, content_encoding, max_bytes, wire_limit)
            return response.headers.get("Content-Type", ""), body


def _read_provider_stream(
    stream: Any,
    content_encoding: str,
    max_bytes: int,
    wire_limit: int,
) -> bytes:
    if content_encoding in {"", "identity"}:
        body = stream.read(max_bytes + 1)
        if len(body) > max_bytes:
            raise ConnectorError("Research provider response exceeded the byte limit")
        return body

    wire_chunks: list[bytes] = []
    wire_total = 0
    decompressor = (
        zlib.decompressobj(16 + zlib.MAX_WBITS)
        if content_encoding in {"gzip", "x-gzip"}
        else zlib.decompressobj(zlib.MAX_WBITS)
    )
    output_chunks: list[bytes] = []
    output_total = 0
    deflate_fallback_used = False

    def feed_piece(raw: bytes, obj: Any) -> Any:
        nonlocal output_total
        pending = raw
        while pending:
            budget = max_bytes + 1 - output_total
            piece = obj.decompress(pending, max(1, budget))
            if piece:
                output_total += len(piece)
                if output_total > max_bytes:
                    raise ConnectorError("Research provider response exceeded the byte limit")
                output_chunks.append(piece)
            if obj.unconsumed_tail:
                pending = obj.unconsumed_tail
            elif content_encoding in {"gzip", "x-gzip"} and obj.eof and obj.unused_data:
                pending = obj.unused_data
                obj = zlib.decompressobj(16 + zlib.MAX_WBITS)
            else:
                pending = b""
        return obj

    while True:
        chunk = stream.read(min(64 * 1024, wire_limit + 1 - wire_total))
        if not chunk:
            break
        wire_total += len(chunk)
        if wire_total > wire_limit:
            raise ConnectorError("Research provider response exceeded the byte limit")
        if content_encoding == "deflate" and not deflate_fallback_used and output_total == 0:
            wire_chunks.append(chunk)
        try:
            decompressor = feed_piece(chunk, decompressor)
            if output_total > 0:
                wire_chunks.clear()
        except zlib.error as error:
            if content_encoding == "deflate" and not deflate_fallback_used and output_total == 0:
                deflate_fallback_used = True
                decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                buffered = b"".join(wire_chunks)
                wire_chunks.clear()
                try:
                    decompressor = feed_piece(buffered, decompressor)
                except zlib.error as raw_error:
                    raise ConnectorError(
                        "Research provider returned invalid compressed data"
                    ) from raw_error
            else:
                raise ConnectorError(
                    "Research provider returned invalid compressed data"
                ) from error

    if wire_total == 0:
        return b""
    try:
        tail = decompressor.flush(max(1, max_bytes + 1 - output_total))
    except zlib.error as error:
        raise ConnectorError("Research provider returned invalid compressed data") from error
    if tail:
        output_total += len(tail)
        if output_total > max_bytes:
            raise ConnectorError("Research provider response exceeded the byte limit")
        output_chunks.append(tail)
    if decompressor.unconsumed_tail or not decompressor.eof:
        if output_total > max_bytes:
            raise ConnectorError("Research provider response exceeded the byte limit")
        raise ConnectorError("Research provider returned truncated compressed data")
    return b"".join(output_chunks)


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
        parameters: dict[str, Any] = {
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

    def fetch_related_works(
        self,
        work_id_or_doi: str,
        limit: int = 5,
    ) -> list[SourceCandidate]:
        cleaned = work_id_or_doi.strip()
        if not cleaned or len(cleaned) > 500:
            raise ValueError("work_id_or_doi must contain 1 to 500 characters")
        if not 1 <= limit <= 100:
            raise ValueError("Related works limit must be between 1 and 100")

        openalex_id = self._resolve_openalex_id(cleaned)
        if openalex_id is None:
            return []

        parameters: dict[str, Any] = {
            "filter": f"cites:{openalex_id},is_oa:true",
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
            raise ConnectorError("OpenAlex returned an invalid related works response")
        return [candidate for item in results if (candidate := self._candidate(item))]

    def _resolve_openalex_id(self, work_id_or_doi: str) -> str | None:
        match = OPENALEX_ID_PATTERN.match(work_id_or_doi)
        if match:
            return match.group(1).upper()
        try:
            normalized_doi = ResearchSource.normalize_doi(work_id_or_doi)
        except ValueError as error:
            raise ValueError(
                "work_id_or_doi must be an OpenAlex work ID or valid DOI"
            ) from error
        if not normalized_doi:
            raise ValueError("work_id_or_doi must be an OpenAlex work ID or valid DOI")

        lookup_params: dict[str, Any] = {
            "filter": f"doi:https://doi.org/{normalized_doi}",
            "per-page": 1,
            "select": "id",
        }
        if self.contact_email:
            lookup_params["mailto"] = self.contact_email
        lookup_response = self.client.get_json(
            f"{self.endpoint}?{urlencode(lookup_params)}",
            self.origin,
        )
        results = lookup_response.get("results") if isinstance(lookup_response, dict) else None
        if not isinstance(results, list):
            raise ConnectorError("OpenAlex returned an invalid DOI lookup response")
        if not results or not isinstance(results[0], dict):
            return None
        record_id = results[0].get("id")
        if not isinstance(record_id, str):
            return None
        id_match = OPENALEX_ID_PATTERN.match(record_id.strip())
        return id_match.group(1).upper() if id_match else None

    @staticmethod
    def _candidate(item: Any) -> SourceCandidate | None:
        if not isinstance(item, dict):
            raise ConnectorError("OpenAlex returned an invalid work record")
        title = item.get("title")
        record_url = item.get("id")
        if not isinstance(title, str) or not title.strip() or not isinstance(record_url, str):
            return None
        doi = _clean_doi(item.get("doi"))
        raw_doi = item.get("doi")
        if doi and isinstance(raw_doi, str) and raw_doi.strip().startswith(("http://", "https://")):
            canonical_url = raw_doi.strip()
        elif doi:
            canonical_url = f"https://doi.org/{doi}"
        else:
            best_location = item.get("best_oa_location") or {}
            canonical_url = (
                _clean_http_url(best_location.get("landing_page_url"))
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
            open_access_url=_clean_http_url(best_location.get("pdf_url")),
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
        parameters: dict[str, Any] = {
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
        doi = _clean_doi(item.get("DOI"))
        if not isinstance(titles, list) or not titles or not isinstance(titles[0], str):
            return None
        title = titles[0].strip()
        if not title or not doi:
            return None
        url = _clean_http_url(item.get("URL")) or f"https://doi.org/{doi}"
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
            doi=_clean_doi(doi_element.text) if doi_element is not None else None,
            authors=authors,
            published_at=published_at,
            access_level=SourceAccessLevel.ABSTRACT if summary else SourceAccessLevel.METADATA,
            abstract=" ".join(summary.split()) if summary else None,
        )


class SemanticScholarProvider:
    provider_name = "semantic_scholar"
    origin = "https://api.semanticscholar.org"
    endpoint = f"{origin}/graph/v1/paper/search"
    fields = (
        "paperId,title,abstract,year,publicationDate,authors,venue,"
        "externalIds,isOpenAccess,openAccessPdf,url"
    )

    def __init__(self, client: ProviderHttpClient | None = None) -> None:
        self.client = client or ProviderHttpClient()

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        _validate_search(query, limit)
        parameters = {
            "query": query.strip(),
            "limit": limit,
            "fields": self.fields,
        }
        response = self.client.get_json(
            f"{self.endpoint}?{urlencode(parameters)}",
            self.origin,
        )
        if not isinstance(response, dict):
            raise ConnectorError("Semantic Scholar returned an invalid search response")
        if response.get("total") == 0 and "data" not in response:
            return []
        items = response.get("data")
        if not isinstance(items, list):
            raise ConnectorError("Semantic Scholar returned an invalid search response")
        return [candidate for item in items if (candidate := self._candidate(item))]

    @staticmethod
    def _candidate(item: Any) -> SourceCandidate | None:
        if not isinstance(item, dict):
            raise ConnectorError("Semantic Scholar returned an invalid paper record")
        title = item.get("title")
        paper_id = item.get("paperId")
        if not isinstance(title, str) or not title.strip():
            return None
        if not isinstance(paper_id, str) or not paper_id.strip():
            return None
        paper_id = paper_id.strip()

        external_ids = item.get("externalIds")
        doi = (
            _clean_doi(external_ids.get("DOI"))
            if isinstance(external_ids, dict)
            else None
        )
        oa_pdf = item.get("openAccessPdf")
        open_access_url = (
            _clean_http_url(oa_pdf.get("url"))
            if isinstance(oa_pdf, dict)
            else None
        )
        canonical_url = (
            _clean_http_url(item.get("url"))
            or f"https://www.semanticscholar.org/paper/{paper_id}"
        )
        raw_abstract = item.get("abstract")
        abstract = (
            " ".join(raw_abstract.split())[:100_000] or None
            if isinstance(raw_abstract, str) and raw_abstract.strip()
            else None
        )
        if open_access_url:
            access_level = SourceAccessLevel.FULL_TEXT
        elif abstract:
            access_level = SourceAccessLevel.ABSTRACT
        else:
            access_level = SourceAccessLevel.METADATA

        authors: list[ResearchAuthor] = []
        raw_authors = item.get("authors")
        if isinstance(raw_authors, list):
            for entry in raw_authors:
                if not isinstance(entry, dict):
                    continue
                name = entry.get("name")
                if isinstance(name, str) and name.strip():
                    author_id = entry.get("authorId")
                    authors.append(
                        ResearchAuthor(
                            name=name.strip(),
                            identifier=str(author_id).strip() if author_id else None,
                        )
                    )

        published_at = _parse_date(item.get("publicationDate"))
        if published_at is None:
            year = item.get("year")
            if isinstance(year, int) and 1500 <= year <= 2200:
                published_at = date(year, 1, 1)

        venue = item.get("venue")
        publisher = venue.strip() if isinstance(venue, str) and venue.strip() else None

        return SourceCandidate(
            provider=SemanticScholarProvider.provider_name,
            external_id=paper_id,
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title=" ".join(title.split()),
            canonical_url=canonical_url,
            doi=doi,
            authors=authors,
            publisher=publisher,
            published_at=published_at,
            access_level=access_level,
            open_access_url=open_access_url,
            abstract=abstract,
        )


class PubMedProvider:
    provider_name = "pubmed"
    origin = "https://www.ebi.ac.uk"
    endpoint = f"{origin}/europepmc/webservices/rest/search"

    def __init__(self, client: ProviderHttpClient | None = None) -> None:
        self.client = client or ProviderHttpClient()

    def search(self, query: str, limit: int = 10) -> list[SourceCandidate]:
        _validate_search(query, limit)
        parameters = {
            "query": query.strip(),
            "format": "json",
            "resultType": "core",
            "pageSize": limit,
        }
        response = self.client.get_json(
            f"{self.endpoint}?{urlencode(parameters)}",
            self.origin,
        )
        result_list = response.get("resultList") if isinstance(response, dict) else None
        results = result_list.get("result") if isinstance(result_list, dict) else None
        if not isinstance(results, list):
            raise ConnectorError("PubMed (Europe PMC) returned an invalid search response")
        return [candidate for item in results if (candidate := self._candidate(item))]

    @staticmethod
    def _candidate(item: Any) -> SourceCandidate | None:
        if not isinstance(item, dict):
            raise ConnectorError("PubMed (Europe PMC) returned an invalid article record")
        raw_title = item.get("title")
        if not isinstance(raw_title, str):
            return None
        title = _strip_markup(raw_title)
        if not title:
            return None

        record_id = item.get("id") or item.get("pmid") or item.get("pmcid")
        if not isinstance(record_id, str) or not record_id.strip():
            return None
        record_id = record_id.strip()
        source_code_raw = item.get("source")
        source_code = (
            source_code_raw.strip()
            if isinstance(source_code_raw, str) and source_code_raw.strip()
            else "MED"
        )
        canonical_url = f"https://europepmc.org/article/{source_code}/{record_id}"
        doi = _clean_doi(item.get("doi"))

        authors = _europe_pmc_authors(item.get("authorList"))
        journal_title = item.get("journalTitle")
        if not isinstance(journal_title, str) or not journal_title.strip():
            journal_info = item.get("journalInfo")
            journal = journal_info.get("journal") if isinstance(journal_info, dict) else None
            journal_title = journal.get("title") if isinstance(journal, dict) else None
        publisher = (
            journal_title.strip()
            if isinstance(journal_title, str) and journal_title.strip()
            else None
        )

        published_at = _parse_date(item.get("firstPublicationDate"))
        if published_at is None:
            pub_year = item.get("pubYear")
            if isinstance(pub_year, (int, str)) and str(pub_year).isdigit():
                year = int(pub_year)
                if 1500 <= year <= 2200:
                    published_at = date(year, 1, 1)

        raw_abstract = item.get("abstractText")
        abstract = (
            _strip_markup(raw_abstract)[:100_000] or None
            if isinstance(raw_abstract, str) and raw_abstract.strip()
            else None
        )

        is_oa = item.get("isOpenAccess") == "Y" or item.get("isOpenAccess") is True
        pmcid = item.get("pmcid")
        open_access_url = _europe_pmc_oa_pdf_url(item.get("fullTextUrlList"), pmcid, is_oa)
        if open_access_url:
            access_level = SourceAccessLevel.FULL_TEXT
        elif abstract:
            access_level = SourceAccessLevel.ABSTRACT
        else:
            access_level = SourceAccessLevel.METADATA

        license_val = item.get("license")
        external_id_val = item.get("pmid") or pmcid or record_id

        return SourceCandidate(
            provider=PubMedProvider.provider_name,
            external_id=str(external_id_val).strip(),
            kind=ResearchSourceKind.SCHOLARLY_RECORD,
            title=title,
            canonical_url=canonical_url,
            doi=doi,
            authors=authors,
            publisher=publisher,
            published_at=published_at,
            access_level=access_level,
            license=license_val.strip() if isinstance(license_val, str) and license_val.strip() else None,
            open_access_url=open_access_url,
            abstract=abstract,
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
            result_url = _clean_http_url(item.get("url"))
            if not isinstance(title, str) or not title.strip() or not result_url:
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


def _clean_doi(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return ResearchSource.normalize_doi(value)
    except ValueError:
        return None


def _clean_http_url(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    if parsed.scheme.casefold() not in {"http", "https"} or not parsed.hostname:
        return None
    return cleaned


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


def _europe_pmc_authors(author_list: Any) -> list[ResearchAuthor]:
    entries = author_list.get("author") if isinstance(author_list, dict) else None
    if not isinstance(entries, list):
        return []
    authors: list[ResearchAuthor] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        full_name = entry.get("fullName")
        if isinstance(full_name, str) and full_name.strip():
            name = full_name.strip()
        else:
            name = " ".join(
                part.strip()
                for part in (entry.get("firstName"), entry.get("lastName"))
                if isinstance(part, str) and part.strip()
            )
        if not name:
            continue
        identifier = None
        author_id = entry.get("authorId")
        if isinstance(author_id, dict) and isinstance(author_id.get("value"), str):
            identifier = author_id["value"].strip() or None
        authors.append(ResearchAuthor(name=name, identifier=identifier))
    return authors


def _europe_pmc_oa_pdf_url(
    full_text_url_list: Any,
    pmcid: Any,
    is_oa: bool,
) -> str | None:
    entries = (
        full_text_url_list.get("fullTextUrl")
        if isinstance(full_text_url_list, dict)
        else None
    )
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            style = str(entry.get("documentStyle") or "").strip().casefold()
            avail_code = str(entry.get("availabilityCode") or "").strip().upper()
            avail = str(entry.get("availability") or "").strip().casefold()
            if style == "pdf" and (is_oa or avail_code in {"OA", "F"} or "free" in avail or "open" in avail):
                url = _clean_http_url(entry.get("url"))
                if url:
                    return url
    if is_oa and isinstance(pmcid, str) and pmcid.strip():
        return f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid.strip()}&blobtype=pdf"
    return None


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
