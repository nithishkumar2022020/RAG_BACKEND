import hashlib
import http.client
import ipaddress
import socket
import ssl
import time
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from select import select
from threading import BoundedSemaphore, Lock
from typing import ClassVar
from urllib.parse import quote, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import dns.resolver

SUPPORTED_CONTENT_ENCODINGS = {"", "identity", "gzip", "x-gzip", "deflate"}
DECOMPRESS_SLICE_BYTES = 16 * 1024


class ResearchFetchError(Exception):
    pass


class ResearchFetchHTTPError(ResearchFetchError):
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code
        super().__init__(f"Page server returned HTTP {status_code}")


@dataclass(frozen=True)
class FetchedPage:
    url: str
    content_type: str
    content: bytes
    content_sha256: str

    def decode(self) -> str:
        charset = "utf-8"
        for parameter in self.content_type.split(";")[1:]:
            key, separator, value = parameter.strip().partition("=")
            if separator and key.casefold() == "charset":
                charset = value.strip(" \"'")
                break
        try:
            return self.content.decode(charset, errors="replace")
        except LookupError as error:
            raise ResearchFetchError("Page declares an unsupported character encoding") from error


@dataclass(frozen=True)
class _Response:
    status: int
    headers: dict[str, str]
    content: bytes


AddressResolver = Callable[[str, float], list[str]]
RequestFunction = Callable[[str, str, float, int, float], _Response]


class _BoundedStreamDecompressor:
    """Incremental gzip/deflate decompressor with strict output byte ceiling."""

    def __init__(self, encoding: str, byte_limit: int) -> None:
        self.encoding = encoding
        self.byte_limit = byte_limit
        self.total_output_bytes = 0
        self._chunks: list[bytes] = []
        self._saw_input = False
        self._deflate_probe = bytearray()
        self._deflate_locked = False
        if encoding in {"gzip", "x-gzip"}:
            self._decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif encoding == "deflate":
            self._decompressor = zlib.decompressobj(zlib.MAX_WBITS)
        else:
            raise ResearchFetchError(f"Unsupported page content encoding: {encoding}")

    def feed(self, data: bytes) -> None:
        if not data:
            return
        self._saw_input = True
        if self.encoding == "deflate" and not self._deflate_locked:
            self._deflate_probe.extend(data)
            if len(self._deflate_probe) < 2:
                return
            probe_bytes = bytes(self._deflate_probe)
            self._deflate_probe.clear()
            self._feed_deflate_initial(probe_bytes)
            self._deflate_locked = True
            return
        self._decompress_chunk(data)

    def _feed_deflate_initial(self, data: bytes) -> None:
        try:
            self._decompress_chunk(data, allow_zlib_error=True)
        except zlib.error:
            # RFC 1951 raw deflate fallback when server omits the RFC 1950 zlib header
            self._chunks.clear()
            self.total_output_bytes = 0
            self._decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
            try:
                self._decompress_chunk(data)
            except zlib.error as error:
                raise ResearchFetchError(
                    "Compressed page response is invalid or corrupted"
                ) from error

    def _decompress_chunk(self, data: bytes, *, allow_zlib_error: bool = False) -> None:
        pending = data
        try:
            while pending:
                budget = self.byte_limit + 1 - self.total_output_bytes
                piece = self._decompressor.decompress(pending, max(1, budget))
                if piece:
                    self.total_output_bytes += len(piece)
                    if self.total_output_bytes > self.byte_limit:
                        raise ResearchFetchError("Page exceeds the response byte limit")
                    self._chunks.append(piece)
                if self._decompressor.unconsumed_tail:
                    pending = self._decompressor.unconsumed_tail
                elif (
                    self.encoding in {"gzip", "x-gzip"}
                    and self._decompressor.eof
                    and self._decompressor.unused_data
                ):
                    pending = self._decompressor.unused_data
                    self._decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                else:
                    pending = b""
        except ResearchFetchError:
            raise
        except zlib.error as error:
            if allow_zlib_error:
                raise
            raise ResearchFetchError(
                "Compressed page response is invalid or corrupted"
            ) from error

    def finish(self) -> bytes:
        if not self._saw_input:
            return b""
        if self.encoding == "deflate" and not self._deflate_locked and self._deflate_probe:
            probe_bytes = bytes(self._deflate_probe)
            self._deflate_probe.clear()
            self._feed_deflate_initial(probe_bytes)
            self._deflate_locked = True
        try:
            budget = self.byte_limit + 1 - self.total_output_bytes
            tail = self._decompressor.flush(max(1, budget))
        except zlib.error as error:
            raise ResearchFetchError(
                "Compressed page response is invalid or corrupted"
            ) from error
        if tail:
            self.total_output_bytes += len(tail)
            if self.total_output_bytes > self.byte_limit:
                raise ResearchFetchError("Page exceeds the response byte limit")
            self._chunks.append(tail)
        if self._decompressor.unconsumed_tail or not self._decompressor.eof:
            if self.total_output_bytes > self.byte_limit:
                raise ResearchFetchError("Page exceeds the response byte limit")
            raise ResearchFetchError("Compressed page response is truncated or incomplete")
        return b"".join(self._chunks)


def _decode_content_bytes(content: bytes, content_encoding: str, byte_limit: int) -> bytes:
    normalized = content_encoding.strip().casefold()
    if normalized not in SUPPORTED_CONTENT_ENCODINGS:
        raise ResearchFetchError(f"Unsupported page content encoding: {normalized}")
    if normalized in {"", "identity"}:
        if len(content) > byte_limit:
            raise ResearchFetchError("Page exceeds the response byte limit")
        return content
    decompressor = _BoundedStreamDecompressor(normalized, byte_limit)
    for offset in range(0, len(content), DECOMPRESS_SLICE_BYTES):
        decompressor.feed(content[offset : offset + DECOMPRESS_SLICE_BYTES])
    return decompressor.finish()


class SafePageFetcher:
    accepted_content_types: ClassVar[set[str]] = {
        "text/html",
        "application/xhtml+xml",
        "text/plain",
        "text/markdown",
        "application/pdf",
    }
    redirect_statuses: ClassVar[set[int]] = {301, 302, 303, 307, 308}

    def __init__(
        self,
        *,
        timeout_seconds: float = 10,
        max_duration_seconds: float = 45,
        max_bytes: int = 2_000_000,
        max_redirects: int = 3,
        max_concurrency: int = 4,
        host_delay_seconds: float = 1,
        respect_robots: bool = True,
        robots_cache_seconds: int = 3600,
        resolver: AddressResolver | None = None,
        request: RequestFunction | None = None,
    ) -> None:
        if timeout_seconds <= 0 or max_duration_seconds <= 0 or max_bytes <= 0:
            raise ValueError("Timeouts and response byte limit must be positive")
        if (
            max_redirects < 0
            or max_concurrency <= 0
            or host_delay_seconds < 0
            or robots_cache_seconds <= 0
        ):
            raise ValueError("Redirect, concurrency, and host-delay limits are invalid")
        self.timeout_seconds = timeout_seconds
        self.max_duration_seconds = max_duration_seconds
        self.max_bytes = max_bytes
        self.max_redirects = max_redirects
        self.host_delay_seconds = host_delay_seconds
        self.respect_robots = respect_robots
        self.robots_cache_seconds = robots_cache_seconds
        self._resolver = resolver or _resolve_public_addresses
        self._request = request or self._request_once
        self._slots = BoundedSemaphore(max_concurrency)
        self._pace_lock = Lock()
        self._next_host_request: dict[str, float] = {}
        self._robots_lock = Lock()
        self._robots_cache: dict[str, tuple[float, RobotFileParser, float]] = {}
        self._host_delay_overrides: dict[str, float] = {}

    def fetch(
        self,
        url: str,
        *,
        skip_robots: bool = False,
        max_bytes: int | None = None,
    ) -> FetchedPage:
        byte_limit = self.max_bytes if max_bytes is None else min(self.max_bytes, max_bytes)
        if byte_limit <= 0:
            raise ResearchFetchError("Page fetch has no remaining byte budget")
        current_url = _normalize_http_url(url)
        if self.respect_robots and not skip_robots:
            self._enforce_robots(current_url)
        deadline = time.monotonic() + self.max_duration_seconds
        if not self._slots.acquire(timeout=self.max_duration_seconds):
            raise ResearchFetchError("Maximum concurrent page fetches reached")
        owns_slot = True
        try:
            for redirect_count in range(self.max_redirects + 1):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResearchFetchError("Page fetch exceeded its time budget")
                parsed = _parse_validated_url(current_url)
                host = parsed.hostname
                if host is None:
                    raise ResearchFetchError("Page URL must include a hostname")
                addresses = self._resolver(host, min(self.timeout_seconds, remaining))
                if not addresses:
                    raise ResearchFetchError("Page hostname did not resolve to a public address")
                address = _select_public_address(addresses)
                self._pace_host(host, deadline)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResearchFetchError("Page fetch exceeded its time budget")
                response = self._request(
                    current_url,
                    address,
                    min(self.timeout_seconds, remaining),
                    byte_limit,
                    deadline,
                )
                if time.monotonic() > deadline:
                    raise ResearchFetchError("Page fetch exceeded its time budget")
                if response.status in self.redirect_statuses:
                    location = response.headers.get("location")
                    if not location:
                        raise ResearchFetchError("Redirect response did not include a location")
                    if redirect_count >= self.max_redirects:
                        raise ResearchFetchError("Page exceeded the redirect limit")
                    current_url = _normalize_http_url(urljoin(current_url, location))
                    if self.respect_robots and not skip_robots:
                        self._slots.release()
                        owns_slot = False
                        try:
                            self._enforce_robots(current_url)
                        finally:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0 or not self._slots.acquire(timeout=remaining):
                                raise ResearchFetchError(
                                    "Page fetch exceeded its time or concurrency budget"
                                )
                            owns_slot = True
                    continue
                if not 200 <= response.status < 300:
                    raise ResearchFetchHTTPError(response.status)
                content_type = response.headers.get("content-type", "")
                media_type = content_type.partition(";")[0].strip().casefold()
                if media_type not in self.accepted_content_types:
                    raise ResearchFetchError("Page has an unsupported content type")
                content_encoding = (
                    response.headers.get("content-encoding", "identity").strip().casefold()
                )
                decoded_content = _decode_content_bytes(
                    response.content,
                    content_encoding,
                    byte_limit,
                )
                return FetchedPage(
                    url=current_url,
                    content_type=content_type,
                    content=decoded_content,
                    content_sha256=hashlib.sha256(decoded_content).hexdigest(),
                )
            raise ResearchFetchError("Page exceeded the redirect limit")
        finally:
            if owns_slot:
                self._slots.release()

    def _pace_host(self, host: str, deadline: float) -> None:
        with self._pace_lock:
            now = time.monotonic()
            allowed_at = self._next_host_request.get(host, now)
            host_delay = max(
                self.host_delay_seconds,
                self._host_delay_overrides.get(host, 0),
            )
            self._next_host_request[host] = max(now, allowed_at) + host_delay
        delay = max(0, allowed_at - now)
        if delay > 0:
            if time.monotonic() + delay > deadline:
                raise ResearchFetchError("Page fetch exceeded its time budget")
            time.sleep(delay)

    def _enforce_robots(self, url: str) -> None:
        parsed = urlsplit(url)
        if parsed.hostname is None:
            raise ResearchFetchError("Page URL must include a hostname")
        origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
        now = time.monotonic()
        with self._robots_lock:
            cached = self._robots_cache.get(origin)
            if cached is not None and cached[0] > now:
                parser = cached[1]
                crawl_delay = cached[2]
            else:
                robots_url = f"{origin}/robots.txt"
                parser = RobotFileParser(robots_url)
                try:
                    page = self.fetch(robots_url, skip_robots=True)
                    parser.parse(page.decode().splitlines())
                except ResearchFetchHTTPError as error:
                    if error.status_code not in {404, 410}:
                        raise ResearchFetchError(
                            f"Could not verify robots policy (HTTP {error.status_code})"
                        ) from error
                    parser.parse([])
                crawl_delay = parser.crawl_delay("SYNQRA-ResearchBot") or 0
                request_rate = parser.request_rate("SYNQRA-ResearchBot")
                if request_rate is not None and request_rate.requests > 0:
                    crawl_delay = max(
                        crawl_delay,
                        request_rate.seconds / request_rate.requests,
                    )
                with self._pace_lock:
                    self._host_delay_overrides[parsed.hostname] = crawl_delay
                self._robots_cache[origin] = (
                    time.monotonic() + self.robots_cache_seconds,
                    parser,
                    crawl_delay,
                )
        if not parser.can_fetch("SYNQRA-ResearchBot", url):
            raise ResearchFetchError("Page is disallowed by its robots.txt policy")

    def _request_once(
        self,
        url: str,
        address: str,
        timeout_seconds: float,
        max_bytes: int,
        deadline: float,
    ) -> _Response:
        parsed = _parse_validated_url(url)
        hostname = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if hostname is None:
            raise ResearchFetchError("Page URL must include a hostname")
        parsed_ip = ipaddress.ip_address(address)
        family = socket.AF_INET6 if parsed_ip.version == 6 else socket.AF_INET
        raw_socket = socket.socket(family, socket.SOCK_STREAM)
        connection: socket.socket = raw_socket
        response: http.client.HTTPResponse | None = None
        try:
            raw_socket.settimeout(timeout_seconds)
            sockaddr = (address, port, 0, 0) if family == socket.AF_INET6 else (address, port)
            raw_socket.connect(sockaddr)
            if parsed.scheme == "https":
                connection = ssl.create_default_context().wrap_socket(
                    raw_socket,
                    server_hostname=hostname,
                )
            request_target = parsed.path or "/"
            if parsed.query:
                request_target += f"?{parsed.query}"
            host_header = f"[{hostname}]" if family == socket.AF_INET6 else hostname
            default_port = 443 if parsed.scheme == "https" else 80
            if port != default_port:
                host_header += f":{port}"
            request_bytes = (
                f"GET {request_target} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "User-Agent: SYNQRA-ResearchBot/1.0\r\n"
                "Accept: text/html, application/xhtml+xml, text/plain, text/markdown, "
                "application/pdf\r\n"
                "Accept-Encoding: gzip, deflate, identity\r\n"
                "Connection: close\r\n\r\n"
            ).encode("ascii")
            connection.sendall(request_bytes)
            response = http.client.HTTPResponse(connection)
            response.begin()
            headers = {key.casefold(): value.strip() for key, value in response.getheaders()}
            if response.status in self.redirect_statuses:
                return _Response(response.status, headers, b"")
            content_encoding = headers.get("content-encoding", "identity").strip().casefold()
            if content_encoding not in SUPPORTED_CONTENT_ENCODINGS:
                raise ResearchFetchError(f"Unsupported page content encoding: {content_encoding}")
            is_compressed = content_encoding in {"gzip", "x-gzip", "deflate"}
            wire_limit = max(max_bytes * 2, max_bytes + 65536) if is_compressed else max_bytes
            content_length = headers.get("content-length")
            if content_length is not None:
                try:
                    if int(content_length) > wire_limit:
                        raise ResearchFetchError("Page exceeds the response byte limit")
                except ValueError as error:
                    raise ResearchFetchError("Page returned an invalid content length") from error
            decompressor = (
                _BoundedStreamDecompressor(content_encoding, max_bytes)
                if is_compressed
                else None
            )
            chunks: list[bytes] = []
            wire_bytes = 0
            while wire_bytes <= wire_limit:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ResearchFetchError("Page fetch exceeded its time budget")
                pending = isinstance(connection, ssl.SSLSocket) and connection.pending() > 0
                if not pending and not select([connection], [], [], remaining)[0]:
                    raise ResearchFetchError("Page fetch exceeded its time budget")
                chunk = response.read1(min(64 * 1024, wire_limit + 1 - wire_bytes))
                if not chunk:
                    break
                wire_bytes += len(chunk)
                if wire_bytes > wire_limit:
                    raise ResearchFetchError("Page exceeds the response byte limit")
                if decompressor is not None:
                    decompressor.feed(chunk)
                else:
                    chunks.append(chunk)
            if decompressor is not None:
                content = decompressor.finish()
                normalized_headers = {**headers, "content-encoding": "identity"}
                return _Response(response.status, normalized_headers, content)
            content = b"".join(chunks)
            if len(content) > max_bytes:
                raise ResearchFetchError("Page exceeds the response byte limit")
            return _Response(response.status, headers, content)
        except ResearchFetchError:
            raise
        except (OSError, ssl.SSLError, http.client.HTTPException) as error:
            raise ResearchFetchError("Page request failed or timed out") from error
        finally:
            if response is not None:
                response.close()
            connection.close()


def _normalize_http_url(url: str) -> str:
    if len(url) > 4096:
        raise ResearchFetchError("Page URL is too long")
    try:
        parsed = urlsplit(url.strip())
        hostname = parsed.hostname
        port = parsed.port
    except ValueError as error:
        raise ResearchFetchError("Page URL is malformed") from error
    if parsed.scheme.casefold() not in {"http", "https"}:
        raise ResearchFetchError("Only HTTP and HTTPS page URLs are allowed")
    if parsed.username is not None or parsed.password is not None:
        raise ResearchFetchError("Page URL credentials are not allowed")
    if not hostname:
        raise ResearchFetchError("Page URL must include a hostname")
    normalized_host = hostname.rstrip(".").encode("idna").decode("ascii").lower()
    if normalized_host in {"localhost"} or normalized_host.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise ResearchFetchError("Local and internal hostnames are not allowed")
    try:
        literal_address = ipaddress.ip_address(normalized_host)
    except ValueError:
        literal_address = None
    if literal_address is not None:
        _require_public_address(literal_address)
    if port is not None and port not in {80, 443}:
        raise ResearchFetchError("Only standard HTTP and HTTPS ports are allowed")
    netloc = f"[{normalized_host}]" if ":" in normalized_host else normalized_host
    if port is not None:
        netloc += f":{port}"
    return urlunsplit(
        (
            parsed.scheme.casefold(),
            netloc,
            quote(parsed.path or "/", safe="/%:@!$&'()*+,;=-._~"),
            quote(parsed.query, safe="/?&=;:+,%@!$'()*-._~"),
            "",
        )
    )


def _parse_validated_url(url: str):
    parsed = urlsplit(url)
    if not parsed.hostname:
        raise ResearchFetchError("Page URL must include a hostname")
    return parsed


def _resolve_public_addresses(host: str, timeout_seconds: float) -> list[str]:
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        _require_public_address(literal)
        return [str(literal)]

    resolver = dns.resolver.Resolver(configure=True)
    resolver.timeout = timeout_seconds
    resolver.lifetime = timeout_seconds
    addresses: set[str] = set()
    deadline = time.monotonic() + timeout_seconds
    try:
        for record_type in ("A", "AAAA"):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ResearchFetchError(
                    "Page hostname could not be resolved within its time budget"
                )
            try:
                answer = resolver.resolve(
                    host,
                    record_type,
                    lifetime=remaining,
                    raise_on_no_answer=False,
                )
            except dns.resolver.NoAnswer:
                continue
            for record in answer:
                address = ipaddress.ip_address(record.address)
                _require_public_address(address)
                addresses.add(str(address))
    except dns.resolver.NXDOMAIN as error:
        raise ResearchFetchError("Page hostname does not exist") from error
    except (dns.resolver.NoNameservers, dns.exception.Timeout) as error:
        raise ResearchFetchError("Page hostname could not be resolved safely") from error
    if not addresses:
        raise ResearchFetchError("Page hostname did not resolve to a public address")
    return sorted(addresses)


def _select_public_address(addresses: list[str]) -> str:
    if not addresses:
        raise ResearchFetchError("Page hostname did not resolve to a public address")
    for address in addresses:
        try:
            parsed = ipaddress.ip_address(address)
        except ValueError as error:
            raise ResearchFetchError("DNS returned an invalid address") from error
        _require_public_address(parsed)
    return addresses[0]


def _require_public_address(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        _require_public_address(address.ipv4_mapped)
        return
    if (
        not address.is_global
        or address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_multicast
        or address.is_reserved
        or address.is_unspecified
    ):
        raise ResearchFetchError("Page hostname resolved to a non-public address")
