from hashlib import sha256
from types import SimpleNamespace

import pytest

from app.research.fetcher import ResearchFetchError, SafePageFetcher

PUBLIC_IP = "93.184.216.34"


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.org/page",
        "http://user:password@example.org/page",
        "http://localhost/page",
        "http://service.internal/page",
        "http://127.0.0.1/page",
        "http://169.254.169.254/latest/meta-data/",
        "http://example.org:8080/page",
    ],
)
def test_fetcher_rejects_unsafe_url_forms_before_network_access(url: str):
    fetcher = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: pytest.fail("unsafe URL reached DNS"),
        request=lambda *args: pytest.fail("unsafe URL reached HTTP"),
        host_delay_seconds=0,
    )

    with pytest.raises(ResearchFetchError):
        fetcher.fetch(url)


def test_fetcher_rejects_dns_answers_containing_any_non_public_address():
    fetcher = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP, "10.0.0.8"],
        request=lambda *args: pytest.fail("unsafe DNS result reached HTTP"),
        host_delay_seconds=0,
    )

    with pytest.raises(ResearchFetchError, match="non-public"):
        fetcher.fetch("https://public.example/article")


def test_every_redirect_target_is_revalidated_before_request():
    request_urls = []

    def request(url, address, timeout, max_bytes, deadline):
        request_urls.append(url)
        return SimpleNamespace(
            status=302,
            headers={"location": "http://127.0.0.1/private"},
            content=b"",
        )

    fetcher = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=request,
        host_delay_seconds=0,
    )

    with pytest.raises(ResearchFetchError, match="non-public"):
        fetcher.fetch("https://public.example/article")

    assert request_urls == ["https://public.example/article"]


def test_fetcher_bounds_redirects_content_type_and_body_size():
    calls = 0

    def redirect_forever(url, address, timeout, max_bytes, deadline):
        nonlocal calls
        calls += 1
        return SimpleNamespace(
            status=302,
            headers={"location": "/next"},
            content=b"",
        )

    redirect_limited = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=redirect_forever,
        max_redirects=1,
        host_delay_seconds=0,
    )
    with pytest.raises(ResearchFetchError, match="redirect limit"):
        redirect_limited.fetch("https://public.example/article")
    assert calls == 2

    unsupported_content = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=lambda *args: SimpleNamespace(
            status=200,
            headers={"content-type": "application/octet-stream"},
            content=b"pdf",
        ),
        host_delay_seconds=0,
    )
    with pytest.raises(ResearchFetchError, match="unsupported content type"):
        unsupported_content.fetch("https://public.example/file")

    pdf_fetcher = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=lambda *args: SimpleNamespace(
            status=200,
            headers={"content-type": "application/pdf"},
            content=b"%PDF-test",
        ),
        host_delay_seconds=0,
    )
    assert pdf_fetcher.fetch("https://public.example/file.pdf").content_type == "application/pdf"

    oversized = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=lambda *args: SimpleNamespace(
            status=200,
            headers={"content-type": "text/plain"},
            content=b"0123456789",
        ),
        max_bytes=5,
        host_delay_seconds=0,
    )
    with pytest.raises(ResearchFetchError, match="byte limit"):
        oversized.fetch("https://public.example/large")

    requested_byte_limits = []
    run_budget_limited = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=lambda url, address, timeout, max_bytes, deadline: _oversized_response(
            requested_byte_limits,
            max_bytes,
        ),
        max_bytes=100,
        host_delay_seconds=0,
    )
    with pytest.raises(ResearchFetchError, match="byte limit"):
        run_budget_limited.fetch("https://public.example/budget", max_bytes=5)
    assert requested_byte_limits == [5]


def _oversized_response(requested_byte_limits, max_bytes):
    requested_byte_limits.append(max_bytes)
    return SimpleNamespace(
        status=200,
        headers={"content-type": "text/plain"},
        content=b"123456",
    )


def test_fetcher_returns_final_url_and_content_hash():
    responses = iter(
        [
            SimpleNamespace(
                status=302,
                headers={"location": "https://cdn.example/article"},
                content=b"",
            ),
            SimpleNamespace(
                status=200,
                headers={"content-type": "text/plain; charset=utf-8"},
                content=b"Evidence",
            ),
        ]
    )
    fetcher = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=lambda *args: next(responses),
        host_delay_seconds=0,
    )

    page = fetcher.fetch("https://public.example/article")

    assert page.url == "https://cdn.example/article"
    assert page.decode() == "Evidence"
    assert page.content_sha256 == sha256(b"Evidence").hexdigest()


def test_fetcher_rejects_response_after_total_time_budget():
    def delayed_request(url, address, timeout, max_bytes, deadline):
        import time

        time.sleep(0.02)
        return SimpleNamespace(
            status=200,
            headers={"content-type": "text/plain"},
            content=b"late",
        )

    fetcher = SafePageFetcher(
        respect_robots=False,
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=delayed_request,
        max_duration_seconds=0.01,
        host_delay_seconds=0,
    )

    with pytest.raises(ResearchFetchError, match="time budget"):
        fetcher.fetch("https://public.example/slow")


def test_fetcher_enforces_and_caches_robots_policy():
    urls = []

    def request(url, address, timeout, max_bytes, deadline):
        urls.append(url)
        if url.endswith("/robots.txt"):
            return SimpleNamespace(
                status=200,
                headers={"content-type": "text/plain"},
                content=b"User-agent: SYNQRA-ResearchBot\nDisallow: /private\n",
            )
        return SimpleNamespace(
            status=200,
            headers={"content-type": "text/plain"},
            content=b"public page",
        )

    fetcher = SafePageFetcher(
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=request,
        host_delay_seconds=0,
    )

    assert fetcher.fetch("https://public.example/article").content == b"public page"
    assert fetcher.fetch("https://public.example/another").content == b"public page"
    assert urls.count("https://public.example/robots.txt") == 1


def test_fetcher_fails_closed_when_robots_policy_blocks_page_or_is_unavailable():
    def disallow(url, address, timeout, max_bytes, deadline):
        if url.endswith("/robots.txt"):
            return SimpleNamespace(
                status=200,
                headers={"content-type": "text/plain"},
                content=b"User-agent: *\nDisallow: /\n",
            )
        pytest.fail("disallowed path reached HTTP")

    fetcher = SafePageFetcher(
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=disallow,
        host_delay_seconds=0,
    )
    with pytest.raises(ResearchFetchError, match="disallowed"):
        fetcher.fetch("https://public.example/private")

    unavailable = SafePageFetcher(
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=lambda *args: SimpleNamespace(
            status=503,
            headers={"content-type": "text/plain"},
            content=b"temporarily unavailable",
        ),
        host_delay_seconds=0,
    )
    with pytest.raises(ResearchFetchError, match="Could not verify robots policy"):
        unavailable.fetch("https://public.example/article")


def test_cross_host_redirect_checks_destination_robots_policy():
    requests = []

    def request(url, address, timeout, max_bytes, deadline):
        requests.append(url)
        if url == "https://public.example/robots.txt":
            return SimpleNamespace(
                status=404,
                headers={"content-type": "text/plain"},
                content=b"",
            )
        if url == "https://public.example/article":
            return SimpleNamespace(
                status=302,
                headers={"location": "https://cdn.example/blocked"},
                content=b"",
            )
        if url == "https://cdn.example/robots.txt":
            return SimpleNamespace(
                status=200,
                headers={"content-type": "text/plain"},
                content=b"User-agent: *\nDisallow: /blocked\n",
            )
        pytest.fail("robots-disallowed redirect destination reached HTTP")

    fetcher = SafePageFetcher(
        resolver=lambda host, timeout: [PUBLIC_IP],
        request=request,
        host_delay_seconds=0,
    )

    with pytest.raises(ResearchFetchError, match="disallowed"):
        fetcher.fetch("https://public.example/article")

    assert requests == [
        "https://public.example/robots.txt",
        "https://public.example/article",
        "https://cdn.example/robots.txt",
    ]
