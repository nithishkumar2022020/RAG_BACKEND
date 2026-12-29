import gzip
import json
import zlib
from io import BytesIO

import pytest

from app.research.connectors import (
    ArxivProvider,
    ConnectorError,
    CrossrefProvider,
    OpenAlexProvider,
    ProviderHttpClient,
    PubMedProvider,
    SearxngProvider,
    SemanticScholarProvider,
    _read_provider_stream,
)
from app.research.models import ResearchSourceKind, SourceAccessLevel


class FakeProviderClient(ProviderHttpClient):
    def __init__(self, responses: dict[str, tuple[str, bytes]]):
        self.responses = responses
        self.requested_urls: list[str] = []
        super().__init__(
            cache_seconds=60,
            minimum_interval_seconds=0,
            response_loader=self._respond,
        )

    def _respond(self, url, timeout, max_bytes, user_agent):
        self.requested_urls.append(url)
        for prefix, response in self.responses.items():
            if url.startswith(prefix):
                return response
        raise AssertionError(f"Unexpected provider URL: {url}")


def test_openalex_adapter_normalizes_metadata_and_reconstructs_abstract():
    response = {
        "results": [
            {
                "id": "https://openalex.org/W123",
                "doi": "https://doi.org/10.1234/example",
                "title": "Evidence from marine sampling",
                "publication_year": 2024,
                "authorships": [
                    {
                        "author": {
                            "display_name": "A. Researcher",
                            "id": "https://openalex.org/A123",
                        }
                    }
                ],
                "primary_location": {"source": {"display_name": "Marine Studies"}},
                "best_oa_location": {
                    "landing_page_url": "https://journal.example/paper",
                    "pdf_url": "https://journal.example/paper.pdf",
                    "license": "cc-by",
                },
                "abstract_inverted_index": {
                    "The": [0],
                    "study": [1],
                    "found": [2],
                    "microplastics": [3],
                },
            }
        ]
    }
    client = FakeProviderClient(
        {
            "https://api.openalex.org/works?": (
                "application/json",
                json.dumps(response).encode(),
            )
        }
    )
    provider = OpenAlexProvider(client=client, contact_email="researcher@example.org")

    results = provider.search("marine microplastics", limit=4)

    assert len(results) == 1
    candidate = results[0]
    assert candidate.provider == "openalex"
    assert candidate.kind == ResearchSourceKind.SCHOLARLY_RECORD
    assert candidate.access_level == SourceAccessLevel.ABSTRACT
    assert candidate.abstract == "The study found microplastics"
    assert candidate.doi == "10.1234/example"
    assert candidate.authors[0].name == "A. Researcher"
    assert str(candidate.open_access_url) == "https://journal.example/paper.pdf"
    assert "mailto=researcher%40example.org" in client.requested_urls[0]


def test_openalex_fetch_related_works_supports_work_id_and_doi_snowballing():
    related_payload = {
        "results": [
            {
                "id": "https://openalex.org/W999",
                "doi": "https://doi.org/10.1234/citing.1",
                "title": "Follow-up open-access replication",
                "publication_year": 2025,
                "authorships": [{"author": {"display_name": "B. Scholar"}}],
                "primary_location": {"source": {"display_name": "Open Science"}},
                "best_oa_location": {
                    "landing_page_url": "https://journal.example/citing",
                    "pdf_url": "https://journal.example/citing.pdf",
                },
                "abstract_inverted_index": {"Replication": [0], "succeeded": [1]},
            }
        ]
    }
    doi_lookup_payload = {"results": [{"id": "https://openalex.org/W123"}]}
    client = FakeProviderClient(
        {
            "https://api.openalex.org/works?filter=doi%3Ahttps%3A%2F%2Fdoi.org%2F10.1234%2Fexample": (
                "application/json",
                json.dumps(doi_lookup_payload).encode(),
            ),
            "https://api.openalex.org/works?filter=cites%3AW123%2Cis_oa%3Atrue": (
                "application/json",
                json.dumps(related_payload).encode(),
            ),
        }
    )
    provider = OpenAlexProvider(client=client, contact_email="researcher@example.org")

    direct = provider.fetch_related_works("https://openalex.org/W123", limit=3)
    assert len(direct) == 1
    assert direct[0].external_id == "W999"
    assert direct[0].doi == "10.1234/citing.1"
    assert str(direct[0].open_access_url) == "https://journal.example/citing.pdf"

    via_doi = provider.fetch_related_works("10.1234/example", limit=3)
    assert len(via_doi) == 1
    assert via_doi[0].external_id == "W999"

    with pytest.raises(ValueError, match="OpenAlex work ID or valid DOI"):
        provider.fetch_related_works("invalid-identifier")


def test_crossref_adapter_normalizes_jats_metadata_and_published_date():
    body = {
        "message": {
            "items": [
                {
                    "DOI": "10.1234/example.2",
                    "title": ["A review of clean energy"],
                    "author": [{"given": "N.", "family": "Author"}],
                    "published-online": {"date-parts": [[2023, 7, 14]]},
                    "container-title": ["Energy Review"],
                    "publisher": "Publisher",
                    "URL": "https://doi.org/10.1234/example.2",
                    "license": [{"URL": "https://creativecommons.org/licenses/by/4.0/"}],
                    "abstract": "<jats:p>Evidence supports transition.</jats:p>",
                }
            ]
        }
    }
    client = FakeProviderClient(
        {
            "https://api.crossref.org/works?": (
                "application/json",
                json.dumps(body).encode(),
            )
        }
    )
    provider = CrossrefProvider(client)

    candidate = provider.search("clean energy", limit=1)[0]

    assert candidate.provider == "crossref"
    assert candidate.doi == "10.1234/example.2"
    assert candidate.published_at.isoformat() == "2023-07-14"
    assert candidate.publisher == "Energy Review"
    assert candidate.abstract == "Evidence supports transition."
    assert candidate.authors[0].name == "N. Author"


def test_arxiv_adapter_parses_atom_results_without_claiming_full_text_downloaded():
    atom = b"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>https://arxiv.org/abs/2401.01234v2</id>
        <title>  A safe research method </title>
        <summary>Abstract for a safe method.</summary>
        <published>2024-01-03T12:00:00Z</published>
        <author><name>R. Scientist</name></author>
        <arxiv:doi>10.1234/arxiv.doi</arxiv:doi>
      </entry>
    </feed>"""
    client = FakeProviderClient(
        {"https://export.arxiv.org/api/query?": ("application/atom+xml", atom)}
    )
    provider = ArxivProvider(client)

    candidate = provider.search("safe research", limit=5)[0]

    assert candidate.external_id == "2401.01234v2"
    assert str(candidate.canonical_url) == "https://arxiv.org/abs/2401.01234v2"
    assert str(candidate.open_access_url) == "https://arxiv.org/pdf/2401.01234v2"
    assert candidate.access_level == SourceAccessLevel.ABSTRACT
    assert candidate.doi == "10.1234/arxiv.doi"
    assert candidate.published_at.isoformat() == "2024-01-03"


def test_semantic_scholar_adapter_maps_oa_pdf_doi_and_access_levels():
    payload = {
        "total": 2,
        "offset": 0,
        "data": [
            {
                "paperId": "s2-paper-1",
                "title": "Retrieval-Augmented Generation for Science",
                "abstract": "Grounded citations reduce hallucination rates.",
                "year": 2024,
                "publicationDate": "2024-06-15",
                "authors": [{"authorId": "404", "name": "L. Researcher"}],
                "venue": "ACL",
                "externalIds": {"DOI": "10.18653/v1/2024.acl-long.1"},
                "isOpenAccess": True,
                "openAccessPdf": {"url": "https://aclanthology.org/2024.acl-long.1.pdf"},
                "url": "https://www.semanticscholar.org/paper/s2-paper-1",
            },
            {
                "paperId": "s2-paper-2",
                "title": "Closed-Access Benchmark Study",
                "abstract": None,
                "year": 2022,
                "publicationDate": None,
                "authors": [{"authorId": None, "name": "M. Author"}],
                "venue": "",
                "externalIds": {},
                "isOpenAccess": False,
                "openAccessPdf": {"url": ""},
                "url": None,
            },
        ],
    }
    client = FakeProviderClient(
        {
            "https://api.semanticscholar.org/graph/v1/paper/search?": (
                "application/json",
                json.dumps(payload).encode(),
            )
        }
    )
    provider = SemanticScholarProvider(client)

    results = provider.search("retrieval augmented generation", limit=5)

    assert len(results) == 2
    oa_item, metadata_item = results
    assert oa_item.provider == "semantic_scholar"
    assert oa_item.external_id == "s2-paper-1"
    assert oa_item.doi == "10.18653/v1/2024.acl-long.1"
    assert str(oa_item.open_access_url) == "https://aclanthology.org/2024.acl-long.1.pdf"
    assert oa_item.access_level == SourceAccessLevel.FULL_TEXT
    assert oa_item.published_at.isoformat() == "2024-06-15"
    assert oa_item.publisher == "ACL"
    assert oa_item.authors[0].name == "L. Researcher"

    assert metadata_item.access_level == SourceAccessLevel.METADATA
    assert metadata_item.open_access_url is None
    assert (
        str(metadata_item.canonical_url)
        == "https://www.semanticscholar.org/paper/s2-paper-2"
    )
    assert metadata_item.published_at.isoformat() == "2022-01-01"


def test_pubmed_europe_pmc_adapter_maps_biomedical_records_and_oa_pdfs():
    payload = {
        "hitCount": 2,
        "resultList": {
            "result": [
                {
                    "id": "38001234",
                    "source": "MED",
                    "pmid": "38001234",
                    "pmcid": "PMC10987654",
                    "doi": "10.1038/s41591-024-0001-x",
                    "title": "<i>Clinical</i> evaluation of mRNA therapeutics",
                    "authorList": {
                        "author": [
                            {
                                "fullName": "Patel S",
                                "authorId": {"type": "ORCID", "value": "0000-0001-2345-6789"},
                            }
                        ]
                    },
                    "journalTitle": "Nature Medicine",
                    "firstPublicationDate": "2024-03-21",
                    "abstractText": "<h4>Background</h4><p>Significant efficacy observed.</p>",
                    "isOpenAccess": "Y",
                },
                {
                    "id": "38009999",
                    "source": "MED",
                    "pmid": "38009999",
                    "title": "Subscription-only trial summary",
                    "journalTitle": "Clinical Trials",
                    "firstPublicationDate": "2023-11-02",
                    "abstractText": "Trial cohort outcomes.",
                    "isOpenAccess": "N",
                },
            ]
        },
    }
    client = FakeProviderClient(
        {
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search?": (
                "application/json",
                json.dumps(payload).encode(),
            )
        }
    )
    provider = PubMedProvider(client)

    results = provider.search("mRNA therapeutics", limit=5)

    assert len(results) == 2
    oa_article, abstract_article = results
    assert oa_article.provider == "pubmed"
    assert oa_article.external_id == "38001234"
    assert oa_article.title == "Clinical evaluation of mRNA therapeutics"
    assert oa_article.doi == "10.1038/s41591-024-0001-x"
    assert str(oa_article.canonical_url) == "https://europepmc.org/article/MED/38001234"
    assert (
        str(oa_article.open_access_url)
        == "https://europepmc.org/backend/ptpmcrender.fcgi?accid=PMC10987654&blobtype=pdf"
    )
    assert oa_article.access_level == SourceAccessLevel.FULL_TEXT
    assert oa_article.publisher == "Nature Medicine"
    assert oa_article.published_at.isoformat() == "2024-03-21"
    assert oa_article.abstract == "Background Significant efficacy observed."
    assert oa_article.authors[0].identifier == "0000-0001-2345-6789"

    assert abstract_article.open_access_url is None
    assert abstract_article.access_level == SourceAccessLevel.ABSTRACT


def test_searxng_adapter_uses_configured_origin_and_keeps_snippet_as_metadata():
    base_url = "https://search.internal.example/searxng/"
    expected_url = (
        "https://search.internal.example/searxng/search?"
        "q=climate+methods&format=json&pageno=1"
    )
    body = {
        "results": [
            {
                "id": "result-1",
                "title": "Climate methods",
                "url": "https://journal.example/climate",
                "content": "A short search snippet.",
                "publishedDate": "2022-05-10",
            }
        ]
    }
    client = FakeProviderClient(
        {expected_url: ("application/json", json.dumps(body).encode())}
    )
    provider = SearxngProvider(base_url, client)

    candidate = provider.search("climate methods", limit=3)[0]

    assert candidate.provider == "searxng"
    assert candidate.kind == ResearchSourceKind.WEB_PAGE
    assert candidate.access_level == SourceAccessLevel.METADATA
    assert candidate.snippet == "A short search snippet."
    assert candidate.published_at.isoformat() == "2022-05-10"
    assert client.requested_urls == [expected_url]


def test_connector_errors_are_explicit_for_invalid_responses_and_provider_urls():
    client = FakeProviderClient(
        {"https://api.openalex.org/works?": ("text/html", b"<html>login</html>")}
    )

    with pytest.raises(ConnectorError, match="non-JSON"):
        OpenAlexProvider(client).search("climate")
    with pytest.raises(ValueError, match="HTTP"):
        SearxngProvider("file:///tmp/searx")
    with pytest.raises(ValueError, match="1 to 2000"):
        OpenAlexProvider(client).search(" ")
    with pytest.raises(ValueError, match="between 1 and 100"):
        CrossrefProvider(client).search("climate", limit=1000)


def test_provider_client_caches_and_rejects_cross_origin_urls():
    calls = []

    def load(url, timeout, max_bytes, user_agent):
        calls.append(url)
        return "application/json", b'{"ok":true}'

    client = ProviderHttpClient(
        cache_seconds=60,
        minimum_interval_seconds=0,
        response_loader=load,
    )

    assert client.get_json("https://api.example/items", "https://api.example") == {"ok": True}
    assert client.get_json("https://api.example/items", "https://api.example") == {"ok": True}
    assert calls == ["https://api.example/items"]
    with pytest.raises(ConnectorError, match="outside its configured origin"):
        client.get_json("https://other.example/items", "https://api.example")


def test_provider_stream_supports_gzip_deflate_and_blocks_zip_bombs():
    raw_json = json.dumps({"results": [{"ok": True}]}).encode()
    assert (
        _read_provider_stream(BytesIO(gzip.compress(raw_json)), "gzip", 4096, 8192)
        == raw_json
    )
    assert (
        _read_provider_stream(BytesIO(zlib.compress(raw_json)), "deflate", 4096, 8192)
        == raw_json
    )
    assert (
        _read_provider_stream(BytesIO(zlib.compress(raw_json)[2:-4]), "deflate", 4096, 8192)
        == raw_json
    )

    bomb = gzip.compress(b"X" * 200_000)
    with pytest.raises(ConnectorError, match="exceeded the byte limit"):
        _read_provider_stream(BytesIO(bomb), "gzip", 2048, 65536)
