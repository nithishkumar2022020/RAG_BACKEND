from collections.abc import Callable
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

from app.core.config import Settings
from app.research.api_models import (
    DiscoverRequest,
    ProviderSearchError,
)
from app.research.connectors import (
    ArxivProvider,
    ConnectorError,
    CrossrefProvider,
    OpenAlexProvider,
    ProviderHttpClient,
    SearxngProvider,
    SourceSearchProvider,
)
from app.research.models import EvidenceLocator, EvidenceSpan, ResearchSource, SourceCandidate
from app.research.store import ResearchRepository

ProviderFactory = Callable[[], SourceSearchProvider]


class DiscoveryUnavailable(Exception):
    def __init__(self, errors: list[ProviderSearchError]) -> None:
        self.errors = errors
        super().__init__("All requested research providers failed")


class ResearchDiscoveryService:
    def __init__(self, settings: Settings, repository: ResearchRepository) -> None:
        self.settings = settings
        self.repository = repository
        self.client = ProviderHttpClient(
            timeout_seconds=settings.research_web_search_timeout_seconds,
        )

    def discover(
        self,
        workspace_id: UUID,
        owner_sub: str,
        request: DiscoverRequest,
    ) -> tuple[list[ResearchSource], list[SourceCandidate], list[ProviderSearchError]]:
        workspace = self.repository.get_workspace(workspace_id, owner_sub)
        if workspace is None:
            raise ValueError("Research workspace not found")

        factories: dict[str, ProviderFactory] = {
            "openalex": lambda: OpenAlexProvider(
                self.client,
                contact_email=self.settings.research_contact_email,
            ),
            "crossref": lambda: CrossrefProvider(
                self.client,
                contact_email=self.settings.research_contact_email,
            ),
            "arxiv": lambda: ArxivProvider(self.client),
            "searxng": lambda: SearxngProvider(
                self.settings.research_web_search_url,
                self.client,
            ),
        }
        candidates_by_key: dict[str, SourceCandidate] = {}
        errors: list[ProviderSearchError] = []
        for provider_name in request.providers:
            try:
                provider = factories[provider_name]()
                results = provider.search(request.query, request.limit_per_provider)
                for candidate in results:
                    key = self._candidate_key(candidate)
                    candidates_by_key.setdefault(key, candidate)
            except (ConnectorError, ValueError) as error:
                errors.append(
                    ProviderSearchError(
                        provider=provider_name,
                        message=str(error) or "Provider response could not be processed",
                    )
                )

        if len(errors) == len(request.providers):
            raise DiscoveryUnavailable(errors)

        candidates = list(candidates_by_key.values())[: request.max_results]
        sources: list[ResearchSource] = []
        for candidate in candidates:
            source = self.repository.add_source(
                candidate.to_research_source(workspace_id),
                owner_sub,
            )
            sources.append(source)
            if candidate.abstract:
                self.repository.add_evidence(
                    workspace_id,
                    owner_sub,
                    self._abstract_spans(candidate.abstract, source.source_id, candidate.provider),
                )
        return sources, candidates, errors

    @staticmethod
    def _abstract_spans(
        abstract: str,
        source_id: UUID,
        provider: str,
        maximum_characters: int = 5000,
    ) -> list[EvidenceSpan]:
        spans = []
        start = 0
        while start < len(abstract):
            end = min(start + maximum_characters, len(abstract))
            if end < len(abstract):
                split_at = abstract.rfind(" ", start + 1, end)
                if split_at > start:
                    end = split_at
            text = abstract[start:end]
            spans.append(
                EvidenceSpan(
                    source_id=source_id,
                    locator=EvidenceLocator(
                        section="Abstract",
                        start_offset=start,
                        end_offset=end,
                    ),
                    text=text,
                    extraction_method=f"{provider}_abstract",
                )
            )
            start = end
            while start < len(abstract) and abstract[start].isspace():
                start += 1
        return spans

    @staticmethod
    def _candidate_key(candidate: SourceCandidate) -> str:
        if candidate.doi:
            return f"doi:{candidate.doi.casefold()}"
        parsed = urlsplit(str(candidate.canonical_url))
        normalized_url = urlunsplit(
            (
                parsed.scheme.casefold(),
                parsed.netloc.casefold(),
                parsed.path,
                parsed.query,
                "",
            )
        )
        return f"url:{normalized_url}"
