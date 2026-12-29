import logging
from collections.abc import Callable
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

from app.core.config import Settings
from app.research.api_models import (
    DiscoverRequest,
    ProviderSearchError,
)
from app.research.connectors import (
    OPENALEX_ID_PATTERN,
    ArxivProvider,
    ConnectorError,
    CrossrefProvider,
    OpenAlexProvider,
    ProviderHttpClient,
    PubMedProvider,
    SearxngProvider,
    SemanticScholarProvider,
    SourceSearchProvider,
)
from app.research.models import EvidenceLocator, EvidenceSpan, ResearchSource, SourceCandidate
from app.research.store import ResearchRepository

logger = logging.getLogger(__name__)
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

    def _provider_factories(self) -> dict[str, ProviderFactory]:
        return {
            "openalex": lambda: OpenAlexProvider(
                self.client,
                contact_email=self.settings.research_contact_email,
            ),
            "crossref": lambda: CrossrefProvider(
                self.client,
                contact_email=self.settings.research_contact_email,
            ),
            "arxiv": lambda: ArxivProvider(self.client),
            "semantic_scholar": lambda: SemanticScholarProvider(self.client),
            "pubmed": lambda: PubMedProvider(self.client),
            "searxng": lambda: SearxngProvider(
                self.settings.research_web_search_url,
                self.client,
            ),
        }

    def discover(
        self,
        workspace_id: UUID,
        owner_sub: str,
        request: DiscoverRequest,
    ) -> tuple[list[ResearchSource], list[SourceCandidate], list[ProviderSearchError]]:
        workspace = self.repository.get_workspace(workspace_id, owner_sub)
        if workspace is None:
            raise ValueError("Research workspace not found")

        factories = self._provider_factories()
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
        sources = self._persist_candidates(workspace_id, owner_sub, candidates)
        return sources, candidates, errors

    def snowball_related_sources(
        self,
        workspace_id: UUID,
        owner_sub: str,
        seed_sources: list[ResearchSource],
        max_related: int = 5,
    ) -> list[ResearchSource]:
        if max_related <= 0 or not seed_sources:
            return []

        seed_identifiers: list[str] = []
        seen_seed_identifiers: set[str] = set()
        existing_keys: set[str] = set()
        seed_source_ids = {source.source_id for source in seed_sources}

        for source in seed_sources:
            for key in self._source_keys(source):
                existing_keys.add(key)
            if len(seed_identifiers) >= 2:
                continue
            identifier = self._openalex_seed_identifier(source)
            if identifier is None:
                continue
            norm_identifier = identifier.casefold()
            if norm_identifier in seen_seed_identifiers:
                continue
            seen_seed_identifiers.add(norm_identifier)
            seed_identifiers.append(identifier)

        if not seed_identifiers:
            return []

        provider = OpenAlexProvider(
            self.client,
            contact_email=self.settings.research_contact_email,
        )
        candidates_by_key: dict[str, SourceCandidate] = {}
        per_seed_limit = min(100, max(1, max_related))

        for identifier in seed_identifiers:
            if len(candidates_by_key) >= max_related:
                break
            try:
                related = provider.fetch_related_works(identifier, limit=per_seed_limit)
            except (ConnectorError, ValueError) as error:
                logger.info(
                    "Citation snowballing skipped for seed '%s': %s",
                    identifier,
                    error,
                )
                continue
            for candidate in related:
                key = self._candidate_key(candidate)
                if key in existing_keys or key in candidates_by_key:
                    continue
                candidates_by_key[key] = candidate
                if len(candidates_by_key) >= max_related:
                    break

        if not candidates_by_key:
            return []

        persisted = self._persist_candidates(
            workspace_id,
            owner_sub,
            list(candidates_by_key.values())[:max_related],
        )
        deduped: list[ResearchSource] = []
        seen_ids = set(seed_source_ids)
        for source in persisted:
            if source.source_id not in seen_ids:
                seen_ids.add(source.source_id)
                deduped.append(source)
        return deduped

    def _persist_candidates(
        self,
        workspace_id: UUID,
        owner_sub: str,
        candidates: list[SourceCandidate],
    ) -> list[ResearchSource]:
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
                    self._abstract_spans(
                        candidate.abstract,
                        source.source_id,
                        candidate.provider,
                    ),
                )
        return sources

    @staticmethod
    def _openalex_seed_identifier(source: ResearchSource) -> str | None:
        if source.external_id:
            match = OPENALEX_ID_PATTERN.match(source.external_id.strip())
            if match:
                return match.group(1).upper()
        if source.doi:
            return source.doi
        return None

    @classmethod
    def _source_keys(cls, source: ResearchSource) -> list[str]:
        keys: list[str] = []
        if source.doi:
            keys.append(f"doi:{source.doi.casefold()}")
        if source.canonical_url:
            keys.append(cls._normalize_url_key(str(source.canonical_url)))
        return keys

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

    @classmethod
    def _candidate_key(cls, candidate: SourceCandidate) -> str:
        if candidate.doi:
            return f"doi:{candidate.doi.casefold()}"
        return cls._normalize_url_key(str(candidate.canonical_url))

    @staticmethod
    def _normalize_url_key(raw_url: str) -> str:
        parsed = urlsplit(raw_url)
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
