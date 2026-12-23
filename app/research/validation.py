from collections.abc import Iterable
from uuid import UUID

from app.research.models import EvidenceSpan, ResearchClaim


def validate_claim_evidence(
    claims: Iterable[ResearchClaim],
    evidence: Iterable[EvidenceSpan],
) -> None:
    validate_claim_evidence_ids(claims, (span.evidence_id for span in evidence))


def validate_claim_evidence_ids(
    claims: Iterable[ResearchClaim],
    evidence_ids: Iterable[UUID],
) -> None:
    available_ids = list(evidence_ids)
    if len(available_ids) != len(set(available_ids)):
        raise ValueError("evidence collection contains duplicate evidence IDs")
    available = set(available_ids)
    for claim in claims:
        missing = set(claim.evidence_ids) - available
        if missing:
            raise ValueError(
                f"claim {claim.claim_id} references evidence not available to this research run"
            )


def validate_workspace_scope(
    workspace_id: UUID,
    sources: Iterable[UUID],
    source_workspace_ids: dict[UUID, UUID],
) -> None:
    for source_id in sources:
        if source_workspace_ids.get(source_id) != workspace_id:
            raise ValueError(
                f"source {source_id} is missing or does not belong to this research workspace"
            )
