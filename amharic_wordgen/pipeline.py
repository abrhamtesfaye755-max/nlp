"""Persist verifier outcomes and morphological evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator

from .linguistics import VerificationDecision, Verifier
from .storage import CandidateStore


@dataclass(frozen=True)
class BatchDecisionCounts:
    accepted: int
    borderline: int
    rejected: int


class VerificationPipeline:
    """Join in-memory evidence components to the durable decision/audit tables."""

    def __init__(self, store: CandidateStore, verifier: Verifier) -> None:
        self.store = store
        self.verifier = verifier
        self.store.bind_normalization_profile(verifier.normalizer.profile_id)

    def verify_one(
        self, surface: str, source_uri: str | None = None
    ) -> VerificationDecision:
        return next(self.verify_iter([surface], source_uri=source_uri))

    def verify_iter(
        self,
        surfaces: Iterable[str],
        source_uri: str | None = None,
        batch_size: int = 256,
    ) -> Iterator[VerificationDecision]:
        """Verify a stream with bounded memory and one durable transaction per batch."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        pending_decisions: list[VerificationDecision] = []
        pending_rows: list[tuple[str, str, str, float, str, dict[str, object]]] = []
        pending_morph: list[tuple[str, str, object]] = []
        analyzer = self.verifier.analyzer

        def flush() -> list[VerificationDecision]:
            if not pending_decisions:
                return []
            self.store.save_verification_batch(pending_rows, pending_morph)
            output = list(pending_decisions)
            pending_decisions.clear()
            pending_rows.clear()
            pending_morph.clear()
            return output

        for surface in surfaces:
            decision = self.verifier.verify(surface)
            evidence = dict(decision.evidence)
            if source_uri is not None:
                evidence["source_uri"] = source_uri
            pending_decisions.append(decision)
            pending_rows.append(
                (
                    decision.canonical_key,
                    decision.surface,
                    decision.outcome,
                    decision.confidence,
                    decision.reason,
                    evidence,
                )
            )
            if decision.canonical_key and analyzer is not None:
                pending_morph.append(
                    (
                        decision.canonical_key,
                        analyzer.analyzer_id,
                        evidence.get("morph_analyses", []),
                    )
                )
            if len(pending_decisions) >= batch_size:
                yield from flush()
        yield from flush()

    def verify_many(
        self, surfaces: Iterable[str], source_uri: str | None = None
    ) -> tuple[list[VerificationDecision], BatchDecisionCounts]:
        decisions = list(self.verify_iter(surfaces, source_uri=source_uri))
        counts = BatchDecisionCounts(
            accepted=sum(item.outcome == "accept" for item in decisions),
            borderline=sum(item.outcome == "review" for item in decisions),
            rejected=sum(item.outcome == "reject" for item in decisions),
        )
        return decisions, counts
