"""Composable lexical, morphology, and character-language-model evidence."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
import difflib
import math
from typing import Iterable, Mapping, Protocol, Sequence

from .normalization import Normalizer


@dataclass(frozen=True)
class MorphAnalysis:
    surface: str
    lemma: str
    root: str | None
    pos: str | None
    segmentation: tuple[str, ...]
    features: Mapping[str, str]
    analyzer_id: str
    confidence: float


class MorphAnalyzer(Protocol):
    analyzer_id: str

    def analyze(self, surface: str) -> Sequence[MorphAnalysis]: ...


class LanguageScorer(Protocol):
    """Adapter boundary for a statistical or neural scorer.

    Score scales are model-specific and must be calibrated before thresholds are shared.
    """

    def score(self, word: str) -> float: ...


class AffixStrippingAnalyzer:
    """Evidence-only baseline; requires a stem lexicon and explicit affix inventory."""

    def __init__(
        self,
        stems: Iterable[str],
        prefixes: Iterable[str] = (),
        suffixes: Iterable[str] = (),
        max_depth: int = 2,
        analyzer_id: str = "affix-stripper-v1",
    ) -> None:
        if max_depth < 0:
            raise ValueError("max_depth must be non-negative")
        self.stems = set(stems)
        self.prefixes = tuple(sorted(set(prefixes), key=len, reverse=True))
        self.suffixes = tuple(sorted(set(suffixes), key=len, reverse=True))
        self.max_depth = max_depth
        self.analyzer_id = analyzer_id

    def analyze(self, surface: str) -> Sequence[MorphAnalysis]:
        found: dict[tuple[str, tuple[str, ...]], MorphAnalysis] = {}
        State = tuple[str, tuple[str, ...], tuple[str, ...]]
        frontier: list[State] = [(surface, (), ())]
        seen: set[State] = {(surface, (), ())}
        depth = 0
        while frontier and depth <= self.max_depth:
            next_frontier: list[State] = []
            for current, prefixes, suffixes in frontier:
                if current in self.stems:
                    segmentation = (*prefixes, current, *reversed(suffixes))
                    found[(current, segmentation)] = MorphAnalysis(
                        surface=surface,
                        lemma=current,
                        root=None,
                        pos=None,
                        segmentation=segmentation,
                        features={},
                        analyzer_id=self.analyzer_id,
                        confidence=0.65 if depth else 0.8,
                    )
                if depth == self.max_depth:
                    continue
                for prefix in self.prefixes:
                    if current.startswith(prefix) and len(current) > len(prefix):
                        stem = current[len(prefix):]
                        state = (stem, (*prefixes, prefix), suffixes)
                        if state not in seen:
                            seen.add(state)
                            next_frontier.append(state)
                for suffix in self.suffixes:
                    if current.endswith(suffix) and len(current) > len(suffix):
                        stem = current[:-len(suffix)]
                        state = (stem, prefixes, (*suffixes, suffix))
                        if state not in seen:
                            seen.add(state)
                            next_frontier.append(state)
            frontier = next_frontier
            depth += 1
        return tuple(found.values())


class CharNgramModel:
    """Tiny add-k character LM returning mean natural-log probability per char."""

    def __init__(self, n: int = 3, add_k: float = 0.1) -> None:
        if n < 1 or add_k <= 0:
            raise ValueError("n must be >= 1 and add_k must be > 0")
        self.n = n
        self.add_k = add_k
        self.counts: Counter[tuple[tuple[str, ...], str]] = Counter()
        self.context_totals: Counter[tuple[str, ...]] = Counter()
        self.vocabulary: set[str] = {"</s>"}

    def fit(self, words: Iterable[str]) -> "CharNgramModel":
        return self.fit_weighted((word, 1) for word in words)

    def fit_weighted(self, word_counts: Iterable[tuple[str, int]]) -> "CharNgramModel":
        """Fit using corpus token counts without repeating strings in memory."""
        self.counts.clear()
        self.context_totals.clear()
        self.vocabulary = {"</s>"}
        for word, weight in word_counts:
            if weight <= 0:
                continue
            chars = list(word)
            self.vocabulary.update(chars)
            sequence = ["<s>"] * (self.n - 1) + chars + ["</s>"]
            for index in range(self.n - 1, len(sequence)):
                context = tuple(sequence[index - self.n + 1:index]) if self.n > 1 else ()
                symbol = sequence[index]
                self.counts[(context, symbol)] += weight
                self.context_totals[context] += weight
        return self

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "add_k": self.add_k,
            "counts": [[list(context), symbol, count]
                       for (context, symbol), count in sorted(self.counts.items())],
            "context_totals": [[list(context), count]
                               for context, count in sorted(self.context_totals.items())],
            "vocabulary": sorted(self.vocabulary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "CharNgramModel":
        model = cls(n=int(data["n"]), add_k=float(data["add_k"]))
        model.counts = Counter({
            (tuple(str(item) for item in row[0]), str(row[1])): int(row[2])
            for row in data.get("counts", [])  # type: ignore[union-attr]
        })
        model.context_totals = Counter({
            tuple(str(item) for item in row[0]): int(row[1])
            for row in data.get("context_totals", [])  # type: ignore[union-attr]
        })
        model.vocabulary = {str(item) for item in data.get("vocabulary", [])}  # type: ignore[union-attr]
        return model

    def score(self, word: str) -> float:
        if not self.context_totals:
            return float("-inf")
        chars = list(word)
        sequence = ["<s>"] * (self.n - 1) + chars + ["</s>"]
        log_probability = 0.0
        count = 0
        vocab_size = len(self.vocabulary) + 1
        for index in range(self.n - 1, len(sequence)):
            context = tuple(sequence[index - self.n + 1:index]) if self.n > 1 else ()
            symbol = sequence[index]
            numerator = self.counts[(context, symbol)] + self.add_k
            denominator = self.context_totals[context] + self.add_k * vocab_size
            log_probability += math.log(numerator / denominator)
            count += 1
        return log_probability / max(count, 1)


class WordNgramModel:
    """Add-k word-level language model trained on sentence token sequences."""

    def __init__(self, n: int = 3, add_k: float = 0.1) -> None:
        if n < 1 or add_k <= 0:
            raise ValueError("n must be >= 1 and add_k must be > 0")
        self.n = n
        self.add_k = add_k
        self.counts: Counter[tuple[tuple[str, ...], str]] = Counter()
        self.context_totals: Counter[tuple[str, ...]] = Counter()
        self.vocabulary: set[str] = {"</s>"}

    def fit(self, sentences: Iterable[Sequence[str]]) -> "WordNgramModel":
        self.counts.clear()
        self.context_totals.clear()
        self.vocabulary = {"</s>"}
        for words in sentences:
            if not words:
                continue
            self.vocabulary.update(words)
            sequence = ["<s>"] * (self.n - 1) + list(words) + ["</s>"]
            for index in range(self.n - 1, len(sequence)):
                context = tuple(sequence[index - self.n + 1:index]) if self.n > 1 else ()
                symbol = sequence[index]
                self.counts[(context, symbol)] += 1
                self.context_totals[context] += 1
        return self

    def score(self, words: Sequence[str]) -> float:
        if not self.context_totals or not words:
            return float("-inf")
        sequence = ["<s>"] * (self.n - 1) + list(words) + ["</s>"]
        log_probability = 0.0
        events = 0
        vocab_size = len(self.vocabulary) + 1
        for index in range(self.n - 1, len(sequence)):
            context = tuple(sequence[index - self.n + 1:index]) if self.n > 1 else ()
            symbol = sequence[index]
            numerator = self.counts[(context, symbol)] + self.add_k
            denominator = self.context_totals[context] + self.add_k * vocab_size
            log_probability += math.log(numerator / denominator)
            events += 1
        return log_probability / max(events, 1)

    def to_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "add_k": self.add_k,
            "counts": [[list(context), symbol, count]
                       for (context, symbol), count in sorted(self.counts.items())],
            "context_totals": [[list(context), count]
                               for context, count in sorted(self.context_totals.items())],
            "vocabulary": sorted(self.vocabulary),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> "WordNgramModel":
        model = cls(n=int(data["n"]), add_k=float(data["add_k"]))
        model.counts = Counter({
            (tuple(str(item) for item in row[0]), str(row[1])): int(row[2])
            for row in data.get("counts", [])  # type: ignore[union-attr]
        })
        model.context_totals = Counter({
            tuple(str(item) for item in row[0]): int(row[1])
            for row in data.get("context_totals", [])  # type: ignore[union-attr]
        })
        model.vocabulary = {str(item) for item in data.get("vocabulary", [])}  # type: ignore[union-attr]
        return model


@dataclass(frozen=True)
class VerificationDecision:
    canonical_key: str
    surface: str
    outcome: str
    confidence: float
    reason: str
    evidence: Mapping[str, object]


class Verifier:
    """Conservative fusion; exact auto-acceptance is an explicit trust-policy option."""

    def __init__(
        self,
        normalizer: Normalizer,
        lexicon: Iterable[str],
        accept_exact: bool = False,
        analyzer: MorphAnalyzer | None = None,
        char_lm: CharNgramModel | None = None,
        neural_scorer: LanguageScorer | None = None,
        min_char_logprob: float = -4.0,
        min_neural_score: float | None = None,
        fuzzy_threshold: float = 0.88,
        fuzzy_scan_limit: int = 100_000,
    ) -> None:
        self.normalizer = normalizer
        self.lexicon = set(lexicon)
        self._ordered_lexicon = sorted(self.lexicon)
        self.accept_exact = accept_exact
        self.analyzer = analyzer
        self.char_lm = char_lm
        self.neural_scorer = neural_scorer
        self.min_char_logprob = min_char_logprob
        self.min_neural_score = min_neural_score
        self.fuzzy_threshold = fuzzy_threshold
        self.fuzzy_scan_limit = fuzzy_scan_limit

    def _fuzzy_match(self, key: str) -> tuple[str | None, float]:
        if len(self.lexicon) > self.fuzzy_scan_limit:
            return None, 0.0
        match = difflib.get_close_matches(
            key, self._ordered_lexicon, n=1, cutoff=self.fuzzy_threshold
        )
        if not match:
            return None, 0.0
        return match[0], difflib.SequenceMatcher(None, key, match[0]).ratio()

    def verify(self, surface: str) -> VerificationDecision:
        key = self.normalizer.canonicalize_token(surface)
        if not key:
            return VerificationDecision("", surface, "reject", 0.0, "not_an_ethiopic_word", {})
        if key in self.lexicon:
            outcome = "accept" if self.accept_exact else "review"
            reason = (
                "exact_trusted_lexicon_hit"
                if self.accept_exact
                else "exact_corpus_lexicon_hit"
            )
            return VerificationDecision(
                key, surface, outcome, 0.99 if self.accept_exact else 0.8, reason,
                {"lexicon_hit": True, "auto_accept_enabled": self.accept_exact},
            )

        analyses = list(self.analyzer.analyze(key)) if self.analyzer else []
        lm_score = self.char_lm.score(key) if self.char_lm else None
        neural_score = self.neural_scorer.score(key) if self.neural_scorer else None
        fuzzy_key, fuzzy_score = self._fuzzy_match(key)
        evidence: dict[str, object] = {
            "morph_analyses": [asdict(item) for item in analyses],
            "char_logprob_per_char": lm_score,
            "neural_score": neural_score,
            "fuzzy_key": fuzzy_key,
            "fuzzy_similarity": fuzzy_score,
        }

        if fuzzy_key:
            return VerificationDecision(
                key, surface, "review", min(0.95, 0.55 + 0.4 * fuzzy_score),
                "fuzzy_lexicon_neighbor", evidence,
            )
        char_ok = lm_score is None or lm_score >= self.min_char_logprob
        neural_ok = (
            neural_score is None
            or self.min_neural_score is None
            or neural_score >= self.min_neural_score
        )
        if analyses and char_ok and neural_ok:
            confidence = min(0.9, 0.55 + max(a.confidence for a in analyses) * 0.35)
            return VerificationDecision(
                key, surface, "review", confidence, "morphology_supported_oov", evidence
            )
        if (lm_score is not None and not char_ok) or (
            neural_score is not None and not neural_ok
        ):
            return VerificationDecision(
                key, surface, "reject", 0.05, "low_language_model_likelihood", evidence
            )
        if (lm_score is not None or neural_score is not None) and char_ok and neural_ok:
            return VerificationDecision(
                key, surface, "review", 0.55, "language_model_supported_oov", evidence
            )
        return VerificationDecision(
            key, surface, "reject", 0.1, "no_lexicon_or_morphology_evidence", evidence
        )
