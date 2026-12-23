"""Corpus-derived, persistent character LM and morphology hypotheses."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from .linguistics import CharNgramModel, WordNgramModel
from .normalization import Normalizer
from .storage import CandidateStore


MODEL_ID = "corpus-brain-v1"


def _affix_hypotheses(rows: list[tuple[str, int, int]], min_stems: int = 3) -> list[dict[str, Any]]:
    """Find productive boundary substrings as evidence, not gold morpheme labels."""
    inventories: dict[str, dict[str, dict[str, Any]]] = {
        "prefix_hypothesis": {}, "suffix_hypothesis": {}
    }
    for word, frequency, _document_count in rows:
        # Ethiopic code points represent syllabic Fidel forms. These are surface
        # boundary hypotheses only; no root-and-pattern claim is inferred here.
        for size in (1, 2):
            if len(word) <= size + 1:
                continue
            for kind, form, stem in (
                ("prefix_hypothesis", word[:size], word[size:]),
                ("suffix_hypothesis", word[-size:], word[:-size]),
            ):
                bucket = inventories[kind].setdefault(
                    form, {"stems": set(), "token_support": 0, "examples": []}
                )
                bucket["stems"].add(stem)
                bucket["token_support"] += frequency
                if len(bucket["examples"]) < 5:
                    bucket["examples"].append(word)

    results: list[dict[str, Any]] = []
    for kind, forms in inventories.items():
        for form, bucket in forms.items():
            stem_types = len(bucket["stems"])
            if stem_types < min_stems:
                continue
            results.append({
                "kind": kind,
                "form": form,
                "supporting_stem_types": stem_types,
                "token_support": int(bucket["token_support"]),
                "productivity": stem_types / (stem_types + 5.0),
                "examples": bucket["examples"],
            })
    return sorted(
        results,
        key=lambda item: (-item["supporting_stem_types"], -item["token_support"], item["form"]),
    )


class CorpusLearner:
    """Build and persist a compact model snapshot from the deduplicated lexicon."""

    def __init__(self, store: CandidateStore, normalizer: Normalizer) -> None:
        self.store = store
        self.normalizer = normalizer

    def rebuild(self) -> dict[str, Any]:
        rows = self.store.lexicon_training_rows()
        token_count = sum(frequency for _word, frequency, _docs in rows)
        document_count = self.store.dashboard_stats()["documents"]
        model = CharNgramModel(n=3, add_k=0.1).fit_weighted(
            (word, frequency) for word, frequency, _docs in rows
        )
        sentences: list[list[str]] = []
        for document_text in self.store.cleaned_document_corpus():
            for segment in re.split(r"[\r\n።፤፧፨]+", document_text):
                words = self.normalizer.tokenize(segment)
                if words:
                    sentences.append(words)
        word_model = WordNgramModel(n=3, add_k=0.1).fit(sentences)
        morphemes = _affix_hypotheses(rows)
        model_payload = {
            "character_lm": model.to_dict(),
            "word_lm": word_model.to_dict(),
            "morphology": {
                "method": "corpus_boundary_productivity_v1",
                "warning": "Affix forms are unvalidated hypotheses; root-and-pattern analysis needs a dedicated analyzer.",
                "minimum_distinct_stems": 3,
            },
        }
        metrics = {
            "documents": document_count,
            "token_occurrences": token_count,
            "unique_ethiopic_forms": len(rows),
            "duplicate_token_occurrences_removed": max(0, token_count - len(rows)),
            "prefix_hypotheses": sum(item["kind"] == "prefix_hypothesis" for item in morphemes),
            "suffix_hypotheses": sum(item["kind"] == "suffix_hypothesis" for item in morphemes),
            "lm_order": model.n,
            "lm_vocabulary": len(model.vocabulary),
            "word_lm_order": word_model.n,
            "word_lm_vocabulary": len(word_model.vocabulary),
            "sentences_learned": len(sentences),
            "training_source": "frequency-weighted unique canonical lexicon plus cleaned document sentence sequences",
        }
        encoded = json.dumps(
            {"metrics": metrics, "model": model_payload, "morphemes": morphemes},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        content_sha256 = hashlib.sha256(encoded).hexdigest()
        self.store.save_learned_model(
            model_id=MODEL_ID,
            model_type="char-and-word-trigram-plus-boundary-hypotheses",
            normalization_profile=self.normalizer.profile_id,
            document_count=document_count,
            token_count=token_count,
            lexicon_size=len(rows),
            content_sha256=content_sha256,
            metrics=metrics,
            model=model_payload,
            morphemes=morphemes,
        )
        return {"metrics": metrics, "content_sha256": content_sha256}


def load_character_lm(store: CandidateStore) -> CharNgramModel | None:
    """Load the on-disk scorer; return None until any corpus model is available."""
    snapshot = store.load_learned_model(MODEL_ID)
    if not snapshot:
        return None
    model = snapshot["model"].get("character_lm")
    return CharNgramModel.from_dict(model) if model else None


def load_word_lm(store: CandidateStore) -> WordNgramModel | None:
    snapshot = store.load_learned_model(MODEL_ID)
    if not snapshot:
        return None
    model = snapshot["model"].get("word_lm")
    return WordNgramModel.from_dict(model) if model else None
