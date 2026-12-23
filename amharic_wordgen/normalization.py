"""Conservative Ethiopic-aware normalization and tokenization."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import unicodedata
from typing import Mapping


URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
ETHIOPIC_PUNCTUATION = frozenset("፡።፣፤፥፦፧፨")


def is_ethiopic_letter(char: str) -> bool:
    """Recognize encoded Ethiopic letters without assuming Amharic membership."""
    if len(char) != 1 or not unicodedata.category(char).startswith("L"):
        return False
    return unicodedata.name(char, "").startswith("ETHIOPIC")


def is_ethiopic_mark(char: str) -> bool:
    return len(char) == 1 and unicodedata.category(char).startswith("M") and (
        "ETHIOPIC" in unicodedata.name(char, "")
    )


@dataclass(frozen=True)
class Normalizer:
    """A named-by-caller normalization profile; equivalences are opt-in."""

    orthographic_map: Mapping[str, str] = field(default_factory=dict)
    preserve_punctuation: bool = False
    remove_urls: bool = True
    keep_non_ethiopic_text: bool = True

    def __post_init__(self) -> None:
        for source, target in self.orthographic_map.items():
            if len(source) != 1 or len(target) != 1:
                raise ValueError("orthographic_map must map one Unicode character to one character")

    @property
    def profile_id(self) -> str:
        policy = {
            "version": "ethiopic-tokenizer-v1",
            "unicode_database_version": unicodedata.unidata_version,
            "orthographic_map": dict(sorted(self.orthographic_map.items())),
            "preserve_punctuation": self.preserve_punctuation,
            "remove_urls": self.remove_urls,
            "keep_non_ethiopic_text": self.keep_non_ethiopic_text,
        }
        encoded = json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:20]

    def clean_text(
        self,
        text: str,
        *,
        ethiopic_only: bool = False,
        preserve_punctuation: bool | None = None,
        preserve_newlines: bool = False,
    ) -> str:
        """Normalize document text, optionally removing every non-Ethiopic character.

        ``ethiopic_only`` is for the saved cleaned-corpus view. The standard profile
        remains stable for lexicon keys; tokenization always emits Ethiopic words only.
        """
        value = unicodedata.normalize("NFC", text)
        if self.remove_urls:
            value = URL_RE.sub(" ", value)
        keep_punctuation = self.preserve_punctuation if preserve_punctuation is None else preserve_punctuation

        output: list[str] = []
        for char in value:
            category = unicodedata.category(char)
            if char == "\u1361":  # ETHIOPIC WORDSPACE
                output.append(" ")
            elif char in ETHIOPIC_PUNCTUATION:
                output.append(char if keep_punctuation else " ")
            elif char in "\r\n" and preserve_newlines:
                output.append("\n")
            elif category in {"Cc", "Cf", "Cs"}:
                output.append(" ")
            elif (ethiopic_only or not self.keep_non_ethiopic_text) and not (
                is_ethiopic_letter(char) or is_ethiopic_mark(char) or char.isspace()
            ):
                output.append(" ")
            else:
                output.append(char)

        joined = "".join(output)
        if preserve_newlines:
            return "\n".join(" ".join(line.split()) for line in joined.splitlines())
        return " ".join(joined.split())

    def canonicalize_token(self, token: str) -> str:
        value = unicodedata.normalize("NFC", token)
        if not value:
            return ""
        value = "".join(self.orthographic_map.get(char, char) for char in value)
        value = unicodedata.normalize("NFC", value)
        if not any(is_ethiopic_letter(char) for char in value):
            return ""
        if not all(is_ethiopic_letter(char) or is_ethiopic_mark(char) for char in value):
            return ""
        return value

    def tokenize(self, text: str) -> list[str]:
        """Return contiguous Ethiopic letter runs; punctuation/Latin are boundaries."""
        cleaned = self.clean_text(text)
        words: list[str] = []
        current: list[str] = []
        for char in cleaned:
            if is_ethiopic_letter(char) or (current and is_ethiopic_mark(char)):
                current.append(char)
                continue
            if current:
                token = self.canonicalize_token("".join(current))
                if token:
                    words.append(token)
                current.clear()
        if current:
            token = self.canonicalize_token("".join(current))
            if token:
                words.append(token)
        return words
