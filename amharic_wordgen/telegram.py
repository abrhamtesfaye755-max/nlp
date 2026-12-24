"""Telegram Bot API webhook collection for public or authorized group sources."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import hmac
import json
import re
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from .normalization import Normalizer
from .storage import CandidateStore


MAX_UPDATE_BYTES = 1024 * 1024
WEBHOOK_SECRET_RE = re.compile(r"^[A-Za-z0-9_-]{1,256}$")


class TelegramAPIError(RuntimeError):
    """A safe Telegram API error that never includes the bot token or request URL."""


def telegram_api(token: str, method: str, values: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Call one Telegram Bot API method without exposing credential-bearing URLs."""
    if not token or not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise TelegramAPIError("The Telegram bot token is missing or has an invalid format.")
    endpoint = f"https://api.telegram.org/bot{token}/{method}"
    body = urlencode({key: str(value) for key, value in (values or {}).items()}).encode("utf-8")
    req = Request(endpoint, data=body, method="POST", headers={
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": "FidelLabTelegramCollector/1.0",
    })
    try:
        with urlopen(req, timeout=8) as response:
            raw = response.read(64 * 1024)
    except HTTPError as exc:
        raw = exc.read(64 * 1024)
        description = "request rejected"
        try:
            description = str(json.loads(raw.decode("utf-8")).get("description") or description)
        except (UnicodeDecodeError, json.JSONDecodeError, AttributeError):
            pass
        raise TelegramAPIError(f"Telegram API {method} failed: {description[:240]}") from None
    except (URLError, TimeoutError, OSError):
        raise TelegramAPIError(f"Could not reach Telegram API method {method}.") from None

    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise TelegramAPIError(f"Telegram API {method} returned invalid JSON.") from None
    if not isinstance(payload, dict) or payload.get("ok") is not True:
        description = str(payload.get("description", "request failed")) if isinstance(payload, dict) else "invalid response"
        raise TelegramAPIError(f"Telegram API {method} failed: {description[:240]}")
    return payload


def register_webhook(token: str, secret: str, public_base_url: str) -> str:
    """Register the app's HTTPS webhook and return its public endpoint URL."""
    base = public_base_url.strip().rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Set PUBLIC_BASE_URL or RENDER_EXTERNAL_URL to the app's HTTPS address.")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("The public base URL must contain only the site origin, without a path or query.")
    if not WEBHOOK_SECRET_RE.fullmatch(secret):
        raise ValueError("TELEGRAM_WEBHOOK_SECRET must use 1–256 letters, digits, underscores, or hyphens.")
    webhook_url = base + "/telegram/webhook"
    telegram_api(token, "setWebhook", {
        "url": webhook_url,
        "secret_token": secret,
        "allowed_updates": json.dumps(["message", "channel_post", "my_chat_member"]),
        "drop_pending_updates": "false",
    })
    return webhook_url


def get_webhook_info(token: str) -> dict[str, Any]:
    result = telegram_api(token, "getWebhookInfo").get("result")
    if not isinstance(result, dict):
        raise TelegramAPIError("Telegram returned invalid webhook status.")
    return result


class TelegramCollector:
    """Ingest enabled Telegram channel/group posts through the existing NLP pipeline."""

    def __init__(self, store: CandidateStore, normalizer: Normalizer) -> None:
        self.store = store
        self.normalizer = normalizer

    @staticmethod
    def _chat_details(chat: Mapping[str, Any]) -> tuple[str, str, str, str]:
        chat_id = str(chat.get("id", "")).strip()
        kind = str(chat.get("type", "")).casefold()
        username = str(chat.get("username", "")).strip().lstrip("@")
        title = str(chat.get("title") or chat.get("username") or f"Telegram {kind or 'source'} {chat_id}")
        return chat_id, kind, username, title[:300]

    def handle_update(self, update: Mapping[str, Any]) -> str:
        """Handle a single Bot API update; disabled and private chats are ignored."""
        membership = update.get("my_chat_member")
        if isinstance(membership, dict):
            chat = membership.get("chat")
            if isinstance(chat, dict):
                chat_id, kind, username, title = self._chat_details(chat)
                if chat_id and kind in {"channel", "group", "supergroup"}:
                    self.store.discover_telegram_source(chat_id, username, title, kind)
                    new_member = membership.get("new_chat_member")
                    status = str(new_member.get("status", "")) if isinstance(new_member, dict) else ""
                    if status in {"left", "kicked"}:
                        self.store.set_telegram_source_enabled(chat_id, False)
            return "source_discovered"

        post = update.get("channel_post") or update.get("message")
        if not isinstance(post, dict):
            return "ignored_update"
        chat = post.get("chat")
        if not isinstance(chat, dict):
            return "ignored_update"
        chat_id, kind, username, title = self._chat_details(chat)
        if not chat_id or kind not in {"channel", "group", "supergroup"}:
            return "ignored_chat"

        source = self.store.discover_telegram_source(chat_id, username, title, kind)
        if not source["enabled"]:
            return "source_disabled"
        text = post.get("text") or post.get("caption") or ""
        if not isinstance(text, str) or not text.strip() or len(text) > 100_000:
            return "empty_or_oversized"

        cleaned = self.normalizer.clean_text(
            text, ethiopic_only=True, preserve_punctuation=True, preserve_newlines=True
        )
        tokens = self.normalizer.tokenize(cleaned)
        token_counts: dict[str, tuple[str, int]] = {}
        for token in tokens:
            if 2 <= len(token) <= 40:
                previous = token_counts.get(token)
                token_counts[token] = (token, (previous[1] if previous else 0) + 1)
        if not token_counts:
            return "no_ethiopic_words"
        accepted_token_count = sum(frequency for _surface, frequency in token_counts.values())

        message_id = str(post.get("message_id", "")).strip()
        if not message_id:
            return "missing_message_id"
        content_hash = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()
        event_key = hashlib.sha256(
            f"{chat_id}\0{message_id}\0{content_hash}".encode("utf-8")
        ).hexdigest()
        if self.store.telegram_message_seen(event_key):
            return "duplicate"
        posted_at = post.get("date")
        try:
            posted_at_utc = datetime.fromtimestamp(int(posted_at), timezone.utc).isoformat()
        except (TypeError, ValueError, OSError, OverflowError):
            posted_at_utc = datetime.now(timezone.utc).isoformat()

        source_uri = f"telegram://{chat_id}/{message_id}"
        metadata = {
            "provider": "telegram_bot_api",
            "chat_id": chat_id,
            "chat_type": kind,
            "chat_username": username,
            "chat_title": title,
            "message_id": message_id,
            "posted_at_utc": posted_at_utc,
            "content_sha256": content_hash,
        }
        self.store.ingest_document(
            source_uri, content_hash, "text/plain", metadata, token_counts,
            cleaned_text=cleaned, token_count=accepted_token_count,
            normalization_profile=self.normalizer.profile_id,
        )
        self.store.record_telegram_message(
            event_key=event_key,
            update_id=str(update.get("update_id", "")),
            chat_id=chat_id,
            message_id=message_id,
            content_sha256=content_hash,
            posted_at_utc=posted_at_utc,
            token_count=accepted_token_count,
        )
        return "ingested"


def verify_webhook_secret(expected: str, supplied: str) -> bool:
    return bool(expected) and hmac.compare_digest(expected, supplied)
