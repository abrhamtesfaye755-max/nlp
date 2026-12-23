"""Crawler unit and integration checks; no public network requests are made."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
import tempfile
import threading
import unittest
import zipfile
from io import BytesIO

from amharic_wordgen.crawler import (
    CrawlConfig,
    CrawlerEngine,
    FetchResult,
    assert_public_url,
    canonicalize_url,
    ethiopic_script_score,
    extract_web_document,
    url_digest,
)
from amharic_wordgen.normalization import Normalizer
from amharic_wordgen.storage import CandidateStore
from amharic_wordgen.web import create_app


class CrawlerUnitTests(unittest.TestCase):
    def test_url_canonicalization_removes_tracking_and_fragments(self) -> None:
        value = canonicalize_url("HTTPS://Example.COM//amharic/?utm_source=x&b=2#section")
        self.assertEqual(value, "https://example.com/amharic/?b=2")
        self.assertEqual(canonicalize_url("../news", "https://example.org/am/"),
                         "https://example.org/news")

    def test_ssrf_guard_rejects_local_destinations_without_network(self) -> None:
        for url in ("http://127.0.0.1/", "http://10.0.0.1/", "http://localhost/"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                assert_public_url(url)

    def test_ethiopic_ratio_and_boilerplate_extraction(self) -> None:
        score = ethiopic_script_score("Amharic አማርኛ")
        self.assertEqual(score["ethiopic_letters"], 4)
        self.assertGreater(score["ratio"], 0.3)
        text, title, links = extract_web_document(
            '<html><title>አማርኛ ርዕስ</title><nav>ignore አማርኛ</nav>'
            '<main>ቋንቋ በሰዎች</main><footer>ignore ቋንቋ</footer>'
            '<a href="/news">የአማርኛ ዜና</a></html>'.encode(),
            "text/html; charset=utf-8",
        )
        self.assertNotIn("ignore", text)
        self.assertNotIn("ignore", title)
        self.assertIn("ቋንቋ", text)
        self.assertEqual(links, [("/news", "የአማርኛ ዜና")])


class CrawlerIntegrationTests(unittest.TestCase):
    def test_engine_indexes_mock_page_with_durable_url_and_word_dedup(self) -> None:
        store = CandidateStore(":memory:")
        normalizer = Normalizer()
        run_id = "mock-run"
        config = CrawlConfig(
            max_depth=0,
            max_pages=5,
            max_pages_per_domain=5,
            max_domains=2,
            concurrency=1,
            min_ethiopic_letters=5,
            min_script_ratio=0.1,
        )
        store.create_crawl_run(run_id, config.__dict__)
        url = "https://example.org/am"
        store.add_crawl_frontier([{
            "canonical_url": url,
            "url_hash": url_digest(url),
            "domain": "example.org",
            "depth": 0,
            "priority": 1.0,
            "anchor_text": "seed",
            "discovered_from": None,
        }], config.max_domains, run_id)
        item = store.claim_crawl_frontier(1, run_id)[0]
        engine = CrawlerEngine(store, normalizer, config, run_id, threading.Event(), threading.Event())

        async def allowed(_url: str) -> bool:
            return True

        async def fetch(_url: str) -> FetchResult:
            body = (
                "<html><title>የአማርኛ ዜና</title><nav>ignore</nav>"
                "<main>አማርኛ ቋንቋ አማርኛ</main></html>"
            ).encode("utf-8")
            return FetchResult(url, 200, "text/html; charset=utf-8", body)

        engine.robots.allowed = allowed  # type: ignore[method-assign]
        engine._fetch_html = fetch  # type: ignore[method-assign]
        asyncio.run(engine._process(item))
        metrics = store.crawl_stats(run_id)
        self.assertEqual(metrics["pages"], 1)
        self.assertEqual(metrics["amharic_pages"], 1)
        self.assertEqual(store.lexicon_size(), 2)
        frequencies = {word: frequency for word, frequency, _docs in store.lexicon_training_rows()}
        self.assertEqual(frequencies["አማርኛ"], 2)
        self.assertEqual(frequencies["ቋንቋ"], 1)
        store.close()

    def test_streaming_exports_include_filters_and_zip_bundle(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = create_app(str(Path(temp_dir) / "crawl-test.sqlite"))
            store: CandidateStore = app.extensions["candidate_store"]
            store.ingest_document(
                "memory://dictionary", "1" * 64, "text/plain", {},
                {"አማርኛ": ("አማርኛ", 4), "ቋንቋ": ("ቋንቋ", 1)},
                cleaned_text="አማርኛ ቋንቋ",
                token_count=5,
                normalization_profile=Normalizer().profile_id,
            )
            client = app.test_client()
            txt = client.get("/crawler/export/txt?dataset=all&min_frequency=2")
            self.assertEqual(txt.status_code, 200)
            self.assertEqual(txt.data.decode("utf-8"), "አማርኛ\n")
            jsonl = client.get("/crawler/export/jsonl?dataset=all")
            self.assertIn('"word":"ቋንቋ"', jsonl.data.decode("utf-8"))
            zipped = client.get("/crawler/export/zip?dataset=all")
            with zipfile.ZipFile(BytesIO(zipped.data)) as archive:
                self.assertEqual(set(archive.namelist()), {"words.jsonl", "metadata.json"})
                self.assertIn("አማርኛ", archive.read("words.jsonl").decode("utf-8"))
            zipped.close()
            store.close()
            # Flask has no app shutdown hook; close this test's rotating log so
            # Windows can remove the temporary directory immediately.
            logger = logging.getLogger("fidel.crawler")
            temp_log = (Path(temp_dir) / "logs" / "crawler.log").resolve()
            for handler in list(logger.handlers):
                if Path(getattr(handler, "baseFilename", "")).resolve() == temp_log:
                    logger.removeHandler(handler)
                    handler.close()


if __name__ == "__main__":
    unittest.main()
