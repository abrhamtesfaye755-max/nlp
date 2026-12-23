"""Local web interface for Amharic corpus learning and verification."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import math
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from typing import Any
import zipfile

from flask import (
    Flask, Response, flash, jsonify, redirect, render_template, request,
    send_file, session, stream_with_context, url_for,
)

from .crawler import CrawlConfig, CrawlerController
from .learning import CorpusLearner, load_character_lm, load_word_lm
from .linguistics import Verifier
from .normalization import Normalizer
from .pipeline import VerificationPipeline
from .storage import CandidateStore


MAX_VERIFY_PER_REQUEST = 500


def create_app(db_path: str | None = None) -> Flask:
    configured_path = db_path or os.environ.get("DATABASE_URL") or "data/amharic.sqlite"
    uses_postgres = configured_path.startswith(("postgres://", "postgresql://"))
    absolute_db_path = (
        configured_path if uses_postgres
        else str(Path(configured_path).expanduser().resolve())
    )
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    app.config["DB_PATH"] = absolute_db_path
    app.config["DB_LABEL"] = "PostgreSQL" if uses_postgres else Path(absolute_db_path).name
    data_directory = (
        Path(os.environ.get("APP_DATA_DIR", "/tmp/amharic-nlp")).expanduser().resolve()
        if uses_postgres else Path(absolute_db_path).parent
    )
    log_directory = data_directory / "logs"
    log_directory.mkdir(parents=True, exist_ok=True)
    crawler_logger = logging.getLogger("fidel.crawler")
    crawler_logger.setLevel(logging.INFO)
    if not any(getattr(handler, "baseFilename", "") == str(log_directory / "crawler.log") for handler in crawler_logger.handlers):
        handler = RotatingFileHandler(
            log_directory / "crawler.log", maxBytes=5 * 1024 * 1024,
            backupCount=3, encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        crawler_logger.addHandler(handler)

    store = CandidateStore(absolute_db_path)
    normalizer = Normalizer()
    store.bind_normalization_profile(normalizer.profile_id)
    app.extensions["candidate_store"] = store
    app.extensions["normalizer"] = normalizer
    crawler = CrawlerController(store, normalizer)
    app.extensions["crawler_controller"] = crawler

    @app.template_filter("number")
    def number_filter(value: Any) -> str:
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    @app.context_processor
    def inject_shell_state() -> dict[str, Any]:
        return {
            "db_label": app.config["DB_LABEL"],
            "local_url": f"http://127.0.0.1:5050",
        }

    @app.get("/")
    def dashboard() -> str:
        return render_template(
            "dashboard.html",
            title="Overview",
            active_page="dashboard",
            stats=store.dashboard_stats(),
            documents=store.recent_documents(5),
            decisions=store.recent_decisions(6),
        )

    @app.route("/learning", methods=["GET", "POST"])
    def learning() -> str:
        if request.method == "POST":
            if not store.lexicon_size():
                flash("There are no Amharic source words to learn yet. Start a crawler run first.", "info")
                return redirect(url_for("learning"))
            try:
                learned = CorpusLearner(store, normalizer).rebuild()
            except Exception as exc:
                flash(f"Model rebuild failed: {exc}", "error")
            else:
                flash(
                    f"Saved a new corpus brain snapshot: "
                    f"{learned['metrics']['unique_ethiopic_forms']:,} unique forms, "
                    f"{learned['metrics']['token_occurrences']:,} token occurrences.",
                    "success",
                )
            return redirect(url_for("learning"))
        snapshot = store.load_learned_model()
        if store.lexicon_size() and (snapshot is None or "word_lm" not in snapshot["model"]):
            try:
                CorpusLearner(store, normalizer).rebuild()
                snapshot = store.load_learned_model()
            except Exception as exc:
                flash(f"Initial model build failed: {exc}", "error")
        return render_template(
            "learning.html",
            title="Learned model",
            active_page="learning",
            snapshot=snapshot,
            morphemes=store.learned_morphemes(),
            stats=store.dashboard_stats(),
        )

    @app.route("/score", methods=["GET", "POST"])
    def score_text() -> str:
        supplied = request.form.get("text", "")
        scores: list[dict[str, Any]] = []
        if request.method == "POST":
            model = load_word_lm(store)
            if model is None and store.lexicon_size():
                CorpusLearner(store, normalizer).rebuild()
                model = load_word_lm(store)
            if model is None:
                flash("Collect corpus evidence with the web crawler, then rebuild the learned model.", "error")
            elif not model.context_totals:
                flash("The saved corpus has no sentence sequences to score yet.", "error")
            else:
                cleaned = normalizer.clean_text(
                    supplied,
                    ethiopic_only=True,
                    preserve_punctuation=True,
                    preserve_newlines=True,
                )
                for segment in re.split(r"[\r\n።፤፧፨]+", cleaned):
                    words = normalizer.tokenize(segment)
                    if not words:
                        continue
                    log_probability = model.score(words)
                    scores.append({
                        "text": " ".join(words),
                        "word_count": len(words),
                        "log_probability": log_probability,
                        "perplexity": math.exp(min(700.0, -log_probability)),
                    })
                if not scores:
                    flash("Enter at least one Ethiopic word or sentence to score.", "error")
        return render_template(
            "score.html",
            title="Score text",
            active_page="score",
            supplied=supplied,
            scores=scores,
        )

    @app.get("/lexicon")
    def lexicon() -> str:
        try:
            start = max(0, int(request.args.get("start", "0")))
        except ValueError:
            start = 0
        limit = 100
        total, rows = store.lexicon_page(start, limit)
        return render_template(
            "lexicon.html",
            title="Unique lexicon",
            active_page="lexicon",
            rows=rows,
            total=total,
            start=start,
            limit=limit,
        )

    @app.get("/lexicon/download")
    def download_lexicon() -> Response:
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        writer.writerow(["word", "token_frequency", "document_count"])
        for word, frequency, document_count in store.lexicon_training_rows():
            writer.writerow([word, frequency, document_count])
        return Response(
            "\ufeff" + output.getvalue(),
            mimetype="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="amharic_unique_lexicon.csv"'},
        )

    @app.get("/lexicon/download.txt")
    def download_unique_words_text() -> Response:
        words = (word for word, _frequency, _documents in store.lexicon_training_rows())
        return Response(
            "\ufeff" + "\n".join(words) + "\n",
            mimetype="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="amharic_unique_words.txt"'},
        )

    @app.route("/verify", methods=["GET", "POST"])
    def verify() -> str:
        results = []
        counts = None
        if request.method == "POST":
            lines = [
                line.strip()
                for line in request.form.get("candidates", "").splitlines()
                if line.strip()
            ]
            accept_exact = request.form.get("accept_exact") == "on"
            try:
                min_score = float(request.form.get("min_char_logprob", "-4.0"))
                if not lines:
                    raise ValueError("Paste at least one candidate, one per line.")
                if len(lines) > MAX_VERIFY_PER_REQUEST:
                    raise ValueError(
                        f"Verify at most {MAX_VERIFY_PER_REQUEST} candidates in one batch."
                    )
                lexicon = store.lexicon_keys()
                char_lm = load_character_lm(store)
                if char_lm is None and lexicon:
                    CorpusLearner(store, normalizer).rebuild()
                    char_lm = load_character_lm(store)
                verifier = Verifier(
                    normalizer,
                    lexicon,
                    accept_exact=accept_exact,
                    char_lm=char_lm,
                    min_char_logprob=min_score,
                )
                pipeline = VerificationPipeline(store, verifier)
                decisions, counts = pipeline.verify_many(
                    lines, source_uri="local-ui:manual-candidates"
                )
                results = [
                    {
                        "surface": item.surface,
                        "key": item.canonical_key,
                        "outcome": item.outcome,
                        "confidence": item.confidence,
                        "reason": item.reason,
                    }
                    for item in decisions
                ]
            except (TypeError, ValueError) as exc:
                flash(str(exc), "error")
        return render_template(
            "verify.html",
            title="Verify",
            active_page="verify",
            results=results,
            counts=counts,
        )

    def crawler_csrf_token() -> str:
        token = session.get("crawler_csrf")
        if not token:
            token = secrets.token_urlsafe(32)
            session["crawler_csrf"] = token
        return str(token)

    @app.route("/crawler", methods=["GET", "POST"])
    def crawler_page() -> str:
        csrf_token = crawler_csrf_token()
        if request.method == "POST":
            supplied = request.form.get("csrf_token", "")
            if not secrets.compare_digest(supplied, csrf_token):
                flash("Crawler action expired. Reload the page and try again.", "error")
                return redirect(url_for("crawler_page"))
            action = request.form.get("action", "start")
            try:
                if action in {"start", "add_seeds"}:
                    seeds = [line.strip() for line in request.form.get("seeds", "").splitlines() if line.strip()]
                    if action == "add_seeds":
                        inserted, rejected = crawler.add_seeds(seeds)
                        flash(f"Added {inserted:,} seed URLs; {rejected:,} exceeded the domain limit.", "success")
                    else:
                        config = CrawlConfig(
                            max_depth=int(request.form.get("max_depth", "2")),
                            max_pages=int(request.form.get("max_pages", "1000")),
                            max_pages_per_domain=int(request.form.get("max_pages_per_domain", "200")),
                            max_domains=int(request.form.get("max_domains", "10")),
                            concurrency=int(request.form.get("concurrency", "3")),
                            per_domain_delay=float(request.form.get("per_domain_delay", "2")),
                            min_script_ratio=float(request.form.get("min_script_ratio", "0.1")),
                            disk_quota_mb=int(request.form.get("disk_quota_mb", "2048")),
                            use_browser_fallback=request.form.get("use_browser_fallback") == "on",
                        )
                        run_id, inserted, rejected = crawler.start(seeds, config)
                        flash(f"Started crawl {run_id[:8]} with {inserted:,} seed URLs; {rejected:,} exceeded the domain limit.", "success")
                elif action == "pause":
                    flash("Crawl paused." if crawler.pause() else "There is no running crawl to pause.", "info")
                elif action == "resume":
                    flash("Crawl resumed." if crawler.resume() else "No queued work is available to resume.", "info")
                elif action == "stop":
                    flash("Stop requested. In-flight requests will finish before the worker exits.", "info") if crawler.stop() else flash("There is no active crawl to stop.", "info")
                else:
                    raise ValueError("Unknown crawler action.")
            except (TypeError, ValueError, RuntimeError) as exc:
                flash(str(exc), "error")
            return redirect(url_for("crawler_page"))
        status = crawler.status()
        return render_template(
            "crawler.html",
            title="Web crawler",
            active_page="crawler",
            status=status,
            pages=store.recent_crawl_pages(30),
            stats=store.dashboard_stats(),
            csrf_token=csrf_token,
        )

    @app.get("/api/crawler/status")
    def crawler_status_api() -> Any:
        status = crawler.status()
        status["pages_recent"] = store.recent_crawl_pages(8)
        return jsonify(status)

    @app.get("/crawler/export/<export_format>")
    def crawler_export(export_format: str) -> Any:
        if export_format not in {"txt", "csv", "jsonl", "zip"}:
            return Response("Unsupported export format.", status=404)
        dataset = request.args.get("dataset", "raw")
        try:
            minimum_frequency = max(1, int(request.args.get("min_frequency", "1")))
            minimum_length = max(1, int(request.args.get("min_length", "1")))
            maximum_length = max(minimum_length, int(request.args.get("max_length", "100")))
            summary = store.export_summary(dataset, minimum_frequency, minimum_length, maximum_length)
        except (TypeError, ValueError) as exc:
            return Response(f"Invalid export filters: {exc}", status=400)

        def rows() -> Any:
            yield from store.iter_lexicon_export_rows(
                dataset, minimum_frequency, minimum_length, maximum_length
            )

        if export_format == "zip":
            bundle = tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024, mode="w+b")
            with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                with archive.open("words.jsonl", "w") as output:
                    for row in rows():
                        output.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
                archive.writestr(
                    "metadata.json",
                    json.dumps({
                        "dataset": dataset,
                        "filters": {"min_frequency": minimum_frequency, "min_length": minimum_length, "max_length": maximum_length},
                        "summary": summary,
                        "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    }, ensure_ascii=False, indent=2),
                )
            bundle.seek(0)
            response = send_file(
                bundle, mimetype="application/zip", as_attachment=True,
                download_name=f"amharic_{dataset}_dataset.zip", max_age=0,
            )
            response.call_on_close(bundle.close)
            return response

        def generate() -> Any:
            if export_format == "txt":
                for row in rows():
                    yield row["word"] + "\n"
            elif export_format == "csv":
                buffer = io.StringIO(newline="")
                writer = csv.writer(buffer)
                writer.writerow(["word", "normalized_word", "frequency", "document_count", "status"])
                yield "\ufeff" + buffer.getvalue()
                for row in rows():
                    buffer.seek(0)
                    buffer.truncate(0)
                    writer.writerow([row["word"], row["normalized_word"], row["frequency"], row["document_count"], row["status"]])
                    yield buffer.getvalue()
            else:
                for row in rows():
                    yield json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"

        mime = {"txt": "text/plain; charset=utf-8", "csv": "text/csv; charset=utf-8", "jsonl": "application/x-ndjson; charset=utf-8"}[export_format]
        filename = f"amharic_{dataset}_words.{export_format}"
        return Response(
            stream_with_context(generate()),
            mimetype=mime,
            headers={"Content-Disposition": f'attachment; filename="{filename}"', "X-Export-Word-Count": str(summary["words"])},
        )

    @app.get("/activity")
    def activity() -> str:
        return render_template(
            "activity.html",
            title="Activity",
            active_page="activity",
            decisions=store.recent_decisions(100),
            documents=store.recent_documents(20),
        )

    @app.get("/health")
    def health() -> Any:
        try:
            store.ping()
        except Exception:
            app.logger.exception("Database health check failed")
            return jsonify({"status": "error", "database": app.config["DB_LABEL"]}), 503
        return jsonify({"status": "ok", "database": app.config["DB_LABEL"]})

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local Amharic NLP workspace.")
    parser.add_argument("--db", default=os.environ.get("DATABASE_URL", "data/amharic.sqlite"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    args = parser.parse_args(argv)
    app = create_app(args.db)
    print(f"Amharic NLP workspace running at http://{args.host}:{args.port}")
    print(f"Database: {app.config['DB_LABEL']}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
