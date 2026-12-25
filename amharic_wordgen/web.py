"""Local web interface for Amharic corpus learning and verification."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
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
    Flask, Response, flash, jsonify, make_response, redirect, render_template, request,
    send_file, session, stream_with_context, url_for,
)
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from .crawler import CrawlConfig, CrawlerController, crawl_error_notice
from .learning import CorpusLearner, load_character_lm, load_word_lm
from .linguistics import Verifier
from .normalization import Normalizer
from .pdf_ingest import MAX_PDF_BYTES, PDFImportError, import_pdf_bytes
from .pipeline import VerificationPipeline
from .storage import CandidateStore
from .telegram import (
    MAX_UPDATE_BYTES, TelegramAPIError, TelegramCollector, get_webhook_info, register_webhook,
    verify_webhook_secret,
)


MAX_VERIFY_PER_REQUEST = 500
MAX_UPLOAD_REQUEST_BYTES = MAX_PDF_BYTES + (1024 * 1024)


def create_app(db_path: str | None = None) -> Flask:
    configured_path = db_path or os.environ.get("DATABASE_URL") or "data/amharic.sqlite"
    uses_postgres = configured_path.startswith(("postgres://", "postgresql://"))
    absolute_db_path = (
        configured_path if uses_postgres
        else str(Path(configured_path).expanduser().resolve())
    )
    app = Flask(__name__)
    app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_REQUEST_BYTES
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
    telegram_collector = TelegramCollector(store, normalizer)
    app.extensions["telegram_collector"] = telegram_collector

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

    @app.errorhandler(RequestEntityTooLarge)
    def upload_too_large(_exc: RequestEntityTooLarge) -> tuple[str, int]:
        return render_template(
            "error.html", title="PDF is too large", active_page="pdf",
            message="Upload a PDF smaller than 25 MB.",
        ), 413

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
                notice = crawl_error_notice(f"{type(exc).__name__}: {exc}")
                flash(
                    "Model rebuild failed. " + notice["message"] if notice["kind"] == "storage"
                    else "Model rebuild failed. Please try again or review the application logs.",
                    "error",
                )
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
                notice = crawl_error_notice(f"{type(exc).__name__}: {exc}")
                flash(
                    "Initial model build failed. " + notice["message"] if notice["kind"] == "storage"
                    else "Initial model build failed. Please review the application logs.",
                    "error",
                )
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

    @app.route("/pdf", methods=["GET", "POST"])
    def pdf_import_page() -> Any:
        if request.method == "POST":
            supplied = request.form.get("csrf_token", "")
            expected = crawler_csrf_token()
            if not secrets.compare_digest(supplied, expected):
                flash("PDF import form expired. Reload the page and try again.", "error")
                return redirect(url_for("pdf_import_page"))
            uploaded = request.files.get("pdf_file")
            if uploaded is None or not uploaded.filename:
                flash("Choose a PDF file before importing.", "error")
                return redirect(url_for("pdf_import_page"))
            filename = secure_filename(uploaded.filename) or "uploaded.pdf"
            try:
                pdf_bytes = uploaded.stream.read(MAX_PDF_BYTES + 1)
                result = import_pdf_bytes(filename, pdf_bytes, store, normalizer)
            except PDFImportError as exc:
                flash(str(exc), "error")
            except Exception:
                app.logger.exception("PDF import failed")
                flash("The PDF could not be imported because storage failed. Try again.", "error")
            else:
                if result.already_imported:
                    flash(
                        f"{result.filename} was already imported. No words were counted twice.",
                        "info",
                    )
                else:
                    message = (
                        f"Imported {result.filename}: {result.pages_with_text:,} pages with text, "
                        f"{result.token_occurrences:,} Amharic token occurrences, "
                        f"{result.unique_words:,} unique forms, and "
                        f"{result.newly_added_words:,} new words added to the lexicon."
                    )
                    if result.duplicate_occurrences:
                        message += f" {result.duplicate_occurrences:,} repeated occurrences were merged."
                    if result.ocr_pages:
                        message += f" Amharic OCR was used on {result.ocr_pages:,} pages."
                    if result.pages_failed:
                        message += f" {result.pages_failed:,} pages could not be read."
                    flash(message, "success")
            return redirect(url_for("pdf_import_page"))
        return render_template(
            "pdf.html",
            title="From PDF",
            active_page="pdf",
            csrf_token=crawler_csrf_token(),
            stats=store.dashboard_stats(),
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

    @app.route("/telegram", methods=["GET", "POST"])
    def telegram_page() -> str:
        csrf_token = crawler_csrf_token()
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        webhook_secret = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip()
        admin_key = os.environ.get("TELEGRAM_ADMIN_KEY", "").strip()
        admin_fingerprint = hashlib.sha256(admin_key.encode("utf-8")).hexdigest() if admin_key else ""
        saved_fingerprint = str(session.get("telegram_admin_fingerprint", ""))
        admin_authenticated = bool(
            admin_fingerprint and saved_fingerprint
            and secrets.compare_digest(admin_fingerprint, saved_fingerprint)
        )
        public_base_url = (
            os.environ.get("PUBLIC_BASE_URL", "").strip()
            or os.environ.get("RENDER_EXTERNAL_URL", "").strip()
        )
        webhook_url = public_base_url.rstrip("/") + "/telegram/webhook" if public_base_url else ""
        if request.method == "POST":
            supplied = request.form.get("csrf_token", "")
            if not secrets.compare_digest(supplied, csrf_token):
                flash("Telegram action expired. Reload the page and try again.", "error")
                return redirect(url_for("telegram_page"))
            action = request.form.get("action", "")
            try:
                if action == "admin_login":
                    supplied_key = request.form.get("admin_key", "")
                    if not admin_key:
                        raise ValueError("Set TELEGRAM_ADMIN_KEY in the service environment first.")
                    if not secrets.compare_digest(supplied_key, admin_key):
                        raise ValueError("Telegram page access key was not accepted.")
                    session["telegram_admin_fingerprint"] = admin_fingerprint
                    flash("Telegram controls unlocked for this session.", "success")
                    return redirect(url_for("telegram_page"))
                if action == "admin_logout":
                    session.pop("telegram_admin_fingerprint", None)
                    flash("Telegram controls locked.", "info")
                    return redirect(url_for("telegram_page"))
                if not admin_authenticated:
                    raise ValueError("Unlock the Telegram page before changing its settings.")
                if action in {"enable", "disable"}:
                    chat_id = request.form.get("chat_id", "").strip()
                    changed = store.set_telegram_source_enabled(chat_id, action == "enable")
                    if not changed:
                        raise ValueError("That Telegram source is no longer available. Refresh the page.")
                    flash(
                        "Source enabled. New Amharic messages will be collected."
                        if action == "enable" else "Source disabled. New messages will be ignored.",
                        "success" if action == "enable" else "info",
                    )
                elif action == "connect":
                    if not token or not webhook_secret:
                        raise ValueError("Add TELEGRAM_BOT_TOKEN and TELEGRAM_WEBHOOK_SECRET to the service environment first.")
                    if not public_base_url:
                        raise ValueError("Set PUBLIC_BASE_URL to this app's HTTPS address, or let Render provide RENDER_EXTERNAL_URL.")
                    registered_url = register_webhook(token, webhook_secret, public_base_url)
                    flash(f"Telegram webhook connected at {registered_url}.", "success")
                else:
                    raise ValueError("Unknown Telegram action.")
            except (TelegramAPIError, TypeError, ValueError) as exc:
                flash(str(exc), "error")
            return redirect(url_for("telegram_page"))

        webhook_info: dict[str, Any] | None = None
        webhook_error = ""
        if token and admin_authenticated:
            try:
                webhook_info = get_webhook_info(token)
            except TelegramAPIError as exc:
                webhook_error = str(exc)
        sources = store.list_telegram_sources()
        stats = store.telegram_stats()
        webhook_matches = bool(webhook_url and webhook_info and webhook_info.get("url") == webhook_url)
        response = make_response(render_template(
            "telegram.html",
            title="Telegram collector",
            active_page="telegram",
            csrf_token=csrf_token,
            configured=bool(token and webhook_secret and public_base_url and admin_authenticated),
            admin_key_configured=bool(admin_key),
            admin_authenticated=admin_authenticated,
            token_configured=bool(token),
            secret_configured=bool(webhook_secret),
            public_base_configured=bool(public_base_url),
            webhook_url=webhook_url,
            webhook_info=webhook_info,
            webhook_error=webhook_error,
            webhook_matches=webhook_matches,
            sources=sources if admin_authenticated else [],
            stats=stats,
            unique_words=store.lexicon_size(),
        ))
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/telegram/webhook")
    def telegram_webhook() -> Any:
        token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        expected_secret = os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip()
        supplied_secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
        if not token or not expected_secret:
            return jsonify({"error": "Telegram webhook is not configured."}), 503
        if not verify_webhook_secret(expected_secret, supplied_secret):
            return jsonify({"error": "Unauthorized webhook."}), 403
        if request.content_length is not None and request.content_length > MAX_UPDATE_BYTES:
            return jsonify({"error": "Update is too large."}), 413
        update = request.get_json(silent=True)
        if not isinstance(update, dict):
            return jsonify({"error": "Expected a JSON Telegram update."}), 400
        try:
            result = telegram_collector.handle_update(update)
        except Exception:
            app.logger.exception("Telegram update could not be stored")
            return jsonify({"error": "Telegram update could not be stored."}), 503
        return jsonify({"ok": True, "result": result})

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
            except Exception as exc:
                notice = crawl_error_notice(f"{type(exc).__name__}: {exc}")
                if notice["kind"] not in {"storage", "quota"}:
                    raise
                flash(notice["message"], "error")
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
