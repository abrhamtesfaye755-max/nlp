# Amharic corpus crawler and verifier

This repository is a local web system for collecting Amharic evidence from public pages, learning word and character models, and verifying Ethiopic forms. The combinatorial generator and human review queue have been removed. The system still does not treat every string made of Ethiopic letters as an Amharic word.

## 1. Problem and end-to-end architecture

The system has one empirical corpus path and one evidence-based verifier:

~~~text
public URL seeds -> polite crawler -> normalization -> tokens -> lexicon_entries
                                                        |
                  exact/fuzzy lookup -> morphology -> LM scoring
                                     -> verified_words / filter_decisions
~~~

The crawler records source provenance and only accepted pages contribute tokens to the lexicon. Verification combines exact matching, morphology hooks, and language-model evidence. Borderline outcomes remain in the activity audit; there is no combinatorial generation or human review workflow.

## 2. Crawler corpus source, provenance, and storage

Manual local-file ingestion has been removed from the web UI and CLI. Corpus evidence now comes from public URLs entered in the Web crawler. The crawler stores the canonical source URL, response checksum, fetch metadata, cleaned Ethiopic text, and page acceptance decision. It accepts HTML, RSS, and XML sitemap responses; it does not ingest local TXT, CSV, JSON, JSONL, PDF, DOCX, or Markdown files.

The idempotency key is (source_uri, sha256(response_body)). The response checksum is calculated before decoding. The source URL plus checksum is stored in `documents`; rediscovering an identical response does not duplicate its lexicon evidence, while changed content becomes a new document revision. Existing corpus rows and any previously stored local files are left in place; removing the upload feature does not delete data.

The starter binds one SQLite database to a deterministic normalization-profile ID on first use. The ID includes the orthographic map, cleaning switches, tokenizer version, and Python Unicode database version. This prevents strict and equivalence-collapsing keys from being silently mixed. `document_texts` stores the crawler's cleaned Ethiopic-only text with source checksum and model profile.

SQLite is the starter system of record:

| Table | Key fields and role |
| --- | --- |
| documents | document_id, source_uri, sha256, media_type, timestamps, metadata; unique (source_uri, sha256) |
| document_texts | one cleaned Ethiopic-only text per ingested document, token counts, source checksum and normalization profile |
| lexicon_entries | canonical token primary key, representative surface, token frequency, document count, first/last seen |
| lexicon_observations | document and canonical token evidence, observed surface and count |
| morph_candidates | candidate key, analyzer/version, serialized analyses |
| learned_models / learned_morphemes | persisted character n-gram state and corpus-supported boundary hypotheses |
| verified_words | accepted key, surface, confidence, match type, decision/provenance |
| filter_decisions | append-only accept/review/reject events, score, reasons and evidence |
| ingestion_errors | legacy table retained in existing database schemas |

The concrete SQLite DDL is in amharic_wordgen/storage.py. Main uniqueness invariants are the source/checksum pair on documents, canonical token key on lexicon_entries, and canonical word key on verified_words. `lexicon_observations` preserves individual surface evidence even when the canonical index stores one key. `filter_decisions` is append-only; `verified_words` is the accepted-word projection.

CandidateStore enables foreign keys, WAL for file-backed databases, busy_timeout, and BEGIN IMMEDIATE writes. SQLite is a good single-node MVP and supports atomic corpus and decision writes. For multiple independent writers or very large lexicons, use a single-writer queue or move the key index to RocksDB/LMDB/PostgreSQL. Parquet is efficient for analytical scans and JSONL is inspectable and append-friendly; neither is a substitute for a transactional unique key.

Use a transactional outbox if corpus or decision events must be exported to JSONL or a broker: write the event and outbox row in one SQLite transaction, then publish with stable event IDs and mark delivery. A direct append to a file and a SQLite commit cannot be made atomic. On crash, expect at-least-once delivery and deduplicate exports by event ID.

### Source handling and failure policy

* Respect `robots.txt`, rate limits, page/domain caps, and the public-address check before fetching any seed or discovered URL.
* Decode HTTP responses using their declared charset with a UTF-8 fallback. Preserve each response checksum and source URL; keep an Ethiopic-only cleaned view for accepted pages.
* Reject unsupported media types, low Ethiopic ratios, CAPTCHA/soft-404 responses, and overlong or one-letter tokens into page rejection or quarantine records.
* The crawler does not download local files or document formats. PDF, DOCX, image OCR, and local file connectors are out of scope after removing manual ingestion.

Useful libraries: standard-library sqlite3, hashlib, json, csv, unicodedata, itertools; rapidfuzz for shortlist ranking; pyarrow for Parquet; lmdb or RocksDB bindings for larger KV indexes; pyroaring for dense integer membership sets; transformers/PyTorch for neural rescoring.

## 3. Ethiopic normalization and tokenization

Normalize to NFC first, remove or space control/format characters, remove URLs, and collapse whitespace. Do not confuse Unicode block membership with Amharic identity: Ethiopic is shared by multiple languages and includes digits, punctuation, and historic/extended characters. The implementation identifies Ethiopic letters by Unicode character names/categories, and only extracts runs of those letters. Mixed-script text is retained by default; set keep_non_ethiopic_text=False to turn non-Ethiopic content into boundaries before tokenization.

The Unicode Ethiopic word separator ፡ becomes a token boundary. ።, ፣, ፤, ፥, ፦, ፧, and ፨ are also boundaries by default. Keeping them in normalized document text is configurable; they should not be concatenated away or folded into word keys. Mixed Latin/Ethiopic documents stay intact during cleaning, while the default lexicon tokenizer emits Ethiopic-only tokens. Sentence and paragraph segmentation should preserve punctuation and offsets as a separate layer.

Canonical NFC and removal of controls are safe defaults. Homophone or orthographic mappings (including proposed labiovelar/series collapses) are corpus/task policy, not universal Unicode normalization. Supply an explicit character-to-character map, assign it a version, and retain the original surface form. The crawler saves an Ethiopic-only cleaned text view and excludes English/non-Ethiopic text from its word lexicon. Keep a strict profile for spelling evaluation and a looser retrieval profile only where the loss of distinctions is acceptable. Unicode code points encode conceptual syllabic characters; font glyph alternatives are not separate code points.

For tokenization, the MVP uses contiguous Ethiopic letters. Production should add sentence boundaries, offsets, mixed-script token rules, and configurable internal joiners. Do not split a compound by an assumed English hyphen rule without checking the writing convention and downstream task. Subword tokenizers (SentencePiece/BPE/unigram) are for model inputs and should not replace the word-level lexicon used for exact membership.

## 3. Deduplication and lookup

Use a canonical string key as the semantic identity and SHA-256 as a stable external ID when needed. SHA-256 is not a replacement for storing the canonical key: collisions are extraordinarily unlikely but unique-key correctness should be based on the full key or verify the full value on a hash hit. xxHash is useful for fast partitioning, not adversarial identity. In-memory sets are fast but do not survive restart and can exhaust RAM.

The starter uses SQLite B-tree primary/unique indexes and exact string verification. For larger datasets:

1. Keep canonical keys and full-value verification in a disk-backed KV store.
2. Optionally consult a Bloom filter first. A negative answer is definitive; a positive answer must query the exact store because Bloom filters have false positives.
3. Use roaring bitmaps only after assigning stable integer IDs; they are efficient for set membership over dense ID ranges, not direct string storage.
4. Fuzzy matching is a shortlist operation. A near spelling is not proof that the candidate is valid. Use a trie/BK-tree or rapidfuzz top-k shortlist and mark fuzzy-only matches as borderline in the decision audit.

## 4. Morphology and linguistic plausibility

Amharic is morphologically rich. Verbal forms combine consonantal roots with vocalic/templatic patterns, and roots can be triliteral or quadriliteral. Stem formation may involve interdigitation and gemination, while inflection/derivation can add prefixes and suffixes; clitics and reduplication create further surface variation. A surface word cannot reliably be validated by counting consonants or deleting a fixed suffix. Root-and-pattern extraction needs a lexicon plus morphotactics/transducer rules, including ambiguity and feature constraints.

Automated validation should combine:

* A lexicon/FST analyzer when available. Define an adapter that returns one or more analyses: lemma/root, stem, POS, features, segmentation, analyzer/version, and confidence. Retain multiple analyses; do not force one parse.
* Corpus-derived prefix/suffix inventories. Estimate affix candidates from recurring boundary substrings, require minimum counts and productivity evidence, and validate segmentations against stem/root evidence. The included AffixStrippingAnalyzer is deliberately conservative and only reports an analysis when the remaining form occurs in a supplied stem lexicon. It is not a full Amharic analyzer.
* Character/phonotactic priors learned from trusted Amharic text. Prefer conditional sequence likelihoods to brittle global impossible-pair lists; vocabulary, dialect, loans, names, and code-switching create legitimate exceptions.
* For multiword phrases, add a POS-sequence or syntactic model after word-level verification. Syntax can reject implausible phrases but cannot prove a single word is lexical.

Rule systems can have high precision for covered paradigms and poor recall for unseen forms. Store analyzer output as evidence in morph_candidates, including the analyzer release and rule/config version, so new analyzers can reprocess candidates without overwriting history.

## 5. Scoring, thresholds, and decisions

An n-gram model gives a probability to a character or word sequence. With a character model, average log likelihood per character is useful for comparing strings of different lengths. Perplexity is exp(-mean_log_probability); lower perplexity means the sequence is less surprising under that model, not necessarily that it is a real word. Word n-grams model context and require segmentation; character n-grams generalize to unseen forms but can reward locally common nonsense. Kneser-Ney/backoff smoothing is a strong statistical baseline; the code's add-k character model is a small runnable baseline, not modified Kneser-Ney.

Pretrained encoders such as Amharic RoBERTa can supply masked-token plausibility, but masked pseudo-likelihood is not directly comparable to a causal model's next-token log likelihood. Causal LMs can score a full string autoregressively. Tokenizer quality, domain mismatch, spelling policy, and model license must be checked before deployment. Neural scores are ranking evidence, not a dictionary oracle.

The optional MaskedPseudoLikelihoodScorer accepts a Transformers masked-LM and tokenizer, masks each subword in turn, and returns mean log probability of the original subwords. It chunks mask positions to bound memory. The caller loads the selected checkpoint; its tokenizer must expose a mask token. This is a pseudo-likelihood for an isolated candidate, not a causal probability and not a lexical-validity probability.

~~~python
from transformers import AutoModelForMaskedLM, AutoTokenizer
from amharic_wordgen.neural import MaskedPseudoLikelihoodScorer
from amharic_wordgen.linguistics import Verifier

tokenizer = AutoTokenizer.from_pretrained("rasyosef/roberta-medium-amharic")
model = AutoModelForMaskedLM.from_pretrained("rasyosef/roberta-medium-amharic")
scorer = MaskedPseudoLikelihoodScorer(model, tokenizer, device="cpu")
verifier = Verifier(
    normalizer, trusted_lexicon, neural_scorer=scorer, min_neural_score=-3.5
)
~~~

The numeric threshold above is only illustrative; calibrate it for the chosen checkpoint and subword tokenizer.

For n-gram history h, interpolated absolute-discount/Kneser-Ney has the form P(w|h)=max(c(h,w)-D,0)/c(h,*) + lambda(h)P(w|h'), where h' drops the oldest context symbol and lambda(h)=D*N1+(h,*)/c(h,*). The lower-order distribution uses continuation counts rather than raw unigram frequency. Production modified Kneser-Ney uses count-dependent discounts D1/D2/D3+; train it on a held-out-domain corpus and reserve explicit unknown handling. Character models must use code points or grapheme clusters consistently; word models need token-boundary symbols. The included add-k model is intentionally small enough to understand and run without dependencies.

Tune thresholds on a labeled held-out set containing valid vocabulary, productive inflections, names/loans, OCR noise, and carefully generated random strings. Report precision/recall and false acceptance by source/domain. The threshold should be selected for the cost of false positives versus missed valid forms. Exact lexicon matches may be auto-accepted only when source quality is known; a noisy web corpus hit should carry less confidence. Fuzzy-only and morphology-only evidence are marked borderline.

There is no human review queue. Borderline decisions are stored only in the append-only activity audit and do not change `verified_words`. Never train and evaluate on a random split that leaks near-duplicate documents across partitions.

The Python interfaces are composable: load a trusted key set, construct Verifier with a normalization profile and analyzer/scorers, then pass proposed forms through VerificationPipeline. Exact corpus matches default to borderline; set accept_exact=True only when the supplied key set has an appropriate quality policy. The runner writes one append-only `filter_decisions` row per decision, stores analyses by analyzer ID, and updates `verified_words` only for accepted forms.

~~~python
from amharic_wordgen import CandidateStore, Normalizer, VerificationPipeline
from amharic_wordgen.linguistics import Verifier

with CandidateStore("data/amh.sqlite") as store:
    verifier = Verifier(Normalizer(), store.lexicon_keys(), accept_exact=True)
    pipeline = VerificationPipeline(store, verifier)
    decisions, counts = pipeline.verify_many(["አማርኛ", "candidate"], source_uri="batch:demo")
~~~

## 6. Evaluation, operations, and roadmap

Track at least:

* Lexicon exact-hit rate = exact hits / candidates evaluated, split by source and candidate length.
* OOV recovery = gold-valid OOV forms accepted by the configured verification pipeline / all gold-valid OOV forms, split into analyzer, n-gram, and neural contributions.
* False-positive rate = invalid random/hard-negative strings accepted / all invalid strings evaluated; pair with precision/recall on an offline adjudicated evaluation set.
* Crawler throughput in pages/s and tokens/s, verification throughput in candidates/s, queue latency p50/p95, worker utilization, and retry counts.
* Disk growth in bytes per million tokens by indexes and model artifacts; SQLite WAL size and checkpoint health.
* Duplicate suppression rate, parse error rate, encoding/replacement-character rate, and decision distribution.

### Failure handling matrix

| Failure | Detection | Handling |
| --- | --- | --- |
| HTTP decode ambiguity or low Ethiopic content | decode error, replacement characters, low script ratio | record a rejected page with its response checksum and reason |
| Crawler worker crash | queued/fetching URLs remain in the durable frontier | recover in-flight URLs to queued and resume the saved run |
| SQLite busy/disk full | OperationalError and filesystem quota metrics | bounded retry with jitter for busy; stop on disk exhaustion and preserve cursor; do not advance on failed commit |
| Model/analyzer timeout or version change | inference timeout or stage metadata mismatch | retry idempotently per candidate/stage version; retain prior filter_decisions and append a new event |
| Bloom positive with absent key | exact-store lookup misses | treat as absent; Bloom positives never suppress a candidate without exact confirmation |

Use structured logs with run ID, source URI, checksum, candidate key, stage, model/analyzer version, and latency. Export counters/histograms to Prometheus/OpenTelemetry. Alert on stalled crawls, repeated fetch failures, disk quota, and WAL growth. Reprocessing is safe when stage versions and source checksums are explicit.

### Roadmap

1. **Current:** local web crawler, Ethiopic cleaning/tokenization, deduplicated lexicon, saved language models, and verifier/audit trail.
2. **Next:** Amharic FST/rule analyzer adapter, fuzzy shortlist, neural LM reranker, Parquet analytics, metrics, and operational dashboards.

## References

* Unicode Consortium, Ethiopic chapter and code charts: https://unicode.org/versions/Unicode18.0.0/core-spec/chapter-19/ and https://www.unicode.org/Public/UCD/latest/charts/CodeCharts.pdf
* W3C, Ethiopic Script Resources: https://www.w3.org/TR/2026/DNOTE-ethi-lreq-20260315/
* Amharic finite-state morphology work: https://lml.bas.bg/ranlp2005/DOCS/RANLP2005.pdf
* Contemporary Amharic Corpus paper: https://arxiv.org/abs/2106.07241
* Amharic RoBERTa model card: https://huggingface.co/rasyosef/roberta-medium-amharic

## Run

Python 3.10 or newer:

~~~powershell
python -m pip install -e .
python -m unittest discover -s tests
~~~

The manual local-file ingestion command was removed. Start corpus learning from the Web crawler page instead.


## Local web workspace

Install the optional Flask UI and launch the local-only server:

~~~powershell
python -m pip install -e ".[web]"
python run_local.py
~~~

Open http://127.0.0.1:5050. The UI has Overview, Web crawler, Telegram, From PDF, Unique words, Learned model, Score text, Verify, and Activity pages. The crawler, Telegram collector, and PDF importer extract Amharic evidence and update the same lexicon. The learned page rebuilds persistent character and word trigram models plus conservative boundary morphology hypotheses from the saved corpus. The SQLite database stays under the local data directory; the server binds to 127.0.0.1 by default. Use --db to choose another database path.

## Local public-web crawler

The **Web crawler** page adds an operator-started, single-process discovery worker. It starts with URLs entered by the user; no vocabulary list or hidden external search request is required. A submitted HTML page, RSS feed, or XML sitemap can enqueue more URLs, which are deduplicated by canonical URL SHA-256 in SQLite. A run records its depth, total page budget, per-domain page budget, domain cap, concurrency, inter-request delay, script-ratio threshold, and workspace disk quota. The persistent frontier and page results survive process exit. Restarting the local app moves in-flight URLs back to `queued` and the run to `paused` so the user can Resume it from the dashboard.

The built-in transport uses standard-library `http.client` calls moved to `asyncio.to_thread` for bounded concurrent work. At most one page per domain is fetched at a time; cross-domain concurrency is configurable up to 16. DNS resolution rejects any answer that is not globally routable, and the connection is pinned to one checked address while TLS SNI and certificate validation continue using the hostname. Redirects are manually followed (at most five hops), and every new location is canonicalized and checked again. Only HTTP/HTTPS on ports 80 and 443 are accepted. The worker sends `FidelCorpusBot/0.1 (+local research; robots.txt respected)` and checks `robots.txt`; missing robots files allow crawling, while network/permission/server errors fail closed. Per-domain pacing defaults to two seconds. `429` and selected `5xx` responses use bounded exponential retry; oversized responses, unsupported media, CAPTCHA/soft-404 hints and low Ethiopic ratios are recorded without entering the lexicon.

HTML parsing drops scripts, styles, navigation, header/footer/sidebar and common advertisement/banner blocks. The language detector counts Ethiopic Unicode letters against all Unicode letters, requires both a minimum letter count and a configurable ratio, and extracts contiguous Ethiopic word tokens. Ethiopic punctuation and line breaks stay in saved clean text as boundaries. A word seen multiple times increments `lexicon_entries.frequency`; the unique canonical key is stored once, while `lexicon_observations` records each accepted document's count. One-letter and overlong tokens go to `quarantine_tokens` with source URL and reason. Accepted page bodies are not copied into the crawler page table; the cleaned text is retained in `document_texts` with provenance, checksum and profile.

The crawler tables are `crawl_runs` (saved policy and run status), `crawl_frontier` (URL hash, canonical URL, run, host, depth, priority, discovery provenance, retry count and queue state), `pages` (status, content hash, title, Ethiopic score, token count and acceptance reason), and `quarantine_tokens`. Local mode stores them in the same WAL SQLite database as the lexical pipeline. When `DATABASE_URL` points to PostgreSQL, the same tables are initialized in PostgreSQL instead. `RotatingFileHandler` writes `data/logs/crawler.log` locally and `/tmp/amharic-nlp/logs/crawler.log` in cloud deployments. The dashboard polls `/api/crawler/status` every two seconds and exposes start/pause/resume/stop, Add Seed URLs, crawl limits and four download formats. Crawler actions use a session CSRF token and downloads are generated as temporary files.

Vocabulary download routes are `/crawler/export/txt`, `/crawler/export/csv`, `/crawler/export/jsonl`, and `/crawler/export/zip`. Query parameters are `dataset=raw|verified|all`, `min_frequency`, `min_length`, and `max_length`. `raw` means lexicon entries not yet present in `verified_words`; `verified` includes accepted forms; `all` includes both with a status field. TXT, CSV and JSONL are generated in bounded batches from an independent database connection. ZIP writes a JSONL member and `metadata.json` to a spooled temporary file that rolls over to disk at 4 MiB, then Flask streams that file as a download.

## Render and Neon deployment

The app uses SQLite for local runs. When `DATABASE_URL` is a `postgres://` or `postgresql://` connection string, it initializes and uses Neon PostgreSQL. Schema creation is idempotent; startup does not delete rows or copy data from the local SQLite file. The local `data/` directory, SQLite databases, logs, and uploaded artifacts are excluded from Git.

For a Render Python web service connected to the Neon project:

1. Set the build command to `pip install ".[web,postgres]"`.
2. Set the start command to `gunicorn --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120 "amharic_wordgen.web:create_app()"`.
3. Add `DATABASE_URL` using the Neon connection string and add a generated `SECRET_KEY` in Render's environment settings. Keep both values out of Git and logs.
4. Use the Neon `DATABASE_URL` from the Oregon project to keep the service and database in the same region. The new Neon database starts empty; local SQLite data is not uploaded.

### Telegram collector

The **Telegram** page uses the Telegram Bot API webhook. It does not scrape Telegram web pages or WhatsApp. Create a bot with @BotFather, configure these values as private Render environment variables, and restart the service:

* `TELEGRAM_BOT_TOKEN`: token returned by @BotFather.
* `TELEGRAM_WEBHOOK_SECRET`: random 1–256 character value containing letters, digits, `_`, or `-`.
* `TELEGRAM_ADMIN_KEY`: a separate high-entropy key used to unlock the page's source controls.
* `PUBLIC_BASE_URL`: optional on Render when `RENDER_EXTERNAL_URL` is available; for local use, set it to an HTTPS tunnel origin.

Open `/telegram`, enter `TELEGRAM_ADMIN_KEY`, then use **Connect / refresh webhook**. Add the bot as an administrator to channels. In groups, make it an administrator or disable group privacy for the bot in @BotFather. The Bot API provides new updates only; it does not backfill old channel or group history. Telegram reports discovered chats to the page, where each source must be enabled before new posts are ingested. Private direct messages are ignored. The collector stores cleaned Ethiopic message text and minimal source/message provenance, uses the existing transactional document/lexicon store, and deduplicates webhook retries by chat, message, and content hash.

### PDF import

Open `/pdf` to upload a text-based PDF. The importer accepts up to 25 MB and 500 pages, extracts selectable PDF text using `pypdf`, removes non-Ethiopic text, tokenizes Ethiopic words, and writes the cleaned text and word counts through the same transactional document/lexicon store. The PDF binary is not persisted. A SHA-256-derived source key makes re-uploading the same file idempotent. Scanned/image-only PDFs need OCR and are reported as unsupported rather than being ingested as empty documents.

`/health` reports only the database type, never the connection string. A single Gunicorn worker is intentional because the crawler controller is process-local; PostgreSQL persists data across restarts, but multiple workers would each own a separate crawler controller.

Install only the browser fallback when it is specifically needed:

~~~powershell
python -m pip install -e ".[web,crawler]"
python -m playwright install chromium
~~~

Playwright is imported lazily, runs headless, aborts image/font/media requests and applies the same robots and address checks to each intercepted request. The default fetcher works without it. PDF/DOCX links are skipped, and local document upload is no longer available. The local crawler is not a legal license detector. Operators need to check source terms, copyright, robots directives and reuse rights before publishing or redistributing extracted material. For production, isolate the worker behind an outbound firewall, cap the storage directory, review the logged user agent, and move from one SQLite writer to a durable task queue plus object storage only after adding distributed leases and per-host coordination.

### Crawler verification scope

`tests/test_crawler.py` checks canonical URL cleanup, local/private-IP rejection, Ethiopic script scoring, boilerplate removal, mocked page ingestion/deduplication, and filtered TXT/JSONL/ZIP downloads. It does not contact external sites. The network adapter also needs staging tests against an operator-approved public test domain before a broad crawl. Never use tests to probe private networks or bypass a site's crawl restrictions.
