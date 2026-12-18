# Semantic Search API

> AI-powered semantic search for e-commerce — find products by meaning, not just keywords.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

Traditional keyword search fails when customers search *"affordable running shoes for wide feet"* but your catalog says *"budget athletic footwear, wide fit"*. This API bridges that gap using Google Gemini embeddings and Qdrant vector search to match intent, not just words.

---

## Features

- 🤖 **Semantic Search** — Google Gemini embeddings understand natural language queries
- ⚡ **Vector Similarity** — Qdrant powers fast, accurate nearest-neighbor search
- 🛒 **WooCommerce Ready** — Real-time product sync via webhooks
- 🔐 **JWT Auth** — License key authentication with per-domain validation
- 📊 **Usage Analytics** — Per-client quota tracking and dashboard
- 🧠 **Redis Caching** — Reduces latency for repeated or similar queries
- **AI Analytics for Magento** — Background Claude jobs for the `Czargroup_AiAnalytics` module (see [AI Analytics](#ai-analytics-for-magento))

---

## How It Works

```
Client Query → JWT Auth → Gemini Embedding → Qdrant Vector Search → Ranked Results
                                                       ↑
                                          WooCommerce Webhook Sync
```

Products are embedded once on ingestion and stored in Qdrant. At query time, the search term is embedded and compared against the product vectors — results are ranked by semantic similarity, not keyword overlap.

---

## Quick Start

### Prerequisites

| Dependency | Version |
|------------|---------|
| Python | 3.9+ |
| MySQL | 8.0+ |
| Redis | 6.0+ |
| Qdrant | latest |

### Installation

```bash
# 1. Clone and enter the project
git clone https://github.com/your-org/semantic-search.git
cd semantic-search

# 2. Create and activate virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt        # Production
pip install -r requirements-dev.txt   # Development (adds linting, testing tools)

# 4. Configure environment
cp .env.example .env
# Edit .env — see Configuration section below

# 5. Install pre-commit hooks (dev only)
pre-commit install
```

### Configuration

Copy `.env.example` to `.env` and fill in your values:

```env
# ── Database ──────────────────────────────────────────
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your_username
MYSQL_PASSWORD=your_password
MYSQL_DB=semanticsearch

# ── Vector Database ───────────────────────────────────
QDRANT_HOST=localhost
QDRANT_PORT=6333
QDRANT_COLLECTION=products   # Name of your Qdrant collection

# ── AI / Embeddings ──────────────────────────────────
GEMINI_API_KEY=your_gemini_api_key   # Get from console.cloud.google.com

# ── AI Analytics (Claude) ─────────────────────────────
ANALYTICS_ANTHROPIC_API_KEY=          # Own Anthropic workspace; empty turns the routes off (503)
ANALYTICS_MODEL=claude-opus-5-5

# ── Authentication ────────────────────────────────────
JWT_SECRET=your_super_secret_jwt_key  # Use a strong random string (32+ chars)

# ── Cache ─────────────────────────────────────────────
REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_DB=0

# ── WooCommerce ───────────────────────────────────────
WC_WEBHOOK_SECRET=your_webhook_secret  # Set same value in WooCommerce settings
```

> ⚠️ Never commit your `.env` file. It's in `.gitignore` by default.

### Running the Server

```bash
# Development (auto-reload on code changes)
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000

# Production
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The interactive docs are **off by default** — `/docs`, `/redoc` and
`/openapi.json` are not mounted, and 404 like any unknown path. The schema is a
complete index of every licensing, sync and admin route with its
payload shape and its auth header, so it is not something to publish from a
production box.

To turn them on for local development, set `AICHATBOT_ENABLE_DOCS=1` and
restart:
- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

The admin console's System screen reports it as an outstanding finding if it is
ever left on in production.

---

## API Reference

All endpoints require `Authorization: Bearer <your_license_key>` unless noted.

### Search

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/search` | Semantic product search |

### Product Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/ingest` | Bulk ingest products |
| `POST` | `/ingest/delete` | Remove a product |
| `POST` | `/sync/batch` | Batch sync products |
| `GET`  | `/sync/status` | Check sync status |

### Webhooks (WooCommerce)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/webhook/product-created` | Handle new product |
| `POST` | `/webhook/product-updated` | Handle product update |
| `POST` | `/webhook/product-deleted` | Handle product deletion |

### Dashboard

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/dashboard/client/{client_id}` | Client usage and analytics |

---

### AI Analytics

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/magento/analytics/jobs` | Start a Claude job; answers `202` with a job ID |
| `GET`  | `/api/magento/analytics/jobs/{job_id}` | Job status, usage, and the sealed answer when done |
| `POST` | `/api/magento/analytics/jobs/{job_id}/collected` | Confirm the answer is stored; deletes our copy |

---

## AI Analytics for Magento

The Magento module `Czargroup_AiAnalytics` does its own statistics on the merchant's server and uses this backend only to ask Claude. Three routes in `backend/app/analytics/` start a job, report on it and delete its answer. The full design is in the module repository, `docs/ARCHITECTURE.md` sections 5 to 8 and `docs/AI_CORE_PLAN.md`.

### How a job runs

1. The module posts `{"kind": ..., "payload_encrypted": ...}` with its licence key as the bearer token. The key must be valid for the store's domain and for the product `magento_analytics`.
2. The fact sheet is opened in memory and checked. It is never stored and never logged.
3. A background task in the same process calls Claude once, with that kind's instructions and a strict answer schema.
4. The answer is sealed with the store's licence key and kept until the module collects it, at most 7 days.
5. Tokens and cost are saved with the job, and in the usage table as not billable.

Sealing is AES-256-CBC with `SHA256(licence key)` as the key and `base64(iv + ciphertext)` as the layout (`sealed.py`).

### Job kinds

| Kind | What Claude does | Prompt | Effort | Max output tokens |
|------|------------------|--------|--------|-------------------|
| `check` | Counts the facts it received; a connection test | `check-1` | low | 4,096 |
| `review` | Reviews the day's cards and page figures: reasons, groups, moves, lead lines | `review-5` | high | 21,000 |
| `catalog` | Judges whether a new listing replaced an older one | `catalog-1` | medium | 21,000 |
| `festival` | Decides what goes on the Do and Don't lists for one sales event | `festival-5` | high | 21,000 |
| `story` | Works out what happened in the store over four weeks: asks for data, or writes the story | `story-3` | high | 21,000 |

A `story` takes several jobs. Each gets everything found so far and answers with up to six questions, which the module runs on the store's data, or with the finished story. Nothing is kept here between two jobs. `story_text.py` turns the sheet into compact tables before Claude reads it, and with no rounds left the answer schema has no field for questions.

Kinds live in `kinds.py`, the story in `story.py`, and what they share in `job_kind.py`. When a kind's instructions or schema change, raise its `prompt_version` in the same commit: the module stores it with every job.

This backend checks only the shape of an answer. Figures, evidence and targets are checked by the module, which has the store's data.

### Limits

| Limit | Value |
|-------|-------|
| Open jobs per customer account | 3 |
| Jobs per customer account in 24 hours | 50 |
| Fact sheet | 2 MB |
| One Claude request | 5 minutes, 2 retries |
| A job that does not finish | `interrupted` after 20 minutes |
| Job rows | 90 days |

Over a limit the routes answer `429`. A restart ends the running job; the module tries again later.

### Setting it up on a server

1. Set `ANALYTICS_ANTHROPIC_API_KEY` (and `ANALYTICS_MODEL` if needed) in `.env`.
2. Apply `migrations/008_analytics_jobs.sql`.
3. Add the `magento_analytics` row to the `products` table. `scripts/migrate_v2_schema.py` seeds it from `catalog.py` together with other changes; by default it only prints what it would do, so read that first.
4. Install the pinned `anthropic==0.125.0` from `requirements.txt`. The chatbot's `langchain-anthropic` blocks 1.x and later.
5. Restart the API and issue a licence for `magento_analytics` to the store.
6. On the store, run `bin/magento aianalytics:ai --run-now --wait`.

### Logs

`logs/api.log` skips these routes. The Anthropic SDK writes whole requests at DEBUG level, so `claude.py` filters its loggers and drops any record that holds a fact sheet. Keep that filter when changing the log setup, and keep the marker text in every kind's message, because the filter looks for it.

### Tests

```bash
docker exec -w /app semantic_api python -m pytest tests/analytics -p no:cacheprovider -o addopts="" -q
```

They mock Claude and need no key.

---

## Rate Limits

| Plan | Monthly Searches |
|------|-----------------|
| Starter | 10,000 |
| Growth | 100,000 |
| Pro | 500,000 |

---

## Project Structure

```
semantic-search/
├── backend/
│   └── app/
│       ├── analytics/        # Claude jobs for the Magento AI Analytics module
│       ├── routers/          # API route handlers
│       ├── services/         # Business logic (search, embedding, sync)
│       ├── config.py         # Settings and env loading
│       └── main.py           # FastAPI app entry point
├── migrations/               # Numbered SQL files
├── scripts/                  # One-off and maintenance scripts
├── tests/                    # Test suite (mirrors backend/ structure)
├── .github/
│   ├── workflows/            # CI/CD pipelines
│   └── PULL_REQUEST_TEMPLATE.md
├── requirements.txt          # Production dependencies
├── requirements-dev.txt      # Dev dependencies
├── pyproject.toml            # Tool configuration (black, isort, mypy)
├── .env.example              # Environment variable template
└── README.md
```

---

## Development

### Code Quality Tools

| Tool | Purpose | Run with |
|------|---------|----------|
| `black` | Code formatting | `black backend/` |
| `isort` | Import sorting | `isort backend/` |
| `flake8` | Linting | `flake8 backend/` |
| `mypy` | Type checking | `mypy backend/` |
| `bandit` | Security scanning | `bandit -r backend/` |
| `safety` | Dependency CVEs | `safety check` |

Pre-commit hooks run all of these automatically before each commit.

### Running Tests

```bash
# Full test suite
pytest

# With coverage report
pytest --cov=backend --cov-report=html

# Single file
pytest tests/test_search.py

# Verbose output
pytest -v
```

### Before Opening a PR

- [ ] Tests pass (`pytest`)
- [ ] No linting errors (`flake8 backend/`)
- [ ] Type checks pass (`mypy backend/`)
- [ ] New features have tests
- [ ] `.env.example` updated if new env vars were added

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature-name`
3. Make your changes with clear, atomic commits using [Conventional Commits](https://www.conventionalcommits.org/):
   - `feat: add multi-language search support`
   - `fix: resolve timeout on large batch ingestion`
   - `docs: add webhook setup guide`
4. Push and open a Pull Request against `main`
5. Fill in the PR template — describe what changed, why, and how to test it

Please keep PRs focused on a single concern. Large, unrelated changes are harder to review and slower to merge.

---

## Security

- Do **not** open a GitHub issue for security vulnerabilities
- Email **security@semanticsearch.com** with details
- We aim to respond within 48 hours

---

## Support

| Channel | Link |
|---------|------|
| 📧 Email | support@semanticsearch.com |
| 🐛 Bug reports | [GitHub Issues](https://github.com/your-org/semantic-search/issues) |
| 📖 Full docs | [ReadTheDocs](https://semantic-search.readthedocs.io/) |

---

## License

MIT License — see [LICENSE](LICENSE) for details.