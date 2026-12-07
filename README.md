# ConfLens: a Conference Paper Analyzer

[![Lint](https://img.shields.io/github/actions/workflow/status/picaultj/conflens/lint.yml?branch=main&logo=github&label=lint)](https://github.com/picaultj/conflens/actions/workflows/lint.yml)
[![Tests](https://img.shields.io/github/actions/workflow/status/picaultj/conflens/test.yml?branch=main&logo=github&label=tests)](https://github.com/picaultj/conflens/actions/workflows/test.yml)
[![PyPI version](https://img.shields.io/pypi/v/conflens?logo=pypi&logoColor=white&label=pypi)](https://pypi.org/project/conflens/)
[![Downloads](https://pepy.tech/badge/conflens)](https://pepy.tech/project/conflens)
[![Python versions](https://img.shields.io/pypi/pyversions/conflens?logo=python&logoColor=white)](https://pypi.org/project/conflens/)
[![Stars](https://img.shields.io/github/stars/picaultj/conflens?logo=github&style=flat)](https://github.com/picaultj/conflens/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/picaultj/conflens?logo=github)](https://github.com/picaultj/conflens/commits/main)
[![Issues](https://img.shields.io/github/issues/picaultj/conflens?logo=github)](https://github.com/picaultj/conflens/issues)
[![License: MPL 2.0](https://img.shields.io/badge/license-MPL%202.0-brightgreen.svg)](https://github.com/picaultj/conflens/blob/main/LICENSE)
[![uv](https://img.shields.io/badge/managed%20by-uv-DE5FE9.svg?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Built with NiceGUI](https://img.shields.io/badge/UI-NiceGUI-2b6cb0.svg)](https://nicegui.io)

A desktop-style web app (built with [NiceGUI](https://nicegui.io)) that:

1. **Browses** papers from a chosen **source** and retrieves their abstracts:
   - the [ACL Anthology](https://aclanthology.org) (default; e.g. `acl-2026`),
   - **EMNLP**, **NAACL**, **EACL**, **COLING**, **AACL-IJCNLP**, **CoNLL** and the
     **TACL** journal (also on the ACL Anthology; e.g. `emnlp-2024`, `eacl-2026`,
     `coling-2025`; pre-2020 events such as `conll-2019` work too),
   - **ICML**, **AISTATS**, **COLT**, **UAI** and **CoRL** proceedings from
     [PMLR](https://proceedings.mlr.press), by venue + year (e.g. `ICML 2025`)
     or volume (`v267`) — titles, authors, PDFs **and abstracts** in one download,
   - **IJCAI** accepted-paper pages (e.g. <https://2026.ijcai.org/accepted-papers/>),
   - **OpenReview** venues — **ICLR / NeurIPS** and more — via the public JSON API,
     by venue id (e.g. `ICLR.cc/2024/Conference`, `NeurIPS.cc/2024/Conference`), and
   - **PSCC** (Power Systems Computation Conference) proceedings, by year
     (e.g. `2024`) — titles + PDFs (abstracts aren't published, so classification
     is title-based), and
   - **ISGT Europe** (IEEE PES) via the open **DBLP** index, by venue + year
     (e.g. `isgteurope 2024`) — titles + DOI links, title-based (the generic
     DBLP adapter works for any DBLP-indexed conference).

   The scraper is pluggable — adding another conference is one adapter in
   `conflens/sources.py`.
2. **Classifies** each paper with an LLM against a customizable
   **theme** (default *Agentic AI*), keeping only those whose core contribution
   matches.
3. **Discovers topics** within the selected papers (LLM-based by default, with an
   optional BERTopic backend) and shows, for each topic, how many papers it
   contains and a direct **PDF link** to the full text of every paper.


![overview](docs/overview.png)

## Contents

- [Quick start](#quick-start) · [Run with Docker](#run-with-docker) · [LLM providers](#llm-providers)
- [Architecture](#architecture) · [How it works](#how-it-works)
- [Configuration](#configuration-in-the-ui) · [Features](#features)
- [Caching](#caching) · [Cost](#cost) · [BERTopic](#optional-bertopic)
- [Development](#development)

## Quick start

Install from PyPI (Python 3.13+) and run:

```bash
pip install conflens
conflens                                   # → http://localhost:6868
```

Or from a clone, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                   # Claude, OpenAI, LiteLLM work out of the box
cp .env.example .env                       # then fill in your provider key(s)
uv run conflens                           # or: uv run python run.py
```

(`conflens` is the console command once the package is installed;
`conference-analyzer` remains as an alias.)

Then open <http://localhost:6868>.

**Configuration.** `conflens` needs an LLM provider key, supplied any of three
ways:

- **Environment variable** — `export ANTHROPIC_API_KEY=…` (or `OPENAI_API_KEY`,
  plus `OPENAI_BASE_URL` for an OpenAI-compatible endpoint; `LITELLM_API_KEY`).
- **A `.env` file** in the directory you launch `conflens` from — same keys, one
  `NAME=value` per line. It's loaded automatically from the current working
  directory (from a clone, copy [`.env.example`](https://github.com/picaultj/conflens/blob/main/.env.example) as a starting
  point). Real environment variables take precedence over `.env`.
- **The in-app “API key” field** at runtime.

OpenReview venues (ICLR / NeurIPS) additionally need `OPENREVIEW_TOKEN`, or
`OPENREVIEW_USERNAME` + `OPENREVIEW_PASSWORD` — set the same way, or typed into
the fields that appear in the UI when you pick the OpenReview source.

`uv` provisions the right Python automatically (pinned to 3.13 via
`.python-version`); you don't need to install it yourself.

### Run with Docker

```bash
cp .env.example .env          # fill in your provider key(s)
docker compose up --build     # → http://localhost:6868
```

The image is built with `uv` on Python 3.13 and includes all LLM
providers. A named volume persists the cache (scrapes + classifications) across
restarts. To clear the cache in a container:

```bash
docker compose run --rm app --clear-cache
```

Plain Docker (no compose) works too:

```bash
docker build -t conference-analyzer .
docker run --rm -p 6868:6868 --env-file .env \
  -v conf-cache:/home/app/.cache/conflens conference-analyzer
```

To also build the optional BERTopic backend into the image:
`docker build --build-arg EXTRAS="--extra bertopic" -t conference-analyzer .`

### LLM providers

Every LLM task (classification, topic discovery, topic assignment, topic
summaries) is a dedicated [PydanticAI](https://ai.pydantic.dev) agent with a
typed output model, so answers are schema-validated (and re-asked when invalid).
The agents run on any of three providers, chosen in the UI:

| Provider | API key (env var or the in-app field) | Notes |
|----------|----------------------------------------|-------|
| **Anthropic** (default) | `ANTHROPIC_API_KEY` | Claude models, native structured output |
| **OpenAI** | `OPENAI_API_KEY` | OpenAI or any OpenAI-compatible base URL |
| **LiteLLM** | `LITELLM_API_KEY` / `OPENAI_API_KEY` | point **LLM endpoint** at your own LiteLLM URL (OpenAI-compatible API) |

In the app, pick the
**LLM provider**, set the **Model**, and (for LiteLLM / OpenAI-compatible
servers) the **LLM endpoint**. An **API key** field overrides the env var when
set — handy for a self-hosted endpoint.

> **Note on the default event:** ACL 2026 proceedings may not be published yet.
> The app handles this gracefully and tells you so — try a past event such as
> `acl-2024` to see a full run.

## Architecture

A NiceGUI front end drives a linear pipeline — **browse → classify →
topic-model → summarize** — over a pluggable *source* (which conference) and a
pluggable *LLM provider* (which model), with every expensive step cached on disk.

```mermaid
flowchart LR
    UI["NiceGUI UI<br/>app.py"] --> PIPE["pipeline.py"]
    PIPE --> SRC["sources.py<br/>ACL Anthology venues · PMLR (ICML …) · IJCAI · OpenReview · PSCC · ISGT Europe"]
    PIPE --> CLS["classifier.py"]
    PIPE --> TOP["topics.py<br/>model + summarize"]
    CLS --> LLM["llm.py<br/>Anthropic · OpenAI · LiteLLM"]
    TOP --> LLM
    PIPE --> RES["AnalysisResult"] --> EXP["PPTX · BibTeX · JSON · CSV"]
    SRC -. cache .-> CACHE[("~/.cache/conflens")]
    CLS -. cache .-> CACHE
    TOP -. cache .-> CACHE
```

See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for component, sequence,
data-model and caching diagrams, plus extension points.

## How it works

| Stage | Module | Notes |
|-------|--------|-------|
| Sources | `conflens/sources.py` | Pluggable adapters (ACL Anthology venues, PMLR, IJCAI, OpenReview, PSCC, DBLP/ISGT Europe) behind one interface; registry + factory. |
| Scrape listing | `conflens/scraper.py` | ACL Anthology adapter: parses the event page; abstracts + authors fetched per paper and cached. |
| Near-duplicates | `conflens/dedup.py` | Flags near-identical titles (union-find + `difflib`); dependency-free. |
| Classify | `conflens/classifier.py` | Batched, structured-output calls; relevance + confidence + a one-line reason per paper (cached). |
| Topic model | `conflens/topics.py` | `llm` backend derives a taxonomy and assigns papers (primary + optional secondary topic); `bertopic` backend optional. |
| Summarize | `conflens/topics.py` | Per-topic description + common findings across the topic's papers (cached). |
| LLM agents | `conflens/agents.py`, `conflens/llm.py` | Dedicated PydanticAI agents (one per task) running on an Anthropic / OpenAI / LiteLLM model. |
| Orchestrate | `conflens/pipeline.py` | Runs the stages with progress reporting and cooperative cancel. |
| UI / exports | `conflens/app.py`, `pptx_export.py`, `bibtex.py` | NiceGUI; ECharts chart; interactive results view; PPTX / BibTeX / JSON / CSV export. |

## Configuration (in the UI)

- **Source** — `ACL Anthology` and its venues (`EMNLP`, `NAACL`, `EACL`, `COLING`,
  `AACL-IJCNLP`, `CoNLL`, `TACL`), the PMLR venues (`ICML`, `AISTATS`, `COLT`,
  `UAI`, `CoRL`), `IJCAI`, `OpenReview (ICLR / NeurIPS)`, `PSCC`, or
  `ISGT Europe (via DBLP)`. Switching prefills the base URL and target below and
  relabels them. (All ACL Anthology entries share one adapter and accept any
  Anthology event slug, e.g. `acl-2024`, `emnlp-2023`, `conll-2019`; likewise all
  PMLR entries accept any PMLR venue + year or volume.)
- **Base URL** — the site/API root (e.g. `https://aclanthology.org`,
  `https://2026.ijcai.org`, `https://api2.openreview.net`); change it to point at
  a mirror, another year, or the v1 API host (`https://api.openreview.net`).
- **Event / target** — for ACL, a slug (`acl-2024`, `emnlp-2023`, …) or full
  event URL; for IJCAI, the accepted-papers path or full URL; for OpenReview, the
  **venue id** (`ICLR.cc/2024/Conference`, `NeurIPS.cc/2024/Conference`) or a
  venue group URL; for PSCC, a **year** (`2024`, `2022`, …) or a full listing URL;
  for ISGT Europe, a DBLP **venue + year** (`isgteurope 2024`) or proceedings key;
  for PMLR venues, the **venue + year** as PMLR lists it (`ICML 2025`,
  `AISTATS 2026`, `CoRL 2025`), a volume (`v267`) or a volume URL.

  > **Title-based sources** — PSCC and DBLP-backed venues (ISGT Europe) don't
  > expose abstracts, so classification runs on titles alone (still useful, just
  > coarser). The DBLP adapter is generic: any DBLP-indexed conference works by
  > passing `<venue> <year>`. IEEE-Xplore-only venues that DBLP doesn't index
  > (e.g. **PowerTech**, **PES General Meeting**) can't be added without an IEEE
  > Xplore API key.

  > **OpenReview auth** — OpenReview gates anonymous note queries behind an
  > anti-bot challenge (HTTP 403), so ICLR / NeurIPS venues need credentials:
  > set `OPENREVIEW_TOKEN`, or `OPENREVIEW_USERNAME` + `OPENREVIEW_PASSWORD`
  > (see `.env.example`); the adapter logs in and authenticates automatically.
- **Theme** — any phrase; defaults to *Agentic AI*.
- **Theme definition** — optional free text clarifying what the theme includes
  or excludes (e.g. *"tool-using LLM agents; exclude pure RL"*). It is threaded
  into classification, topic discovery, and summaries to sharpen relevance, and
  is part of the classification cache key.
- **LLM provider** — Anthropic (default), OpenAI, or LiteLLM.
- **Model** — free-text; defaults per provider (`gpt-6-luna` for OpenAI /
  LiteLLM, `claude-opus-4-8` for Anthropic). Suggestions appear as placeholder text.
- **LLM endpoint / API key** — a custom base URL (LiteLLM or any
  OpenAI-compatible server) and an optional key override.
- **Topic engine** — `LLM` (no extra deps) or `BERTopic` (requires the
  optional `bertopic` install).
- **Max papers**, **target topics**, **minimum confidence** — tuning knobs.

## Features

- Per-topic bar chart of paper counts.
- For each topic, an LLM-generated **description** and **5–10 common findings**
  (synthesised across the topic's papers, not paper-specific), shown above the
  paper list.
- **Multi-topic assignment** — a paper can belong to a primary topic and, when it
  genuinely spans two areas, a secondary one; secondary memberships show an
  *"Also in: …"* line, and the CSV export lists every assigned topic.
- **Near-duplicate detection** — papers with near-identical titles (e.g. a
  preprint and its camera-ready) are clustered with a dependency-free fuzzy match
  and flagged with a *near-dup* badge naming the representative; the count of
  groups appears in the summary and a `duplicate_of` column is added to the CSV.
- A **keyword search** that filters the papers by their title or abstract —
  comma-separated keywords (each may contain spaces), matched with AND. Matched
  keywords are **highlighted** in the title and abstract, topics with no match
  are hidden, and a **"Search all topics"** toggle flattens every match into one
  ranked list (a multi-topic paper appears once, tagged with its topics).
- A **live confidence slider** in the results view: because the raw model
  judgement is cached, re-thresholding re-filters the papers, counts, and chart
  instantly — no re-run.
- **Sort** papers by confidence, title, or year, and **filter by author** —
  all applied live on top of the search and confidence filters.
- **Save / load a run** — the JSON export is a complete snapshot; use *"Load
  saved run"* to reopen it later and browse, search, and re-threshold without
  re-analysing.
- Expandable abstracts and a per-paper relevance rationale.
- One-click **PDF** links to every paper's full text.
- A **Cancel** button and elapsed-time readout for long runs; LLM calls
  automatically retry transient errors (rate limits / 5xx / timeouts).
- Export results as a **PPTX** slide deck, **BibTeX**, **JSON**, or **CSV**.
  The deck (built with `python-pptx`) has a title slide, a papers-per-topic
  chart, and per topic an overview slide (description + common findings) plus
  slides listing its papers with clickable PDF links.
- On-disk caching of scraped data so re-runs are fast (see below).

### Output examples

<img width="1503" height="637" alt="image" src="https://github.com/user-attachments/assets/c61f127a-3721-4489-ac19-aa3ed7ed0697" />

<img width="1119" height="609" alt="image" src="https://github.com/user-attachments/assets/e8e086a9-29ca-4ae5-93a7-c4900ea7dce0" />

<img width="1128" height="776" alt="image" src="https://github.com/user-attachments/assets/0a046172-09e0-40ef-8cad-4664844ac07d" />


## Caching

Everything expensive is cached on disk under `~/.cache/conflens`:

- the **event listing** is cached per event/page URL,
- each paper's **abstract + authors** is cached per paper id, and
- **classification results** are cached per *(provider + model, theme)* and keyed
  by each paper's title+abstract hash. The raw model judgement is stored, so the
  **minimum-confidence** threshold is applied at read time — adjusting it never
  triggers a re-call.
- **topic summaries** (description + common findings) are cached per
  *(provider + model, theme)* and keyed by the topic's exact paper membership.

So re-running with a **different theme** reuses the cached scrape (only
classification re-runs), and **re-running the same theme + model is essentially
free**. Changing the model or a paper's abstract re-classifies only what's
affected. Tick **“Refresh from source”** in the UI to bypass every cache and
rebuild from scratch.

To wipe the cache from the command line:

```bash
uv run conflens --clear-cache                     # default ~/.cache/conflens
uv run conflens --clear-cache --cache-dir /path/to/cache
```

Other flags: `--host`, `--port` (run `conflens --help`).

## Cost

Classification batches ~20 papers per request, so a 150-paper run is a handful
of API calls. Pick a small model (e.g. `claude-haiku-4-5` or `gpt-4o-mini`) to
minimise cost.

## Optional: BERTopic

```bash
uv sync --extra bertopic
```

Then pick **BERTopic** as the topic engine in the UI. It clusters
sentence-embeddings instead of asking the LLM to organise topics.

## Development

```bash
uv sync              # installs the dev group (pytest + ruff) too
uv run pytest        # run the test suite
uv run ruff check .  # lint
uv build             # build the wheel/sdist
```

CI is GitHub Actions, one workflow per concern, each running on **every pushed
commit** and every PR:

- **`lint.yml`** — ruff on every commit.
- **`test.yml`** — pytest + package build.
- **`release.yml`** — version bump + tag on PR merge (see below).

The tests are network- and API-free (parsers run on HTML fixtures; the LLM
stages run the real agents on an offline PydanticAI test model), so they're fast and deterministic.

