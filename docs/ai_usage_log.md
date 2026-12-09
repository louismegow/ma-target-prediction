# AI usage log (Req. 5.1–5.4, 6.6)

One line per session. This feeds the paper's Appendix "Declaration of tools used". Lou must be able to explain
everything produced here.

| date | tool (name, model/version) | what it was asked to do | files affected | how output was checked |
|---|---|---|---|---|
| 2026-12-07 | Claude (Anthropic), claude.ai planning chat | wrote the data plan, the implementation plan (coding-plan) and verification notes | docs/data-plan.md, docs/coding-plan.md (planning only) | read, adapted by Lou |
| 2026-12-07 | Claude (Anthropic), claude.ai | generated scrape_takeover_ch.py (scraper of the takeover.ch transaction list) | code/scrape_takeover_ch.py, data/external/swiss_offers.csv | counts cross-checked against the site's own search (42/153/14) |
| 2026-12-07 | Claude (Anthropic), claude.ai | generated fetch_reference_data.py (SIX issuers, World Bank, FRED CHF/USD) | code/fetch_reference_data.py, data/external/* | run by Lou; outputs documented in data/external/SOURCES.md |
| 2026-12-09 | Claude (Anthropic, Claude Opus 5.5), claude.ai | inspected the Datastream export, wrote repo docs for Claude Code (developer notes, status, export notes, .gitignore, README stub, data/raw/README) | docs/*, .gitignore, .cursorignore, README.md, data/raw/README.md | read by Lou |
| 2026-12-09 | Claude Code (Anthropic, Claude Opus 5.5) | session 1: repo structure, git setup, Python 3.12 environment, package skeleton | code/matk/{__init__,config,utils}.py, tests/, requirements.txt, .gitignore | read by Lou; pytest (2 passed) |
| 2026-12-09 | Claude Code (Anthropic, Claude Opus 5.5) | added attribution header to the scraper, fixed its output path (data/external), added its dependencies | code/scrape_takeover_ch.py, requirements.txt | read by Lou; py_compile |
| 2026-12-09 | Claude Code (Anthropic, Claude Opus 5.5) | session 2: SEC bulk reader and stage-02 extraction (filings, company meta, first-reported 10-K values), smoke tests | code/matk/io_sec.py, code/matk/config.py, code/matk/utils.py, code/02_extract_sec.ipynb, tests/test_io_sec.py, data/processed/sec_*.parquet | pytest; smoke values checked against coding-plan §14 (Array/Pfizer tender sides, Apple FY2026 revenue, Array FY2018 float) |
| 2026-12-09 | Claude Code (Anthropic, Claude Opus 5.5) | session 3: deal documents → events → announcement date → acquirer S-4 screen → completion; test fixtures. Changed the announcement-date rule (latest 8-K 1.01 before the deal anchor, not the earliest) after it failed the Twitter case | code/matk/labels.py, tests/make_fixtures.py, tests/fixtures/*.json, tests/test_labels.py | pytest (13 passed); five worked cases from coding-plan §4.9; event counts per year inspected |
| 2026-12-09 | Claude Code (Anthropic, Claude Opus 5.5) | session 3b: firm-years, label assignment, universe filters and waterfall, public-float checks, Swiss offers checks, stage-03 notebook | code/matk/panel.py, code/matk/labels.py, code/matk/swiss.py, code/03_build_us_panel.ipynb, tests/test_labels.py, data/processed/us_events.parquet, results/metrics/waterfall.csv | pytest (16 passed); base rate per cohort within 1.5–8%; flagged floats and unmatched SER delistings inspected |
