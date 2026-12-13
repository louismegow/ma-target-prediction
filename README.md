# Predicting M&A targets with machine learning: evidence from the US and Switzerland

Lou Megow · Advanced Data Analytics (HEC Lausanne), Autumn 2026 · Paper: `paper/paper.pdf` (to come) · Video (15 min): *link to come*

> Work in progress. This README is a stub and will be completed by Fri 18 Dec (runtimes, reproduction steps).

**What it does.** It builds takeover-bid labels for US listed firms from SEC EDGAR metadata (2012–2025 10-K cohorts),
predicts next-year bids with a Palepu-style logit vs tree ensembles and an MLP, and tests how a US-trained model
transfers to SIX-listed Swiss firms.

**Install (Python 3.12).** `pip install -r requirements.txt` (versions pinned to the environment the results were produced with).

**Run.** `python run_all.py --from 03` (stages 03–07; uses the committed `data/processed/*`).
Full rebuild from raw SEC files: `python run_all.py --from 01` (needs the SEC bulk files, see `data/raw/README.md`).

| Stage | Notebook | Input → Output | Runtime (machine) |
|---|---|---|---|
| 01 | `code/01_get_data.ipynb` | SEC bulk zips (download) | … |
| 02 | `code/02_extract_sec.ipynb` | raw SEC → `data/processed/sec_*.parquet` | … (MacBook Air; Req. 4.25) |
| 03 | `code/03_build_us_panel.ipynb` | events, labels, US firm-year panel | … |
| 04 | `code/04_build_ch_panel.ipynb` | Swiss panel from licensed Datastream file (not included) | … (Req. 4.25) |
| 05 | `code/05_model_us.ipynb` | tuning, walk-forward test predictions | … |
| 06 | `code/06_transfer_ch.ipynb` | US model scored on Swiss firms | … |
| 07 | `code/07_figures_tables.ipynb` | all paper figures and tables | … |

**Data and licences.** SEC EDGAR (public, free to reuse); Swiss Takeover Board (takeover.ch) public decisions;
SIX / SER / World Bank / FRED reference files (`data/external/SOURCES.md`); Swiss financials from LSEG Datastream via
CEDIF: licensed and not redistributed (code and field list provided, see `data/raw/README.md`).

**AI tools.** Declared in the paper appendix and in `docs/ai_usage_log.md`.
