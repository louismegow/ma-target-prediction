# Predicting M&A targets with machine learning: evidence from the US and Switzerland

Louis Megow · Advanced Data Analytics (HEC Lausanne), Autumn 2026 · Paper: `paper/paper.pdf` · Video (15 min): *link to come*

**What it does.** Builds takeover-bid labels for US listed firms from SEC EDGAR metadata only (10-K cohorts
2012–2025), predicts next-year bids with a Palepu-style logit, tree ensembles and an MLP, and tests whether a
US-trained model ranks SIX-listed Swiss firms. Main results: the random forest reaches a test PR-AUC of 0.078 vs.
0.059 for the Palepu logit (base rate 5.0%); nonlinearity and richer variables each help but do not add up; the
EDGAR "footprint" variables add nothing out of sample; gradient boosting transfers to Swiss firms in ranking
(ROC-AUC 0.68), the logit does not.

**Install (Python 3.12).** `pip install -r requirements.txt` (versions pinned to the environment the results were
produced with).

**Run.** `python run_all.py` runs stages 03–07, each notebook in a fresh kernel, from the committed
`data/processed/` files. `python run_all.py --from 02` also rebuilds the SEC tables (needs the SEC bulk files, see
`data/raw/README.md`); `python run_all.py --only 05b 07` runs selected stages. Stages 04 and 06 need the licensed
Swiss export and are skipped without it; stage 07 reads their committed aggregate outputs.

| Stage | Notebook | Input → output | Runtime |
|---|---|---|---|
| 02 | `code/02_extract_sec.ipynb` | SEC bulk files (19 GB JSON) → `data/processed/sec_*.parquet` | 49 s |
| 03 | `code/03_build_us_panel.ipynb` | events, labels, validation summary, US firm-year panel and features | 5 s |
| 04 | `code/04_build_ch_panel.ipynb` | Datastream export + takeover.ch offers → Swiss panel (licensed, not committed) | 2 s |
| 05 | `code/05_model_us.ipynb` | dev-fold tuning (452 fits; checks the frozen parameters), walk-forward test 2021–2025 | 154 s |
| 05b | `code/05b_evaluate_us.ipynb` | metrics, bootstrap CIs, top-k, 2×2, calibration, importance, robustness | 139 s |
| 06 | `code/06_transfer_ch.ipynb` | US-trained models scored on Swiss firms | 28 s |
| 07 | `code/07_figures_tables.ipynb` | `tables/*.tex`, `figures/*.pdf` for the paper | 4 s |

Runtimes measured on a MacBook Air (Apple M4, 10 cores, 16 GB RAM), 14 Dec 2026; details per run in
`results/run_meta/`. Shared code is in `code/matk/` (labels, panel, features, splits, models, evaluation, Swiss
data); tests in `tests/` (`pytest`).

**Data and licences.** SEC EDGAR bulk data (public, free to reuse; snapshot 4 Dec 2026); Swiss Takeover Board
offers (takeover.ch, public decisions); SIX, SER, World Bank and FRED reference files (`data/external/SOURCES.md`).
Swiss financials come from LSEG Datastream via CEDIF (UNIL): licensed and not redistributed. The repo has the code
and the field list (`data/raw/README.md`) and only aggregate Swiss results.

**Reproducibility (Req. 4.25).** Stages 03, 05, 05b and 07 run from the repo alone. Stage 02 needs the SEC bulk
downloads (about 19 GB unzipped); its outputs are committed. Stages 04 and 06 need the licensed Datastream file;
their aggregate outputs (`results/metrics/ch_*.csv`) are committed. The hyperparameters were frozen in commit
`0b57790` before any test cohort was scored; notebooks 05, 05b and 06 check the frozen file against its SHA-256.

**AI tools.** Declared in the paper appendix and in `docs/ai_usage_log.md`.
