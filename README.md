# Predicting M&A targets with machine learning: evidence from the US and Switzerland

Louis Megow · Advanced Data Analytics (HEC Lausanne), Autumn 2026 · Paper: `paper/paper.pdf` · Video (15 min): *link to come*

**What it does.** Builds takeover-bid labels for US listed firms from SEC EDGAR metadata only (10-K cohorts
2012–2025), predicts next-year bids with a Palepu-style logit, tree ensembles and an MLP, and tests whether a
US-trained model ranks SIX-listed Swiss firms. Main results (test cohorts 2021–2025, base rate 5.0%): the random forest
has the highest PR-AUC, 0.078 vs. 0.059 for the Palepu logit. It is not significantly better than the L1 logit
(+0.005, 95% CI [-0.002, +0.013]) but is better than gradient boosting (+0.006 [+0.002, +0.011]). Its top-5% hit
rate is 9.5% vs. 7.2% for the Palepu logit (+2.4 pp [-0.1, +5.0]): suggestive, not significant. Nonlinearity and
richer variables each help but do not add up; the EDGAR "footprint" variables add nothing out of sample (-0.003
[-0.008, +0.001]). The US-trained gradient boosting model ranks Swiss firms better than chance (ROC-AUC 0.68, CI
0.59–0.77, 29 offers); the logit is at chance (0.47). The screening value is small, and the Swiss result is
indicative only.

**Install (Python 3.12).** `pip install -r requirements.txt` (versions pinned to the environment the results were
produced with).

**Quick demo.** `python main.py --demo` walks through one company and trains one test year's model live
(seconds, saves nothing). `python main.py --quick` prints the headline results from the committed outputs, then
`streamlit run app.py` opens a dashboard (overview, annual top-5% screens 2021–2025, company lookup, Swiss aggregates).
`python main.py` reruns stages 03–07 first. Apart from `--demo`, both files only read committed results.

**Run.** `python run_all.py` runs stages 03–07, each notebook in a fresh kernel, from the committed
`data/processed/` files. `python run_all.py --from 02` also rebuilds the SEC tables (needs the SEC bulk files, see
`data/raw/README.md`); `python run_all.py --only 05b 07` runs selected stages. Stages 04 and 06 need the licensed
Swiss export and are skipped without it; stage 07 reads their committed aggregate outputs.

| Stage | Code | Input → output | Runtime |
|---|---|---|---|
| 01 | `code/scrape_takeover_ch.py`, `code/fetch_reference_data.py` | takeover.ch offers, SIX issuers, World Bank, FRED → `data/external/` (run by hand, not in `run_all.py`) | not timed |
| 02 | `code/02_extract_sec.ipynb` | SEC bulk files (about 27 GB of JSON) → `data/processed/sec_*.parquet` | 49 s |
| 03 | `code/03_build_us_panel.ipynb` | events, labels, validation summary, US firm-year panel and features | 5 s |
| 04 | `code/04_build_ch_panel.ipynb` | Datastream export + takeover.ch offers → Swiss panel (licensed, not committed) | 2 s |
| 05 | `code/05_model_us.ipynb` | dev-fold tuning (452 fits; checks the frozen parameters), walk-forward test 2021–2025 | 154 s |
| 05b | `code/05b_evaluate_us.ipynb` | metrics, bootstrap CIs, top-k, 2×2, calibration, importance, robustness | 139 s |
| 06 | `code/06_transfer_ch.ipynb` | US-trained models scored on Swiss firms | 28 s |
| 07 | `code/07_figures_tables.ipynb` | `tables/*.tex`, `figures/*.pdf` for the paper | 4 s |

Runtimes measured on a MacBook Air (Apple M4, 10 cores, 16 GB RAM), 14 Dec 2026; details per run in
`results/run_meta/`. Stage 02 reads one firm's JSON at a time in parallel worker processes, either straight from
`companyfacts.zip` and `submissions.zip` or from the unzipped folders (about 19 GB and 8 GB). Disk: the two zips,
plus about 27 GB if you unzip them. It runs in 16 GB RAM (the machine above); peak memory was not measured. The SEC
zips and the Datastream export are downloaded by hand (`data/raw/README.md`); the SER delisting table was copied by
hand from the SER website (`data/external/SOURCES.md`). Shared code is in `code/matk/` (labels, panel, features,
splits, models, evaluation, Swiss data); tests in `tests/` (`pytest`).

**Data and licences.** SEC EDGAR bulk data (public, free to reuse; snapshot 4 Dec 2026); Swiss Takeover Board
offers (takeover.ch, public decisions); SIX, SER, World Bank and FRED reference files (`data/external/SOURCES.md`).
Swiss financials come from LSEG Datastream via CEDIF (UNIL): licensed and not redistributed. The repo has the code,
the field list (`data/raw/README.md`), aggregate Swiss results and the offer-to-ISIN match table. Swiss per-firm
scores are not committed until CEDIF confirms the licence allows it. The FRED exchange-rate files are reference
only and are not read by any stage.

**Reproducibility (Req. 4.25).** Stages 03, 05, 05b and 07 run from the repo alone. Stage 02 needs the SEC bulk
downloads (see above); its outputs are committed. Stages 04 and 06 need the licensed Datastream file;
their aggregate outputs (`results/metrics/ch_*.csv`) are committed. The hyperparameters were frozen in commit
`0b57790` before any test cohort was scored; notebooks 05, 05b and 06 check the frozen file against its SHA-256.

**Course material.** Course material was used for methods only; no course code is reused verbatim.

**AI tools.** Declared in the paper, section 9 ("Appendix: declaration of tools used").
