# data/raw: raw inputs (NOT committed)

Everything in this folder except this README is gitignored. It contains large public bulk files and licensed data
that must not be redistributed (Req. 4.2b / 4.15).

## SEC EDGAR bulk data (public)
| Item | Source | Notes |
|---|---|---|
| `companyfacts/` or `companyfacts.zip` | https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip | XBRL facts per company (~19 GB unzipped, ~20.6k files). Rebuilt nightly by the SEC. |
| `submissions/` or `submissions.zip` | https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip | Filing history per company (~1M files incl. overflow files). |

- Snapshot used in this project: downloaded about 3 Dec 2026 (the exact `SNAPSHOT_DATE` = max filing date is written
  by stage 02 to `results/run_meta/02_extract_sec.json`).
- SEC fair-access policy: send a User-Agent with your name and e-mail, max 10 requests per second.
- Reuse: SEC EDGAR data is public and free to access and reuse. Derived compact tables are committed in
  `data/processed/`.

## Swiss financials: LSEG Datastream / Worldscope (licensed)
| Item | Source | Notes |
|---|---|---|
| `licensed/ch_datastream_2026-12-09.xlsx` | LSEG Datastream (Worldscope), obtained 9 Dec 2026 via CEDIF (UNIL) | 716 Swiss-market equities (246 active, 470 dead), Worldscope fields WC05350, WC02999, WC07230, WC01001, WC01551, WC01250, WC02001, WC02201, WC03101, WC03351, WC03255, WC03501, WC04860, WC04601, WC01201, WC02501, WC04551, WC07210 (FY2010–2025) and monthly MV (2010–2026). Structure below. |

Fields: WC05350 fiscal period end date, WC02999 total assets, WC07230 total assets (USD), WC01001 net sales,
WC01551 net income, WC01250 operating income, WC02001 cash and short-term investments, WC02201 current assets,
WC03101 current liabilities, WC03351 total liabilities, WC03255 total debt, WC03501 common equity, WC04860 cash flow
from operations, WC04601 capital expenditures, WC01201 R&D, WC02501 net PP&E, WC04551 cash dividends paid, WC07210
market cap (USD); MV monthly market value.

Structure: a `Navigator Export` sheet with one row per security (name, symbol, exchange, ISIN, Datastream code,
activity, delisting/dead dates), then one sheet per field with the securities in the same order: series label, code,
currency, and one column per fiscal year 2010–2025 (MV: one column per month 2010-01 to 2026-11). Values other than
WC07230, WC07210 and WC05350 are in local currency. The loader is `code/matk/swiss.py`.

**Licence: the raw data is not redistributed.** The repo contains the code that reads this file (stages 04 and 06)
and only aggregate Swiss results (`results/metrics/ch_*.csv`), plus the offer-to-security match table
(`results/ch/offer_matches.csv`: names, ISINs and match method, no Datastream values). The Swiss firm-year panel and
the Swiss per-firm model scores are not committed: whether the licence allows sharing them is pending confirmation
from CEDIF. To reproduce stages 04 and 06, obtain the same fields from LSEG Datastream (e.g. via your university's
data centre) and save the file under the name above (Req. 4.25).

## Other inputs
Small public reference files (takeover.ch offers, SIX issuers, SER delistings, World Bank, FRED) are committed in
`data/external/`; see `data/external/SOURCES.md`.
