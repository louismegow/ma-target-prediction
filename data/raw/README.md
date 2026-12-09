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
| `licensed/ch_datastream_2026-12-09.xlsx` | LSEG Datastream (Worldscope), obtained 9 Dec 2026 via CEDIF (UNIL) | 716 Swiss-market equities (246 active, 470 dead), Worldscope fields WC05350, WC02999, WC07230, WC01001, WC01551, WC01250, WC02001, WC02201, WC03101, WC03351, WC03255, WC03501, WC04860, WC04601, WC01201, WC02501, WC04551, WC07210 (FY2010–2025) and monthly MV (2010–2026). Structure: `docs/datastream_export.md`. |

**Licence: the raw data is not redistributed.** The repo contains the code that reads this file (stage 04) and only
derived outputs the licence allows (model scores, labels, aggregate statistics). To reproduce stage 04, obtain the
same fields from LSEG Datastream (e.g. via your university's data centre) and save the file under the name above
(Req. 4.25).

## Other inputs
Small public reference files (takeover.ch offers, SIX issuers, SER delistings, World Bank, FRED) are committed in
`data/external/`; see `data/external/SOURCES.md`.
