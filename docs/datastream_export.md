# Swiss Datastream export: structure

File: `data/raw/licensed/ch_datastream_2026-12-09.xlsx` (1.7 MB). **Licensed LSEG data: never commit it or any copy of its
raw values.** It was inspected on 9 Dec 2026 (Claude, planning chat); the facts below come from that inspection.

## Sheets
20 sheets: `Navigator Export` plus one sheet per datatype:
`WC05350, WC02999, WC07230, WC01001, WC01551, WC01250, WC02001, WC02201, WC03101, WC03351, WC03255, WC03501,
WC04860, WC04601, WC01201, WC02501, WC04551, WC07210, MV`.

Every sheet has **716 rows in the same order** (one per security), so rows align across sheets. Still join on the
Datastream code rather than on position, and assert the alignment in code.

### `Navigator Export` (security list, 716 × 22)
Columns: `Name, Symbol, RIC, Start Date, Hist., Category, Exchange, Market, Currency, Sector, Full Name, Activity,
#NAME? (unnamed formula-error column, duplicates Symbol; ignore), ISIN CODE, DATASTREAM CODE, BASE OR ST DATE,
TRBC INDUSTRY NAME, TRBC INDUSTRY CODE, SIC CODE 1, ISO CODE -DOMICILE, QTE DELIST DATE, DEAD DATE`.
- `Activity`: 246 Active, 470 Dead (delisted firms are included, so there is no survivorship bias from the source).
- `Exchange`: Six Swiss 528, Deutsche Boerse AG 90, Berne 42, Geneva 9, Berlin 8, others.
- `Market` = Switzerland for all; `Category` = Equities for all.
- `ISIN CODE` present for 633 rows (no duplicates). 442 rows are Six Swiss with a CH ISIN.
- `ISO CODE -DOMICILE` is missing for 415 rows (do not rely on it; use the ISIN prefix and the exchange).
- `Symbol` (e.g. `S:ROP`, `D:4WM`) is the key used inside the datatype sheets.

### Annual Worldscope sheets (`WCxxxxx`)
Layout: column A = series label (e.g. `ZWAHLEN ET MAYR SA - TOTAL ASSETS`) or `#ERROR`; `Code` (e.g.
`S:ZWM(WC02999)~SF`, where the suffix after `~` is the currency); `CURRENCY` (e.g. `SF` = CHF; absent in WC05350);
then one column per **fiscal year 2010 … 2025** (integer headers).
- `WC05350` holds fiscal period end dates (datetimes).
- `WC07230` (total assets) and `WC07210` (market cap) are in **USD**. The others are in local currency (mostly `SF`),
  in thousands as delivered by Worldscope (check the scale against a known annual report before use).
- Error rows: column A = `#ERROR`, Code = NaN, and the 2010 cell holds the message, e.g.
  `$$ER: E100,NO WORLDSCOPE DATA FOR THIS CODE` or `$$ER: 4540,NO DATA VALUES FOUND`. Treat as missing.
  Error rows have no Code, so map them back to the security **by row position** (same order as Navigator Export).

Coverage (firms with ≥1 value 2010–2025 / firm-year values):
| Field | Meaning | Firms | Firm-years |
|---|---|---|---|
| WC02999 | Total assets | 334 | 4152 |
| WC01001 | Net sales or revenues | 334 | 4156 |
| WC01551 | Net income before extra/pfd divs | 334 | 4156 |
| WC03351 | Total liabilities | 334 | 4152 |
| WC02001 | Cash & short-term investments | 295 | 3605 |
| WC04601 | Capital expenditures | 326 | 3917 |
| WC02501 | PP&E net | 330 | 3987 |
| WC01201 | R&D | **144** | 1592 |
| WC07210 | Market cap (USD) | 328 | 3763 |

Also present (not counted above): WC07230 total assets USD, WC01250 operating income, WC02201 current assets,
WC03101 current liabilities, WC03255 total debt, WC03501 common equity, WC04860 CFO, WC04551 cash dividends paid.

Note: WC02001 here is **cash & short-term investments**. For the transfer features (coding-plan §7.5), check whether
"cash only" is needed for comparability with the US `liquidity_T`, or redefine both sides consistently and document it.

### `MV` (monthly market value, 716 × 206)
Columns: label, `Code`, `CURRENCY` (SF, E, …), then **monthly dates 2010-01-01 … 2026-11-01**. The label carries the
dead/delist date, e.g. `ZWAHLEN &.MAYR DEAD - DELIST.29/06/26 - MARKET VALUE`. Values in millions of local currency
(verify).

## Loader plan (stage 04, `matk/swiss.py`)
1. Read `Navigator Export`. Keep `Exchange == "Six Swiss"` and an ISIN starting with `CH` (or `LI` if justified).
   Drop financials (TRBC/SIC: banks, insurers, investment companies, real estate). Keep dead firms.
2. For each WC sheet: attach the Navigator row by position, assert that the code prefix matches `Symbol`, melt the year
   columns to long `(symbol, fyear, field, value, currency)`, and coerce `$$ER` to NaN.
3. Pivot to one row per `(isin, fyear)`. Add `fy_end` from WC05350 and `F_ch = fy_end + 4 months` (coding-plan §6.4).
4. Build the [T] features with `features.transfer_features()` (same function as the US side).
5. Labels: match `swiss_offers.csv` targets to ISINs (name fuzzy match + manual check of ~72), then apply the window
   `(F_ch, F_ch + 365 d]` and the in-play rule.
6. Commit only the code and the outputs allowed by the licence (scores/labels/aggregates). Never commit the panel itself.
