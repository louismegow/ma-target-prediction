"""Project paths and parameters.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
LICENSED = RAW / "licensed"          # LSEG data, not redistributable
EXT = ROOT / "data" / "external"
INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
RUN_META = RESULTS / "run_meta"
FIGS = ROOT / "figures"
TABS = ROOT / "tables"

SEED = 20261220

# Sample design. Cohort = calendar year of the 10-K filing date.
FIRST_COHORT, LAST_COHORT = 2012, 2025
DEV_VAL_COHORTS = (2016, 2017, 2018, 2019)
TEST_COHORTS = (2021, 2022, 2023, 2024, 2025)
EMBARGO = 1
HOLDOUT_FIRM_SHARE = 0.20

# Labels
HORIZON_DAYS = 365
DOC_LAG_BUFFER_DAYS = 90
CLUSTER_GAP_DAYS = 180
ANN_LOOKBACK_DAYS = 90
COMPLETION_DAYS = 548
S4_WINDOW = (-180, 60)

# Universe
MIN_FLOAT_USD = 10e6
EXCLUDE_SIC = [(6000, 6999), (9995, 9995)]  # financials, non-operating shells

# SEC forms kept in stage 02 (coding-plan §4.2)
TENDER_DOCS = {"SC TO-T", "SC TO-T/A", "SC 14D9", "SC 14D9/A", "SC14D9C"}
TENDER_COMM = {"SC TO-C"}
SELF_TENDER = {"SC TO-I", "SC TO-I/A", "SC13E4F"}
GOING_PRIVATE = {"SC 13E3", "SC 13E3/A"}
MERGER_PROXY = {"PREM14A", "DEFM14A", "PREM14C", "DEFM14C"}
DATE_HINTS = {"425"}
OWN_S4 = {"S-4", "S-4/A"}
DEREG = {"15-12B", "15-12G", "15-15D", "15-12B/A", "15-12G/A", "15-15D/A", "25", "25/A", "25-NSE", "25-NSE/A"}
BLOCK_13G = {"SC 13G", "SC 13G/A", "SCHEDULE 13G", "SCHEDULE 13G/A"}
ACTIVIST_13D = {"SC 13D", "SCHEDULE 13D"}
FOOTPRINT = {"DFAN14A", "NT 10-K", "SC 13D/A", "SCHEDULE 13D/A"}
ANNUAL = {"10-K", "10-K/A"}
KEEP_FORMS = (TENDER_DOCS | TENDER_COMM | SELF_TENDER | GOING_PRIVATE | MERGER_PROXY | DATE_HINTS
              | OWN_S4 | DEREG | BLOCK_13G | ACTIVIST_13D | FOOTPRINT | ANNUAL)
EIGHT_K_ITEMS = {"1.01", "3.01", "5.01", "5.02"}
FILINGS_FROM = "2009-01-01"
UNIVERSE_10K_FROM = "2011-06-01"

# XBRL tag chains (coding-plan §5.2): variable -> (rule, us-gaap tags). Rules are applied in panel.py;
# stage 02 only extracts the raw tags.
TAGS = {
    "assets": ("first", ["Assets", "LiabilitiesAndStockholdersEquity"]),
    "revenue": ("max", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet",
                        "SalesRevenueServicesNet",
                        # added 10 Dec after the coverage check (most frequent tags among firm-years missing revenue)
                        "OilAndGasRevenue", "OilAndGasSalesRevenue", "ContractsRevenue",
                        "RegulatedAndUnregulatedOperatingRevenue"]),
    "net_income": ("first", ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"]),
    "op_income": ("first", ["OperatingIncomeLoss",
                            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"]),
    "cash": ("first", ["CashAndCashEquivalentsAtCarryingValue",
                       "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"]),
    "st_inv": ("sum", ["ShortTermInvestments", "MarketableSecuritiesCurrent"]),
    "equity": ("first", ["StockholdersEquity",
                         "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]),
    "liabilities": ("first", ["Liabilities"]),  # fallback: LiabilitiesAndStockholdersEquity - equity incl. NCI
    "assets_cur": ("first", ["AssetsCurrent"]),
    "liab_cur": ("first", ["LiabilitiesCurrent"]),
    "debt": ("composite", ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtCurrent",
                           "LongTermDebtAndCapitalLeaseObligations", "ConvertibleLongTermNotesPayable",
                           "SeniorLongTermNotes", "ShortTermBorrowings"]),
    "capex": ("first", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"]),
    "rnd": ("first", ["ResearchAndDevelopmentExpense",
                      "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"]),
    "cfo": ("first", ["NetCashProvidedByUsedInOperatingActivities",
                      "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]),
    "ppe": ("first", ["PropertyPlantAndEquipmentNet"]),
    "dividends": ("first", ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"]),
}
PREV_VARS = ("revenue", "assets")  # prior-year comparatives taken from the same 10-K
SMOKE_CIKS = (320193, 1418091, 1100412, 1038357, 34088, 78003)

# Label exclusions found in the hand validation (results/validation/label_validation_sample.csv).
# Partial tender offers (bid for a stake, not the company) are not events. Key: first document of the cluster.
PARTIAL_TENDERS = {
    "0001019056-13-000101": "Qualstar 2013: BKF Capital partial tender for 3m shares, withdrawn",
    "0001213900-18-008636": "MICT 2018: BNN Technology partial tender for up to 35.2%",
}
SPAC_SIC = 6770
# New-holdco reorganisations the name rule cannot see (the old CIK keeps filing). Key: first document.
HOLDCO_REORGS = {
    "0001193125-22-291158": "Linde 2022: new Irish holdco to delist from Frankfurt, no third-party bid",
}

# New-holdco deals the name rule drops that are real takeovers.
# Rule (Lou, 10 Dec 2026): a new holdco deal is a takeover if an outside party ends up with > 50% of the holdco.
# 50/50 mergers of equals stay dropped (Sonus 2017). Key: first document; value: announcement date, or None to
# keep the rule-based date. Checked against the merger proxies and press releases.
HOLDCO_TAKEOVERS = {
    "0001193125-17-187240": "2016-10-31",  # Baker Hughes: GE 62.5%
    "0001140361-22-014885": "2021-10-11",  # AspenTech: Emerson 55%
    "0001193125-24-244395": "2024-01-10",  # TechTarget: Informa 57%
    "0001047469-15-000822": "2014-06-25",  # C&J Energy: Nabors ~53%
    "0001193125-16-655849": None,          # Parkway Properties: merged into Cousins (REIT, filtered anyway)
}

# Feature sets (coding-plan §5.3). [P] Palepu-style benchmark, [T] US -> Swiss transfer (fields Datastream has).
FEATURES_P = ["log_assets", "roa", "sales_growth", "liquidity", "leverage", "gr_mismatch", "float_to_book",
              "ind_bid_rate_12m"]
# Transfer set, Path A (§7.5): the 7 base variables plus the 5 Worldscope adds. Computed for both countries
# by features.transfer_features; liquidity = cash + short-term investments on both sides (WC02001 includes them)
FEATURES_T = ["log_assets", "roa", "sales_growth", "liquidity", "leverage", "loss", "neg_equity",
              "rnd_assets", "capex_assets", "fcf_assets", "ppe_assets", "div_payer"]
FEATURES_FULL = FEATURES_P + [
    "log_float", "roa_3y", "debt_assets", "debt_missing", "neg_equity", "float_to_assets", "fcf_assets",
    "rnd_assets", "rnd_missing", "capex_assets", "ppe_assets", "div_payer", "loss", "op_income_is_pretax",
    "log_age", "mkt_bid_rate_12m", "prior_bid_3y", "block_13g_12m", "activist_13d_12m", "proxy_fight_24m",
    "exec_turnover_12m", "late_filer_24m",
    "sic_div_A", "sic_div_B", "sic_div_C", "sic_div_D", "sic_div_E", "sic_div_F", "sic_div_G", "sic_div_I",
    "sic_div_J"]
FLOAT_FEATURES = ["log_float", "float_to_book", "float_to_assets"]  # dropped in the no-float robustness run
MIN_COVERAGE = 0.80  # a [P] feature below this share of firm-years moves to the full set only (risk R3)

# Clusters the rules keep that the hand validation found are not takeovers. Key: first document.
MANUAL_NON_EVENTS = {
    "0001654954-23-013893": "Nixxy (Recruiter.com) 2023: proxy for asset sales (divisions/IP), not a takeover",
}
# Continuous ratios clipped at training-fold 1%/99% quantiles inside the pipelines (not dummies or counts)
WINSORIZE = ["log_assets", "log_float", "roa", "roa_3y", "sales_growth", "liquidity", "leverage", "debt_assets",
             "float_to_book", "float_to_assets", "fcf_assets", "rnd_assets", "capex_assets", "ppe_assets", "log_age",
             "ind_bid_rate_12m", "mkt_bid_rate_12m"]
# results/cv/selected_params.json as frozen in commit 0b57790 (10 Dec 2026), before any test cohort was scored
SELECTED_PARAMS_SHA256 = "0315a0c5a9f2afc1ce5ed7cbb2a40c5acb18cb3cc5cc321ca7a94cd1c9dad852"

# Switzerland (Path A, Datastream/Worldscope export from CEDIF; licensed, never committed)
CH_DATASTREAM = LICENSED / "ch_datastream_2026-12-09.xlsx"
CH_REPORT_LAG_MONTHS = 4       # F_ch = fiscal year end + 4 months (no publication dates in the export)
CH_OFFERS_SNAPSHOT = "2026-12-07"  # takeover.ch scrape date
CH_RESOLUTION_MONTHS = 9       # in-play: an offer counts as pending for 9 months after announcement
CH_MIN_MCAP_USD = 10e6         # analogue of the US float >= USD 10m filter
CH_NAME_ALIASES = {540: "Swiss Steel Holding AG",  # takeover.ch nr -> Datastream name (Schmolz + Bickenbach, renamed 2020)
                   468: "Aevis Victoria"}          # Genolier Swiss Medical Network, renamed Aevis (2011 offer: no label effect)
CH_PRIMARY_OVERRIDE = {"CH0012815459"}  # LifeWatch: SIX primary listing, but the export only has its Frankfurt line
# Statutory mergers of SIX companies that never reach takeover.ch (SER delisting cross-check, coding-plan §6.1).
# ISIN -> (announcement date, source). Poenina: ad hoc release of 19 Jan 2022 (merger talks with Burkhalter);
# merger approved 30/31 May 2022, delisted 30 Jun 2022.
CH_STATUTORY_MERGERS = {"CH0122527648": ("2022-01-19", "Burkhalter / Poenina ad hoc release, 19 Jan 2022")}
CH_DEAD_RESOLUTION_MONTHS = 24  # a target delisted within 24 months of the offer counts as in play until delisting
