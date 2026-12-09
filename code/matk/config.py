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
