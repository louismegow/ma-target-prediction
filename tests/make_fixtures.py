"""Cut five firms' SEC submissions down to the rows the label rules use -> tests/fixtures/<name>.json.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
Run once from the repo root with the raw SEC files on disk: python tests/make_fixtures.py
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "code"))
from matk import config, io_sec  # noqa: E402

FIRMS = {"array": (1100412, None), "twitter": (1418091, None), "pioneer": (1038357, None),
         "exxon": (34088, ("2023-01-01", "2024-12-31")), "pfizer": (78003, None)}
FORMS = (config.TENDER_DOCS | config.TENDER_COMM | config.SELF_TENDER | config.GOING_PRIVATE | config.MERGER_PROXY
         | config.DATE_HINTS | config.OWN_S4 | config.DEREG | {"10-K", "8-K"})

if __name__ == "__main__":
    raw = io_sec.SecRaw()
    out = pathlib.Path(__file__).parent / "fixtures"
    out.mkdir(exist_ok=True)
    for name, (cik, period) in FIRMS.items():
        _, fil = raw.submissions(cik)
        f = io_sec.select_filings(cik, fil)
        f = f[f["form"].isin(FORMS)]
        f = f[(f["form"] != "8-K") | f["items"].str.split(",").apply(lambda x: bool({"1.01", "5.01"} & set(x)))]
        if period:
            f = f[f["filing_date"].between(*period)]
        f.sort_values("filing_date").to_json(out / f"{name}.json", orient="records", indent=0)
        print(name, len(f), "rows")
