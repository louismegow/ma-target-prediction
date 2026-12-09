"""US firm-year index, universe filters and the sample waterfall (coding-plan §4.6, §5.4, §5.6).

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd

from . import config, labels


def build_firm_years(tenk):
    """One row per original 10-K. Catch-up filings (< 180 days before the firm's next 10-K) are dropped.

    tenk needs cik, accession, filing_date, report_date. Returns (firm_years, number of catch-up rows dropped).
    """
    t = tenk[["cik", "accession", "filing_date", "report_date"]].sort_values(["cik", "filing_date"])
    gap = t.groupby("cik")["filing_date"].shift(-1) - t["filing_date"]
    keep = ~(gap.dt.days < 180)
    fy = t[keep].rename(columns={"filing_date": "F", "report_date": "E"}).reset_index(drop=True)
    fy.insert(0, "fy_id", fy["cik"].astype(str) + ":" + fy["accession"])  # combined 10-Ks share an accession
    fy["F_next"] = fy.groupby("cik")["F"].shift(-1)
    fy["cohort"] = fy["F"].dt.year
    fy["fyear"] = np.where(fy["E"].dt.month >= 6, fy["E"].dt.year, fy["E"].dt.year - 1)
    return fy, int((~keep).sum())


def clean_public_float(fy):
    """Set implausible public float values to NaN and flag them (§5.4)."""
    fy = fy.sort_values(["cik", "F"]).copy()
    pf, assets = fy["public_float"], fy["assets"]
    ratio = pf / assets
    prev_pf = fy.groupby("cik")["public_float"].shift()
    prev_assets = fy.groupby("cik")["assets"].shift()
    jump = (pf / prev_pf).pipe(lambda r: (r > 500) | (r < 1 / 500))
    assets_stable = (assets / prev_assets).between(1 / 5, 5)
    bad = pf.notna() & ((pf <= 0) | (ratio > 1000) | (ratio < 1e-4) | (jump & assets_stable))
    fy["float_flagged"] = bad
    fy.loc[bad, "public_float"] = np.nan
    return fy


def build_panel(values, meta, events, snapshot_date):
    """Firm-years with labels after the universe filters. Returns (panel, waterfall, unassigned event ids)."""
    fy, n_catch_up = build_firm_years(values)
    v = values.assign(assets=values["Assets"].fillna(values["LiabilitiesAndStockholdersEquity"]))
    fy = fy.merge(v[["cik", "accession", "assets", "public_float"]], on=["cik", "accession"], how="left")
    fy = clean_public_float(fy)
    m = meta.set_index("cik")
    fy["entity_type"] = fy["cik"].map(m["entity_type"])
    fy["sic"] = fy["cik"].map(m["sic"])

    # labels use every kept 10-K, so a filtered-out report never passes its event to an earlier one
    fy, unassigned = labels.assign_labels(fy, events, snapshot_date)

    sic = fy["sic"]
    steps = [
        ("operating entity", fy["entity_type"] == "operating"),
        ("SIC code present", sic.notna()),
        ("not financial (SIC 6000-6999)", ~sic.between(6000, 6999).fillna(False)),
        ("not a shell (SIC 9995)", ~sic.eq(9995).fillna(False)),
        ("not a SPAC shell (trust account)", ~(fy["F"] <= fy["cik"].map(labels.spac_shell_until(meta, 150))).fillna(False)),
        ("XBRL assets > 0", fy["assets"] > 0),
        (f"public float >= USD {config.MIN_FLOAT_USD / 1e6:.0f}m", fy["public_float"] >= config.MIN_FLOAT_USD),
        ("not in play", ~fy["in_play"]),
        ("not after completion", ~fy["post_completion"]),
        ("window observable", fy["observable"]),
        (f"cohorts {config.FIRST_COHORT}-{config.LAST_COHORT}", fy["cohort"].between(config.FIRST_COHORT,
                                                                                    config.LAST_COHORT)),
    ]
    rows = [("original 10-Ks", len(fy) + n_catch_up, np.nan, np.nan),
            ("catch-up 10-Ks removed", len(fy), fy["cik"].nunique(), fy["y_bid"].sum())]
    keep = pd.Series(True, index=fy.index)
    for name, mask in steps:
        keep &= mask.fillna(False).astype(bool)
        cur = fy[keep]
        rows.append((name, len(cur), cur["cik"].nunique(), cur["y_bid"].sum()))
    wf = pd.DataFrame(rows, columns=["step", "firm_years", "firms", "events_assigned"])
    wf["firm_years_removed"] = (-wf["firm_years"].diff()).fillna(0).astype(int)
    return fy[keep].reset_index(drop=True), wf, unassigned


def rate_table(panel):
    t = panel.groupby("cohort").agg(firm_years=("y_bid", "size"), events=("y_bid", "sum"))
    t["rate_pct"] = (100 * t["events"] / t["firm_years"]).round(2)
    t["flag"] = np.where(t["rate_pct"].between(1.5, 8), "", "OUTSIDE 1.5-8%")
    return t
