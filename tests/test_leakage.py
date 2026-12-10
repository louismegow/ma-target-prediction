"""Leakage audit on the real panel: recompute every date-based feature for 300 random firm-years with a plain
loop over filings and events dated strictly before F, and compare. Skipped without the processed data.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd
import pytest

from matk import config, labels

need = [config.PROC / f for f in ("us_panel.parquet", "us_events.parquet", "sec_filings_selected.parquet",
                                  "sec_company_meta.parquet")]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in need), reason="processed data not available")


@pytest.fixture(scope="module")
def data():
    panel = pd.read_parquet(config.PROC / "us_panel.parquet")
    events = pd.read_parquet(config.PROC / "us_events.parquet")
    fil = labels.add_side_flags(pd.read_parquet(config.PROC / "sec_filings_selected.parquet"))
    sample = panel.sample(300, random_state=config.SEED)
    return sample, events, fil


def window(dates, F, days):
    return (dates < F) & (dates >= F - pd.Timedelta(days=days))


def test_footprint_and_past_events(data):
    sample, events, fil = data
    ev = events[events["is_event"]]
    for _, r in sample.iterrows():
        f = fil[fil["cik"] == r["cik"]]
        w12, w24 = window(f["filing_date"], r["F"], 365), window(f["filing_date"], r["F"], 730)
        assert r["activist_13d_12m"] == (w12 & f["form"].isin(config.ACTIVIST_13D) & f["subject_or_self"]).sum()
        assert np.isclose(r["block_13g_12m"],
                          np.log1p((w12 & f["form"].isin(config.BLOCK_13G) & f["subject_or_self"]).sum()))
        assert r["proxy_fight_24m"] == int((w24 & (f["form"] == "DFAN14A")).any())
        assert r["late_filer_24m"] == int((w24 & (f["form"] == "NT 10-K")).any())
        k502 = (f["form"] == "8-K") & f["items"].str.split(",").apply(lambda x: "5.02" in x)
        assert r["exec_turnover_12m"] == (w12 & k502).sum()
        e = ev[ev["cik"] == r["cik"]]
        prior = window(e["ann_date"], r["F"], 3 * 365) & (e["resolution_date"] < r["F"])
        assert r["prior_bid_3y"] == int(prior.any())


def test_bid_rates_recomputed_from_items_strictly_before_F(data):
    sample, events, _ = data
    from matk import panel as panel_mod
    meta = pd.read_parquet(config.PROC / "sec_company_meta.parquet").set_index("cik")
    fy, _ = panel_mod.build_firm_years(pd.read_parquet(config.PROC / "sec_10k_values.parquet"))

    def nonfin(cik):
        s = cik.map(meta["sic"])
        return (s.notna() & ~s.between(6000, 6999) & s.ne(9995)).fillna(False)

    cl = events[nonfin(events["cik"]).to_numpy()].assign(sic2=lambda d: d["cik"].map(meta["sic"]) // 100)
    fy = fy[nonfin(fy["cik"]).to_numpy()].assign(sic2=lambda d: d["cik"].map(meta["sic"]) // 100)
    for _, r in sample.head(60).iterrows():
        sic2 = meta.loc[r["cik"], "sic"] // 100
        for name, c_mask, f_mask in (("mkt_bid_rate_12m", True, True),
                                     ("ind_bid_rate_12m", cl["sic2"] == sic2, fy["sic2"] == sic2)):
            num = (c_mask & window(cl["first_doc_date"], r["F"], 365) & (cl["cik"] != r["cik"])).sum()
            den = (f_mask & window(fy["F"], r["F"], 365) & (fy["cik"] != r["cik"])).sum()
            expected = num / den if den > 0 else np.nan
            assert np.isclose(r[name], expected, equal_nan=True), (name, r["fy_id"])
