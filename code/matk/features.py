"""Firm-year features: accounting ratios, Palepu mismatch, past events, EDGAR footprint.

Accounting values come from the 10-K filed at F (first-reported, same accession). Everything else uses filings
and events dated strictly before F.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd

from . import config, labels

DAY = pd.Timedelta(days=1)
SIC_DIVISIONS = [("A", 1, 9), ("B", 10, 14), ("C", 15, 17), ("D", 20, 39), ("E", 40, 49), ("F", 50, 51),
                 ("G", 52, 59), ("I", 70, 89), ("J", 91, 99)]  # H (finance, 60-67) is not in the sample


def _first(v, tags):
    """First non-missing value across tags, in order."""
    cols = [t for t in tags if t in v]
    return v[cols].bfill(axis=1).iloc[:, 0] if cols else pd.Series(np.nan, index=v.index)


def _chain(v, name):
    return _first(v, config.TAGS[name][1])


def accounting(values):
    """One row per 10-K (cik, accession) with the accounting variables (config.TAGS)."""
    tags = {t for _, chain in config.TAGS.values() for t in chain}
    need = tags | {t + "_prev" for t in tags}
    v = values.reindex(columns=values.columns.union(sorted(need)))  # a tag nobody reported -> all NaN
    out = v[["cik", "accession"]].copy()
    out["assets"] = _chain(v, "assets")
    out["assets_prev"] = _first(v, [t + "_prev" for t in config.TAGS["assets"][1]])
    rev = config.TAGS["revenue"][1]
    out["revenue"] = v[[t for t in rev if t in v]].max(axis=1)  # max: a subset tag never wins over the total
    out["revenue_prev"] = v[[t + "_prev" for t in rev if t + "_prev" in v]].max(axis=1)
    out["net_income"] = _chain(v, "net_income")
    out["op_income"] = _chain(v, "op_income")
    out["op_income_is_pretax"] = (v["OperatingIncomeLoss"].isna() & out["op_income"].notna()).astype(int)
    out["cash"] = _chain(v, "cash")
    out["st_inv"] = v[config.TAGS["st_inv"][1]].sum(axis=1, min_count=1).fillna(0)
    out["equity"] = _chain(v, "equity")
    equity_nci = _first(v, ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
                            "StockholdersEquity"])
    out["liabilities"] = v["Liabilities"].fillna(v["LiabilitiesAndStockholdersEquity"] - equity_nci)
    out["assets_cur"] = v["AssetsCurrent"]
    out["liab_cur"] = v["LiabilitiesCurrent"]

    # long-term debt: one total tag, else noncurrent + current, else the notes tags Twitter uses
    split = v["LongTermDebtNoncurrent"] + v["LongTermDebtCurrent"].fillna(0)
    notes = v[["ConvertibleLongTermNotesPayable", "SeniorLongTermNotes"]].sum(axis=1, min_count=1)
    lt = v["LongTermDebt"].fillna(split).fillna(v["LongTermDebtAndCapitalLeaseObligations"]).fillna(notes)
    out["debt_missing"] = lt.isna().astype(int)
    out["debt"] = lt + v["ShortTermBorrowings"].fillna(0)

    out["capex"] = _chain(v, "capex")
    rnd = _chain(v, "rnd")
    out["rnd_missing"] = rnd.isna().astype(int)
    out["rnd"] = rnd.fillna(0)
    out["cfo"] = _chain(v, "cfo")
    out["ppe"] = _chain(v, "ppe")
    out["dividends"] = _chain(v, "dividends").fillna(0)
    return out


def ratios(fy):
    """Ratios on firm-years (needs the accounting columns, public_float, F, first_filing_date)."""
    a = fy["assets"].where(fy["assets"] > 0)
    f = pd.DataFrame(index=fy.index)
    f["log_assets"] = np.log(a)
    f["log_float"] = np.log(fy["public_float"].where(fy["public_float"] > 0))
    f["roa"] = fy["net_income"] / a
    f["sales_growth"] = fy["revenue"] / fy["revenue_prev"].where(fy["revenue_prev"] > 0) - 1
    f["liquidity"] = (fy["cash"] + fy["st_inv"]) / a
    f["leverage"] = fy["liabilities"] / a
    f["debt_assets"] = fy["debt"] / a
    f["float_to_book"] = fy["public_float"] / fy["equity"].where(fy["equity"] > 0)
    f["neg_equity"] = (fy["equity"] <= 0).astype(float).where(fy["equity"].notna())
    f["float_to_assets"] = fy["public_float"] / a
    f["fcf_assets"] = (fy["cfo"] - fy["capex"]) / a
    f["rnd_assets"] = fy["rnd"] / a
    f["capex_assets"] = fy["capex"] / a
    f["ppe_assets"] = fy["ppe"] / a
    f["div_payer"] = (fy["dividends"] > 0).astype(int)
    f["loss"] = (fy["net_income"] < 0).astype(float).where(fy["net_income"].notna())
    f["log_age"] = np.log1p((fy["F"] - pd.to_datetime(fy["first_filing_date"])).dt.days / 365.25)
    return f


def roa_3y(fy):
    """Mean ROA over this and the firm's two previous 10-Ks (those available)."""
    s = fy.sort_values(["cik", "F"])
    r = s["net_income"] / s["assets"].where(s["assets"] > 0)
    return r.groupby(s["cik"]).transform(lambda x: x.rolling(3, min_periods=1).mean()).reindex(fy.index)


def gr_mismatch(panel):
    """Palepu growth-resource mismatch with the previous cohort's medians (2012 uses its own)."""
    cols = ["sales_growth", "liquidity", "leverage"]
    med = panel.groupby("cohort")[cols].median()
    prev = med.shift(1)
    prev.loc[med.index.min()] = med.loc[med.index.min()]
    m = prev.reindex(panel["cohort"]).set_index(panel.index)
    g, l, lev = (panel[c] > m[c] for c in cols)
    lo_g, lo_l, lo_lev = (panel[c] < m[c] for c in cols)
    out = ((g & lo_l & lev) | (lo_g & l & lo_lev)).astype(float)
    return out.where(panel[cols].notna().all(axis=1))


def _count_before(dates_by_key, keys, ends, days):
    """For each (key, end): number of dates of that key in [end - days, end)."""
    out = np.zeros(len(keys), dtype=float)
    for k, idx in pd.Series(range(len(keys))).groupby(np.asarray(keys)).groups.items():
        d = dates_by_key.get(k)
        if d is None:
            continue
        e = ends.iloc[idx].to_numpy(dtype="datetime64[ns]")
        out[idx] = np.searchsorted(d, e, side="left") - np.searchsorted(d, e - np.timedelta64(days, "D"), side="left")
    return out


def _sorted_dates(df, key, col):
    return {k: np.sort(g[col].to_numpy(dtype="datetime64[ns]")) for k, g in df.groupby(key)}


def bid_rates(panel, all_fy, clusters, days=365):
    """Industry (SIC2) and market rates of deal clusters at other firms in the 12 months before F.

    Numerator: deal clusters (before the S-4 and completion checks, which look ahead) with a first document in
    [F - 365 d, F). Denominator: 10-Ks filed in the same window. Both exclude the firm itself and financials.
    Counts of clusters and 10-Ks stand in for distinct firms (a firm rarely has two of either in a year).
    """
    fy = all_fy[all_fy["nonfin"]].assign(sic2=lambda d: (d["sic"] // 100).astype(int), key="all")
    cl = clusters[clusters["cik"].isin(fy["cik"])].merge(fy[["cik", "sic2"]].drop_duplicates("cik"), on="cik")
    cl = cl.assign(key="all")
    p = panel.assign(sic2=(panel["sic"] // 100).astype(int))
    F = p["F"].reset_index(drop=True)

    def own(df, col):  # the firm's own items in the window, to subtract
        m = p[["fy_id", "cik", "F"]].merge(df[["cik", col]].rename(columns={col: "d"}), on="cik")
        m = m[(m["d"] < m["F"]) & (m["d"] >= m["F"] - pd.Timedelta(days=days))]
        return p["fy_id"].map(m.groupby("fy_id").size()).fillna(0).to_numpy()

    own_cl, own_fy = own(cl, "first_doc_date"), own(fy, "F")
    out = pd.DataFrame(index=p.index)
    for name, key in (("ind_bid_rate_12m", "sic2"), ("mkt_bid_rate_12m", "key")):
        keys = p[key].to_numpy() if key == "sic2" else np.array(["all"] * len(p))
        num = _count_before(_sorted_dates(cl, key, "first_doc_date"), keys, F, days) - own_cl
        den = _count_before(_sorted_dates(fy, key, "F"), keys, F, days) - own_fy
        out[name] = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    return out


def footprint(panel, filings, events):
    """EDGAR footprint and past events, all strictly before F."""
    f = labels.add_side_flags(filings)
    form = f["form"]
    kinds = {
        "block_13g_12m": (form.isin(config.BLOCK_13G) & f["subject_or_self"], 365),
        "activist_13d_12m": (form.isin(config.ACTIVIST_13D) & f["subject_or_self"], 365),
        "proxy_fight_24m": (form.eq("DFAN14A"), 730),
        "exec_turnover_12m": ((form == "8-K") & labels._has_item(f["items"], "5.02"), 365),
        "late_filer_24m": (form.eq("NT 10-K"), 730),
    }
    p = panel[["fy_id", "cik", "F"]]
    out = pd.DataFrame(index=panel.index)
    for name, (mask, days) in kinds.items():
        m = p.merge(f.loc[mask, ["cik", "filing_date"]], on="cik")
        m = m[(m["filing_date"] < m["F"]) & (m["filing_date"] >= m["F"] - pd.Timedelta(days=days))]
        out[name] = panel["fy_id"].map(m.groupby("fy_id").size()).fillna(0).to_numpy()
    out["block_13g_12m"] = np.log1p(out["block_13g_12m"])
    for c in ("proxy_fight_24m", "late_filer_24m"):
        out[c] = (out[c] > 0).astype(int)

    ev = events.loc[events["is_event"], ["cik", "ann_date", "resolution_date"]]
    m = p.merge(ev, on="cik")
    m = m[(m["ann_date"] < m["F"]) & (m["ann_date"] >= m["F"] - pd.Timedelta(days=3 * 365))
          & (m["resolution_date"] < m["F"])]
    out["prior_bid_3y"] = panel["fy_id"].isin(m["fy_id"]).astype(int).to_numpy()
    return out


def sic_divisions(sic):
    sic2 = sic // 100
    return pd.DataFrame({f"sic_div_{d}": sic2.between(lo, hi).fillna(False).astype(int) for d, lo, hi in SIC_DIVISIONS})


def build_features(panel, all_fy, values, filings, events, meta):
    """Panel rows with labels and every model feature. all_fy: every kept 10-K (for ROA history and rates)."""
    acc = accounting(values)
    m = meta.set_index("cik")
    fy = all_fy.drop(columns=["assets"], errors="ignore").merge(acc, on=["cik", "accession"], how="left")
    fy["first_filing_date"] = fy["cik"].map(m["first_filing_date"])
    fy["roa_3y"] = roa_3y(fy)
    fy["sic"] = fy["cik"].map(m["sic"])
    nonfin = fy["sic"].notna() & ~fy["sic"].between(6000, 6999) & fy["sic"].ne(9995)
    fy["nonfin"] = nonfin.fillna(False)

    keep = ["fy_id", "cik", "accession", "F", "E", "cohort", "fyear", "sic", "public_float", "float_flagged",
            "y_bid", "y_completed", "n_events"]
    acc_cols = [c for c in acc.columns if c not in ("cik", "accession", "assets")]
    p = panel[keep + ["assets"]].merge(fy[["fy_id", "roa_3y", "first_filing_date"] + acc_cols], on="fy_id", how="left")
    p = pd.concat([p, ratios(p)], axis=1)
    p["gr_mismatch"] = gr_mismatch(p)
    p = pd.concat([p.reset_index(drop=True), bid_rates(p, fy, events).reset_index(drop=True),
                   footprint(p, filings, events).reset_index(drop=True),
                   sic_divisions(p["sic"]).reset_index(drop=True)], axis=1)
    return p


def coverage_table(p, cols):
    """Share non-missing per feature and cohort (appendix table)."""
    return p.groupby("cohort")[cols].agg(lambda s: s.notna().mean()).T.round(3)


def transfer_features(df):
    """[T] features for the Swiss panel (US→Swiss transfer).

    The US side does not call this function: its [T] columns come from ratios() above, which uses the
    same formulas (missing R&D and dividends count as 0 on both sides).

    Expects: assets_usd (USD units), assets, liabilities, equity, revenue, revenue_prev, net_income,
    cash_sti (cash + short-term investments), rnd, capex, cfo, ppe, dividends.
    """
    a = df["assets"].where(df["assets"] > 0)
    f = pd.DataFrame(index=df.index)
    f["log_assets"] = np.log(df["assets_usd"].where(df["assets_usd"] > 0))
    f["roa"] = df["net_income"] / a
    f["sales_growth"] = df["revenue"] / df["revenue_prev"].where(df["revenue_prev"] > 0) - 1
    f["liquidity"] = df["cash_sti"] / a
    f["leverage"] = df["liabilities"] / a
    f["loss"] = (df["net_income"] < 0).astype(float).where(df["net_income"].notna())
    f["neg_equity"] = (df["equity"] <= 0).astype(float).where(df["equity"].notna())
    f["rnd_assets"] = df["rnd"].fillna(0) / a
    f["capex_assets"] = df["capex"] / a
    f["fcf_assets"] = (df["cfo"] - df["capex"]) / a
    f["ppe_assets"] = df["ppe"] / a
    f["div_payer"] = (df["dividends"].fillna(0) > 0).astype(int)
    return f[config.FEATURES_T]
