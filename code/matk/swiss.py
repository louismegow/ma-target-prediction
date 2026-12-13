"""Swiss takeover offers: loading and pre-use checks (coding-plan §6.1).

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import difflib
import re
import unicodedata

import numpy as np
import pandas as pd

from . import config

LEGAL = r"\b(ag|sa|s\.a\.|ltd|n\.v\.|plc|inc|se|holding|holdings|group|gruppe|ltd\.|corp|co|the)\b"
FINANCIAL = (r"invest|beteiligung|capital|fund|fonds|private equity|sicav|immobil|real estate|estates|propert"
             r"|bank|banque|versicherung|assurance|insurance|finanz|finance|leasing")
FOREIGN_FORM = r"\b(?:n\.v\.|plc|inc\.?|s\.p\.a\.|corp\.?|b\.v\.|ltd\.?|limited)\s*$"


def norm(name):
    s = re.sub(r"[,()/.\-]", " ", str(name).lower())
    s = re.sub(LEGAL.replace(r"\.", ""), " ", s)
    return " ".join(s.split())


def load_offers():
    s = pd.read_csv(config.EXT / "swiss_offers.csv")
    for c in ("pre_announcement_date", "prospectus_date", "first_decision_date", "announcement_date"):
        s[c] = pd.to_datetime(s[c], errors="coerce")
    return s


def load_six_issuers(name="six_equity_issuers_2026-12-07.csv"):
    return pd.read_csv(config.EXT / name, sep=";", encoding="latin-1")  # SIX publishes it in Latin-1


def check_offers(offers, six_issuers):
    """Add review flags; nothing is dropped here. Returns the flagged offers."""
    s = offers.copy()
    # (i) buybacks: the company is its own offeror, or the code says buy-back (bb)
    s["flag_self_offer"] = s["target"].map(norm) == s["offeror"].map(norm)
    s["flag_buyback_code"] = s["codes"].str.split().apply(lambda c: "bb" in c)
    # (ii) financial or investment companies by name; foreign legal form or a non-primary SIX listing
    s["flag_financial_name"] = s["target"].str.lower().str.contains(FINANCIAL, regex=True)
    six = six_issuers.assign(key=six_issuers["Company"].map(norm))
    secondary = set(six.loc[(six["Primary listing"].astype(str).str.upper() != "TRUE") | (six["Country"] != "CH"), "key"])
    s["flag_foreign_or_secondary"] = (s["target"].str.lower().str.contains(FOREIGN_FORM, regex=True)
                                      | s["target"].map(norm).isin(secondary))
    # (iii) announcement date = earliest of pre-announcement and prospectus
    earliest = s[["pre_announcement_date", "prospectus_date"]].min(axis=1)
    s["flag_ann_date"] = s["announcement_date"].isna() | (s["announcement_date"] != earliest)
    return s


def unmatched_delistings(ser, offers, cutoff=0.8):
    """Swiss SER delistings with no takeover.ch target of a similar name: candidates for statutory mergers."""
    targets = [norm(t) for t in offers["target"]]
    d = ser[ser["isin"].str.startswith("CH")].copy()
    d["best_match"] = d["issuer"].map(lambda n: (difflib.get_close_matches(norm(n), targets, 1, cutoff) or [""])[0])
    d["contained"] = d["issuer"].map(norm).map(lambda n: any(n and (n in t or t in n) for t in targets if t))
    return d[(d["best_match"] == "") & ~d["contained"]].drop(columns=["best_match", "contained"])


# ---------------------------------------------------------------- Path A: Datastream panel (stage 04)

FIELDS = {"WC05350": "fy_end", "WC02999": "assets", "WC07230": "assets_usd", "WC01001": "revenue",
          "WC01551": "net_income", "WC01250": "op_income", "WC02001": "cash_sti", "WC02201": "assets_cur",
          "WC03101": "liab_cur", "WC03351": "liabilities", "WC03255": "debt", "WC03501": "equity",
          "WC04860": "cfo", "WC04601": "capex", "WC01201": "rnd", "WC02501": "ppe", "WC04551": "dividends",
          "WC07210": "mcap_usd"}
THOUSANDS = [c for c in FIELDS.values() if c != "fy_end"]  # Worldscope delivers amounts in thousands
FIN_SIC2 = range(60, 68)


def load_securities(path=None):
    """The `Navigator Export` sheet: one row per security, in the same order as every datatype sheet."""
    nav = pd.read_excel(path or config.CH_DATASTREAM, sheet_name="Navigator Export")
    nav = nav.rename(columns={"ISIN CODE": "isin", "Full Name": "full_name", "Symbol": "symbol", "Name": "name",
                              "TRBC INDUSTRY NAME": "trbc_name", "TRBC INDUSTRY CODE": "trbc_code",
                              "SIC CODE 1": "sic", "Exchange": "exchange", "Activity": "activity",
                              "DEAD DATE": "dead_date"})
    return nav[["symbol", "name", "full_name", "isin", "exchange", "activity", "trbc_code", "trbc_name", "sic",
                "dead_date"]].reset_index(names="row")


def load_values(nav, path=None):
    """All annual WC sheets as one long frame (row, fyear) -> one column per field (amounts in units)."""
    sheets = pd.read_excel(path or config.CH_DATASTREAM, sheet_name=list(FIELDS))
    out = []
    for sheet, col in FIELDS.items():
        w = sheets[sheet]
        assert len(w) == len(nav), sheet
        code = w["Code"].astype(str).str.split("(").str[0]
        ok = w["Code"].notna()
        assert (code[ok] == nav["symbol"].astype(str)[ok]).all(), f"{sheet} rows out of order"
        years = [c for c in w.columns if isinstance(c, int)]
        long = w[years].assign(row=nav["row"]).melt(id_vars="row", var_name="fyear", value_name=col)
        if col == "fy_end":
            long[col] = pd.to_datetime(long[col], errors="coerce")
        else:
            long[col] = pd.to_numeric(long[col], errors="coerce") * 1000  # "$$ER" strings -> NaN
        out.append(long.set_index(["row", "fyear"]))
    return pd.concat(out, axis=1).reset_index()


def is_financial(nav):
    """Banks, insurers, investment companies, funds and real estate (TRBC 55/60; SIC 60-67 if TRBC missing)."""
    trbc = nav["trbc_code"].astype("string").str[:2]
    sic2 = pd.to_numeric(nav["sic"], errors="coerce") // 100
    by_code = trbc.isin(["55", "60"]).fillna(False) | (trbc.isna() & sic2.isin(FIN_SIC2))
    by_name = trbc.isna() & sic2.isna() & nav["full_name"].str.lower().str.contains(FINANCIAL, regex=True)
    return (by_code | by_name).to_numpy()


def primary_swiss(nav):
    """SIX line with a CH ISIN, plus config.CH_PRIMARY_OVERRIDE (SIX-listed firms exported only via another venue)."""
    six = (nav["exchange"] == "Six Swiss") & nav["isin"].astype(str).str.startswith("CH")
    return (six | nav["isin"].isin(config.CH_PRIMARY_OVERRIDE)).to_numpy()


def ds_norm(name):
    """norm() plus Datastream's share-class and quote suffixes ('R', 'B', N, (Frankfurt), ...)."""
    s = unicodedata.normalize("NFKD", str(name).lower()).encode("ascii", "ignore").decode()
    s = re.sub(r"\((?:non-nasdaq otc|frankfurt|berlin)\)|'", " ", s)
    s = norm(s)
    return re.sub(r"(?:\s+(?:[a-z]|ps|par))+$", "", s)


def match_offers(offers, nav, ser, cutoff=0.85, aliases=None):
    """Match takeover.ch targets to Datastream securities (every CH ISIN, any exchange, financials included).

    Routes, in order: hand alias (renamed companies), exact normalised name, SER delisting issuer -> ISIN, fuzzy
    name. `in_universe` says whether the matched security is in the Swiss panel universe (SIX line, CH ISIN, not
    financial). Every row is for manual checking (columns verdict/correct_isin/note).
    """
    aliases = aliases or {}
    cand = nav[nav["isin"].astype(str).str.startswith("CH")].copy()
    cand["six"] = cand["exchange"] == "Six Swiss"
    cand = cand.sort_values("six", ascending=False)  # the SIX line wins a name clash
    keys = {}
    for _, r in cand.iterrows():
        for n in (r["full_name"], r["name"]):
            keys.setdefault(ds_norm(n), r["row"])
    ser_ch = ser[ser["isin"].str.startswith("CH")]
    ser_keys = dict(zip(ser_ch["issuer"].map(ds_norm), ser_ch["isin"]))
    by_isin = dict(zip(cand["isin"], cand["row"]))
    rows = []
    for _, o in offers.iterrows():
        t = ds_norm(o["target"])
        hit, method, score = None, "", 0.0
        if o["nr"] in aliases:
            hit, method, score = keys[ds_norm(aliases[o["nr"]])], "hand alias (renamed)", 1.0
        elif t in keys:
            hit, method, score = keys[t], "name exact", 1.0
        else:
            m = difflib.get_close_matches(t, list(keys), 1, cutoff)
            s = difflib.get_close_matches(t, list(ser_keys), 1, cutoff)
            if s and ser_keys[s[0]] in by_isin:
                hit, method = by_isin[ser_keys[s[0]]], "SER issuer -> ISIN"
                score = difflib.SequenceMatcher(None, t, s[0]).ratio()
            elif m:
                hit, method, score = keys[m[0]], "name fuzzy", difflib.SequenceMatcher(None, t, m[0]).ratio()
            else:  # one name contains the other (e.g. "sika" vs "sika finanz")
                sub = [k for k in keys if k and t and (k.startswith(t + " ") or t.startswith(k + " "))]
                if len(sub) == 1:
                    hit, method, score = keys[sub[0]], "name prefix", 0.0
        r = cand.set_index("row").loc[[hit]].reset_index() if hit is not None else None
        fin = None if r is None else bool(is_financial(r)[0])
        rows.append({"nr": o["nr"], "target": o["target"], "announcement_date": o["announcement_date"].date(),
                     "offer_type": o["offer_type"], "method": method or "unmatched", "score": round(score, 3),
                     "row": hit, "ds_name": None if r is None else r["full_name"][0],
                     "isin": None if r is None else r["isin"][0],
                     "exchange": None if r is None else r["exchange"][0], "ds_financial": fin,
                     "in_universe": False if r is None else bool(primary_swiss(r)[0] and not fin),
                     "verdict": "", "correct_isin": "", "note": ""})
    return pd.DataFrame(rows)


def ch_firm_years(nav, values):
    """One row per firm and fiscal year with a fiscal year end; F_ch = FYE + 4 months; cohort = year of F_ch."""
    fy = values.merge(nav, on="row")
    fy = fy[fy["fy_end"].notna()].copy()
    fy["F"] = fy["fy_end"] + pd.DateOffset(months=config.CH_REPORT_LAG_MONTHS)
    fy["cohort"] = fy["F"].dt.year
    fy = fy.sort_values(["row", "fy_end"])
    prev = fy.groupby("row")[["revenue", "fy_end"]].shift(1)
    consecutive = (fy["fy_end"] - prev["fy_end"]).dt.days.between(300, 430)  # skip gaps and FYE changes
    fy["revenue_prev"] = prev["revenue"].where(consecutive)
    return fy.reset_index(drop=True)


def dedupe_share_classes(fy):
    """Securities of the same company carry identical Worldscope rows: keep one security per company."""
    sig = fy.groupby("row").apply(lambda g: tuple(g.sort_values("fyear")[["fyear", "assets", "revenue"]]
                                                   .fillna(-1).itertuples(index=False, name=None)))
    keep = sig.reset_index().drop_duplicates(0, keep="first")["row"]  # first = Datastream's own order (larger)
    return fy[fy["row"].isin(keep)], sig.size - keep.size


def build_ch_panel(nav, values, matches, offers, snapshot=config.CH_OFFERS_SNAPSHOT):
    """Firm-year panel with y_bid and the [T] features. Returns (panel, waterfall)."""
    from .features import transfer_features
    snap = pd.Timestamp(snapshot)
    fy = ch_firm_years(nav, values)
    steps = []

    def log(name, df):
        steps.append({"step": name, "firm_years": len(df), "firms": df["row"].nunique()})
        return df

    fy = log("Datastream firm-years with a fiscal year end", fy)
    fy = log("primary SIX listing, CH ISIN", fy[primary_swiss(fy)])
    fy = log("not financial or real estate", fy[~is_financial(fy)])
    fy, n_dup = dedupe_share_classes(fy)
    fy = log("one security per company", fy)
    fy = log("assets > 0", fy[fy["assets"] > 0])
    fy = log("market cap >= USD 10m", fy[fy["mcap_usd"] >= config.CH_MIN_MCAP_USD])

    # labels: offers matched (and confirmed) to a security
    m = matches[matches["in_universe"]].merge(offers[["nr", "announcement_date"]], on="nr", suffixes=("_m", ""))
    ev = m[["row", "announcement_date"]].assign(row=lambda d: d["row"].astype(int), source="takeover.ch")
    row_of = dict(zip(nav["isin"], nav["row"]))
    extra = pd.DataFrame([{"row": row_of[i], "announcement_date": pd.Timestamp(d), "source": "statutory merger"}
                          for i, (d, _) in config.CH_STATUTORY_MERGERS.items()])
    ev = pd.concat([ev, extra], ignore_index=True)
    # in play until 9 months after the announcement, or until delisting if the target is delisted within 24 months
    dead = ev["row"].map(nav.set_index("row")["dead_date"])
    ev["resolved"] = ev["announcement_date"] + pd.DateOffset(months=config.CH_RESOLUTION_MONTHS)
    gone = dead.gt(ev["announcement_date"]) & dead.le(
        ev["announcement_date"] + pd.DateOffset(months=config.CH_DEAD_RESOLUTION_MONTHS))
    ev.loc[gone, "resolved"] = np.maximum(ev.loc[gone, "resolved"], dead[gone])
    x = fy[["row", "F"]].reset_index().merge(ev, on="row")
    win = x["announcement_date"].gt(x["F"]) & x["announcement_date"].le(x["F"] + pd.Timedelta(days=365))
    in_play = x["announcement_date"].le(x["F"]) & x["resolved"].gt(x["F"])
    fy["y_bid"] = fy.index.isin(x.loc[win, "index"]).astype(int)
    # Firms stay in the sample after failed, partial or mandatory offers that left them listed (as on the US side);
    # a firm delisted before F (takeover, merger, insolvency) has no prediction date.
    fy = log("not in play at F", fy[~fy.index.isin(x.loc[in_play, "index"])])
    fy = log("listed at F", fy[~fy["dead_date"].lt(fy["F"])])
    fy = log("window observable", fy[fy["F"] + pd.Timedelta(days=365) <= snap])
    fy = log("cohorts 2012-2025", fy[fy["cohort"].between(config.FIRST_COHORT, config.LAST_COHORT)])
    wf = pd.DataFrame(steps)
    wf["events"] = None
    wf.loc[wf.index[-1], "events"] = int(fy["y_bid"].sum())
    feats = transfer_features(fy)
    panel = pd.concat([fy[["row", "isin", "full_name", "fyear", "fy_end", "F", "cohort", "y_bid"]], feats], axis=1)
    return panel.reset_index(drop=True), wf, n_dup
