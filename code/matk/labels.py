"""Target-side deal events from SEC filing metadata (coding-plan §4.3-4.5).

Pipeline: deal_documents -> cluster_events -> refine_announcement_date -> flag_acquirer_s4
-> add_completion -> finalize_events. build_events runs all of it on the stage-02 filings table.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import re

import numpy as np
import pandas as pd

from . import config, utils

HINT_PRIORITY = {"8K_1.01": 0, "SC TO-C": 1, "SC14D9C": 2, "425": 3}


def _has_item(items, item):
    return items.str.split(",").apply(lambda xs: item in xs)


def add_side_flags(fil):
    """Subject-side and own rows carry a file number; filer-side rows (e.g. the bidder's SC TO-T) do not."""
    fil = fil.copy()
    fil["form"] = fil["form"].astype(str)
    fil["subject_or_self"] = fil["file_number"] != ""
    fil["subject_005"] = fil["file_number"].str.startswith("005-")
    return fil


def deal_documents(fil):
    """Return (docs, hints): target-side deal documents, and dates that only refine the announcement."""
    f = add_side_flags(fil)
    kinds = {
        "tender": f["form"].isin(config.TENDER_DOCS) & f["subject_005"],
        "13e3": f["form"].isin(config.GOING_PRIVATE) & f["subject_or_self"],
        "proxy": f["form"].isin(config.MERGER_PROXY) & f["subject_or_self"],
    }
    f["kind"] = np.select(list(kinds.values()), list(kinds.keys()), "")
    docs = f.loc[f["kind"] != "", ["cik", "accession", "form", "filing_date", "kind"]]

    eight_k = f[(f["form"] == "8-K") & _has_item(f["items"], "1.01")]
    comm = f[f["form"].isin({"SC TO-C", "SC14D9C"}) & f["subject_or_self"]]
    f425 = f[f["form"].isin(config.DATE_HINTS) & f["subject_or_self"]]
    hints = pd.concat([
        # the 8-K report date is the event date (the filing can come days later)
        pd.DataFrame({"cik": eight_k["cik"], "hint_date": eight_k["report_date"].fillna(eight_k["filing_date"]),
                      "source": "8K_1.01"}),
        pd.DataFrame({"cik": comm["cik"], "hint_date": comm["filing_date"], "source": comm["form"]}),
        pd.DataFrame({"cik": f425["cik"], "hint_date": f425["filing_date"], "source": "425"}),
    ], ignore_index=True)
    return docs.reset_index(drop=True), hints


def cluster_events(docs, gap_days=config.CLUSTER_GAP_DAYS):
    """One event per run of documents with gaps <= gap_days (amendments and competing bids merge)."""
    d = docs.sort_values(["cik", "filing_date"]).copy()
    gap = d.groupby("cik")["filing_date"].diff()
    d["event_no"] = (gap.isna() | (gap.dt.days > gap_days)).groupby(d["cik"]).cumsum()
    for k in ("tender", "proxy", "13e3"):
        d[f"has_{k}"] = d["kind"] == k
    d["proxy_date"] = d["filing_date"].where(d["has_proxy"])
    ev = d.groupby(["cik", "event_no"]).agg(
        first_doc_date=("filing_date", "min"), last_doc_date=("filing_date", "max"),
        first_accession=("accession", "first"),  # rows are sorted by date
        has_tender=("has_tender", "max"), has_proxy=("has_proxy", "max"), has_13e3=("has_13e3", "max"),
        first_proxy_date=("proxy_date", "min"), n_docs=("accession", "size"),
        forms=("form", lambda s: ",".join(sorted(set(s)))),
    ).reset_index()
    ev.insert(0, "event_id", ev["cik"].astype(str) + "-" + ev["event_no"].astype(str))
    return ev.drop(columns="event_no")


def _pick_hint(events, hints, end_col, lookback, latest):
    """One hint per event within [end - lookback, end): the earliest, or the latest if latest=True."""
    m = events[["event_id", "cik", end_col]].merge(hints, on="cik")
    m = m[(m["hint_date"] >= m[end_col] - lookback) & (m["hint_date"] < m[end_col])]
    m = m.assign(prio=m["source"].map(HINT_PRIORITY))
    m = m.sort_values(["event_id", "hint_date", "prio"], ascending=[True, not latest, True])
    return m.drop_duplicates("event_id")[["event_id", "hint_date", "source"]]


def _apply_hint(ev, pick):
    ev = ev.merge(pick, on="event_id", how="left")
    found = ev["hint_date"].notna()
    ev.loc[found, "ann_date"] = ev.loc[found, "hint_date"]
    ev.loc[found, "ann_date_source"] = ev.loc[found, "source"]
    return ev.drop(columns=["hint_date", "source"])


def refine_announcement_date(events, hints, lookback_days=config.ANN_LOOKBACK_DAYS):
    """Move ann_date back from the first document to the announcement, in two steps.

    1. Earliest deal-specific hint (SC TO-C, SC14D9C, subject-side 425) up to lookback_days before the first
       document.
    2. Latest 8-K item 1.01 up to lookback_days before that date. Item 1.01 covers any material agreement, so
       the earliest one can be unrelated (Twitter: an 8-K 1.01 in Feb 2022, merger agreement on 2022-04-25);
       the merger agreement is the one closest to the deal documents.
    """
    lb = pd.Timedelta(days=lookback_days)
    ev = events.assign(ann_date=events["first_doc_date"], ann_date_source="doc")
    is_8k = hints["source"] == "8K_1.01"
    ev = _apply_hint(ev, _pick_hint(ev, hints[~is_8k], "first_doc_date", lb, latest=False))
    ev = _apply_hint(ev, _pick_hint(ev, hints[is_8k], "ann_date", lb, latest=True))
    return ev


def _override_ann_dates(events, overrides):
    """Hand-checked announcement dates (key: first document accession)."""
    ev = events.copy()
    for acc, date in overrides.items():
        hit = ev["first_accession"] == acc
        if date and hit.any():
            ev.loc[hit, ["ann_date", "ann_date_source"]] = [pd.Timestamp(date), "manual"]
    return ev


def flag_acquirer_s4(events, fil, window=config.S4_WINDOW):
    """acquirer_s4: the firm filed its own S-4 near its first merger proxy, so it is likely the buyer."""
    f = add_side_flags(fil)
    s4 = f.loc[f["form"].isin(config.OWN_S4) & (f["act"] == "33"), ["cik", "filing_date"]]
    m = events.loc[events["has_proxy"], ["event_id", "cik", "first_proxy_date"]].merge(s4, on="cik")
    lag = (m["filing_date"] - m["first_proxy_date"]).dt.days
    hit = set(m.loc[lag.between(*window), "event_id"])
    return events.assign(acquirer_s4=events["event_id"].isin(hit))


def _spac_trust(meta):
    """A SPAC-style trust account: at some point >= 80% of total assets, first reported within 2 years of the
    firm's first SEC filing, for at most 4 years. Utilities, timeshare and other firms also report trust assets
    (decommissioning, pensions, receivables), but as a small share of assets or over long periods."""
    first = pd.to_datetime(meta["trust_first_end"], errors="coerce")
    last = pd.to_datetime(meta["trust_last_end"], errors="coerce")
    return ((meta["trust_share_max"] >= 0.8)
            & (first <= pd.to_datetime(meta["first_filing_date"]) + pd.Timedelta(days=730))
            & (last - first <= pd.Timedelta(days=4 * 365))).fillna(False)


def spac_ciks(meta):
    """Firms that are or were SPACs: SIC 6770, an 'Acquisition Corp' name now or before, or a SPAC trust account."""
    names = (meta["name"].fillna("") + "|" + meta["former_names"].fillna("")).str.lower()
    spac = (meta["sic"] == config.SPAC_SIC).fillna(False) | names.str.contains(r"acquisition corp", regex=True)
    return set(meta.loc[spac | _spac_trust(meta), "cik"])


def spac_shell_until(meta, grace_days=270):
    """Last date a SPAC can still be a shell: 270 days after its last reported trust account (Clover Leaf's
    Form 25 came 227 days after). SIC 6770 without trust data: a shell for ever. SEC SIC codes are not always
    updated after a de-SPAC (JetPay), so the trust dates win when they exist."""
    m = meta.set_index("cik")
    spac = _spac_trust(meta).to_numpy()
    until = pd.to_datetime(m["trust_last_end"], errors="coerce").where(spac) + pd.Timedelta(days=grace_days)
    blank = ((m["sic"] == config.SPAC_SIC).fillna(False) & until.isna()).to_numpy()
    until[blank] = pd.Timestamp("2100-01-01")
    return until.dropna()


def _norm_name(n):
    n = re.sub(r"/[a-z]{2,3}/?$", "", n.lower().strip())  # SEC state suffixes such as /DE/
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    n = re.sub(r"\b(inc|incorporated|corp|corporation|co|company|plc|ltd|limited|nv|sa|ag|the)\b", " ", n)
    return " ".join(n.split())


def holdco_successors(events, meta, before_days=180, after_days=30):
    """Events where the firm gave up its name and a new CIK with that name first filed during the deal.

    That is a new holding company taking over the old one (Delek 2017: the old firm became 'Delek US Energy'
    and the new holdco took 'Delek US Holdings'): a reorganisation, not a bid. Requiring the old firm to have
    given up the name keeps targets whose name a buyer adopted (Broadcom Corp 2015, bought by Avago).
    """
    names = meta[["cik", "name", "former_names", "first_filing_date"]].copy()
    names["n"] = (names["name"].fillna("") + "|" + names["former_names"].fillna("")).str.split("|")
    names = names.explode("n")
    names["n"] = names["n"].map(_norm_name)
    names = names[names["n"] != ""][["cik", "n", "first_filing_date"]].drop_duplicates()
    old = meta[["cik", "name", "former_names"]].copy()
    old["n"] = old["former_names"].fillna("").str.split("|")
    old = old.explode("n")
    old["n"] = old["n"].map(_norm_name)
    old = old[(old["n"] != "") & (old["n"] != old["name"].fillna("").map(_norm_name))][["cik", "n"]]
    ev = events[["event_id", "cik", "ann_date", "resolution_date"]].merge(old.drop_duplicates(), on="cik")
    m = ev.merge(names.rename(columns={"cik": "other_cik"}), on="n")
    m = m[(m["other_cik"] != m["cik"])
          & (m["first_filing_date"] >= m["ann_date"] - pd.Timedelta(days=before_days))
          & (m["first_filing_date"] <= m["resolution_date"] + pd.Timedelta(days=after_days))]
    return set(m["event_id"])


def add_completion(events, fil, snapshot_date, days=config.COMPLETION_DAYS, shell_until=None):
    """Completed if the firm deregisters (Form 15/25) or reports a change in control (8-K 5.01) in time.

    shell_until (cik -> date): while a firm is still a SPAC shell, Form 15/25 means liquidation or the end of the
    shell (Clover Leaf 2024), so it does not count. After a de-SPAC the firm is an operating company again.
    """
    f = add_side_flags(fil)
    if shell_until is not None:
        still_shell = f["filing_date"] <= f["cik"].map(shell_until)
        f = f[~(still_shell.fillna(False) & f["form"].isin(config.DEREG))]
    dereg = f.loc[f["form"].isin(config.DEREG), ["cik", "filing_date"]].rename(columns={"filing_date": "d"})
    k501 = f[(f["form"] == "8-K") & _has_item(f["items"], "5.01")]
    k501 = pd.DataFrame({"cik": k501["cik"], "d": k501["report_date"].fillna(k501["filing_date"])})
    m = events[["event_id", "cik", "ann_date"]].merge(pd.concat([dereg, k501]), on="cik")
    m = m[(m["d"] >= m["ann_date"]) & (m["d"] <= m["ann_date"] + pd.Timedelta(days=days))]
    first = m.groupby("event_id", as_index=False)["d"].min().rename(columns={"d": "completion_date"})

    ev = events.merge(first, on="event_id", how="left")
    ev["completed"] = ev["completion_date"].notna()
    ev["resolution_date"] = ev["completion_date"].fillna(ev["last_doc_date"] + pd.Timedelta(days=30))
    ev["pending"] = ~ev["completed"] & (ev["ann_date"] + pd.Timedelta(days=days) > pd.Timestamp(snapshot_date))
    return ev


def finalize_events(events, spacs=frozenset(), holdco=frozenset(), shell_until=None):
    """Apply the keep rule. All clusters are returned; is_event marks the ones used as labels.

    Exclusions from the hand validation: own-S-4 deals of firms that are or were SPACs, any deal announced while
    the firm was still a SPAC shell (a de-SPAC merger proxy: the SPAC buys), new-holdco reorganisations and
    the partial tender offers in config.PARTIAL_TENDERS.
    """
    ev = events.copy()
    t, p, s4 = ev["has_tender"], ev["has_proxy"], ev["acquirer_s4"]
    in_shell = (ev["ann_date"] <= ev["cik"].map(shell_until)).fillna(False) if shell_until is not None else False
    spac_buyer = (s4 & ev["cik"].isin(spacs)) | in_shell
    reorg = ev["event_id"].isin(holdco)
    partial = ev["first_accession"].isin(config.PARTIAL_TENDERS)
    reorg |= ev["first_accession"].isin(config.HOLDCO_REORGS)
    reorg &= ~ev["first_accession"].isin(config.HOLDCO_TAKEOVERS)  # outside party got > 50%: a takeover
    manual = ev["first_accession"].isin(config.MANUAL_NON_EVENTS)
    base = t | (p & ~s4) | (p & s4 & ev["completed"])
    ev["is_event"] = base & ~spac_buyer & ~reorg & ~partial & ~manual
    ev["evidence"] = np.select([t & p, t, p], ["tender+proxy", "tender", "proxy"], "")
    ev["going_private"] = ev["has_13e3"]
    ev["drop_reason"] = np.select(
        [ev["is_event"], manual, partial, reorg, spac_buyer, ev["has_13e3"] & ~t & ~p, p & s4],
        ["", "manual_non_event", "partial_tender", "holdco_reorg", "spac_acquirer", "13e3_only", "acquirer_s4"],
        "other")
    return ev


def build_events(fil, snapshot_date, meta=None):
    """Full event pipeline. meta (stage-02 company table) enables the SPAC and holdco exclusions."""
    spacs = spac_ciks(meta) if meta is not None else set()
    docs, hints = deal_documents(fil)
    ev = cluster_events(docs)
    ev = refine_announcement_date(ev, hints)
    ev = _override_ann_dates(ev, config.HOLDCO_TAKEOVERS)
    ev = flag_acquirer_s4(ev, fil)
    # A de-SPAC proxy comes while the trust is still reported (150 days covers the next 10-Q); a liquidation
    # Form 25 can come months later (Clover Leaf: 227 days), hence the longer window for completion.
    ev = add_completion(ev, fil, snapshot_date,
                        shell_until=spac_shell_until(meta, 270) if meta is not None else None)
    holdco = holdco_successors(ev, meta) if meta is not None else set()
    return finalize_events(ev, spacs, holdco, spac_shell_until(meta, 150) if meta is not None else None)


def assign_labels(fy, events, snapshot_date, horizon_days=config.HORIZON_DAYS, buffer_days=config.DOC_LAG_BUFFER_DAYS):
    """Label firm-years (coding-plan §4.6). fy needs fy_id, cik, F (from panel.build_firm_years).

    Each event goes to the firm's last 10-K filed strictly before the announcement, if the announcement falls
    within horizon_days of it (the window also ends at the next 10-K, which holds automatically here).
    Returns (fy with y_bid, y_completed, in_play, post_completion, observable; ids of unassigned events).
    """
    H = pd.Timedelta(days=horizon_days)
    ev = events[events["is_event"]]

    a = pd.merge_asof(ev.sort_values("ann_date"), fy[["fy_id", "cik", "F"]].sort_values("F"),
                      left_on="ann_date", right_on="F", by="cik", allow_exact_matches=False)
    a = a[a["F"].notna() & (a["ann_date"] <= a["F"] + H)]
    unassigned = sorted(set(ev["event_id"]) - set(a["event_id"]))
    per_fy = a.groupby("fy_id").agg(n_events=("event_id", "size"), any_completed=("completed", "max"),
                                         any_pending=("pending", "max"))

    out = fy.merge(per_fy, left_on="fy_id", right_index=True, how="left")
    out["n_events"] = out["n_events"].fillna(0).astype(int)
    out["y_bid"] = (out["n_events"] > 0).astype(int)
    done, pend = out["any_completed"].eq(True), out["any_pending"].eq(True)
    out["y_completed"] = np.where(done, 1.0, np.where(pend, np.nan, 0.0))  # pending deals: unknown yet

    # 10-Ks filed while a deal was live, or after the firm was taken over
    m = fy[["fy_id", "cik", "F"]].merge(ev[["cik", "ann_date", "resolution_date", "completion_date"]], on="cik")
    live = m[(m["ann_date"] <= m["F"]) & (m["F"] <= m["resolution_date"])]["fy_id"]
    after = m[m["F"] > m["completion_date"]]["fy_id"]
    out["in_play"] = out["fy_id"].isin(live)
    out["post_completion"] = out["fy_id"].isin(after)
    out["observable"] = out["F"] + H + pd.Timedelta(days=buffer_days) <= pd.Timestamp(snapshot_date)
    return out.drop(columns=["any_completed", "any_pending"]), unassigned


def _edgar_links(cik, accession):
    filings = f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=&dateb=&owner=include"
    doc = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/" if accession else ""
    return filings, doc


def sample_for_validation(events, filings, panel, meta, seed=config.SEED, n_doc_dated=5):
    """Hand-check sample (coding-plan §4.8): 25 events, 15 deregistrations without an event, 10 S-4 screens.

    Only firms in the final panel. Events are stratified 10 tender / 12 proxy / 3 tender+proxy, and about
    n_doc_dated of them have no hint (ann_date = first document). S-4: half screened out, half kept as completed.
    """
    rng = np.random.default_rng(seed)
    firms = set(panel["cik"])
    ev = events[events["cik"].isin(firms) & events["ann_date"].dt.year.between(config.FIRST_COHORT, config.LAST_COHORT + 1)]
    pick = lambda d, n: d.iloc[rng.choice(len(d), size=min(n, len(d)), replace=False)]  # noqa: E731

    is_ev = ev[ev["is_event"] & ~ev["acquirer_s4"]]
    doc = is_ev["ann_date_source"] == "doc"
    parts = []
    for evidence, n, n_doc in (("tender", 10, 2), ("proxy", 12, n_doc_dated - 2), ("tender+proxy", 3, 0)):
        g = is_ev["evidence"] == evidence
        parts += [pick(is_ev[g & doc], n_doc), pick(is_ev[g & ~doc], n - n_doc)]
    sample_ev = pd.concat(parts).assign(label=lambda d: "event: " + d["evidence"])

    s4_out = pick(ev[ev["drop_reason"] == "acquirer_s4"], 5).assign(label="no event: acquirer S-4 screen")
    s4_kept = pick(ev[ev["is_event"] & ev["acquirer_s4"]], 5).assign(label="event: own S-4 but completed (kept)")

    # deregistrations with no event announced in the 18 months before
    f = filings[filings["cik"].isin(firms) & filings["form"].astype(str).isin(config.DEREG)
                & filings["filing_date"].dt.year.between(config.FIRST_COHORT, config.LAST_COHORT + 1)]
    f = f.sort_values("filing_date").drop_duplicates("cik")
    m = f[["cik", "filing_date"]].merge(events.loc[events["is_event"], ["cik", "ann_date"]], on="cik", how="left")
    recent = m[(m["ann_date"] <= m["filing_date"]) & (m["ann_date"] > m["filing_date"] - pd.Timedelta(days=548))]
    f = f[~f["cik"].isin(recent["cik"])]
    dereg = pick(f, 15)
    dereg = pd.DataFrame({"cik": dereg["cik"], "first_accession": dereg["accession"], "ann_date": pd.NaT,
                          "ann_date_source": "",
                          "label": "no event: deregistered (" + dereg["form"].astype(str) + " filed "
                                   + dereg["filing_date"].dt.strftime("%Y-%m-%d") + ")"})

    out = pd.concat([sample_ev, s4_out, s4_kept, dereg], ignore_index=True)
    links = [_edgar_links(c, a) for c, a in zip(out["cik"], out["first_accession"].fillna(""))]
    return pd.DataFrame({
        "company": out["cik"].map(meta.set_index("cik")["name"]),
        "cik": out["cik"],
        "ann_date": out["ann_date"].dt.strftime("%Y-%m-%d"),
        "date_source": out["ann_date_source"],
        "label": out["label"],
        "edgar_filings_url": [l[0] for l in links],
        "edgar_doc_url": [l[1] for l in links],
        "verdict": "", "true_date": "", "source_url": "", "note": "",
    })


def validation_summary(v):
    """Table 2 inputs from the filled validation sheet: error rates by group, and announcement-date errors.

    Event rows are correct if the firm really was a target (verdict ok or date_off); no-event rows if there was
    really no bid (ok). 'unclear' rows are left out of the rate; err_rate_max counts them as wrong.
    """
    v = v.assign(group=v["label"].str.replace(r" \(.*\)$", "", regex=True))
    rows = []
    for g, d in list(v.groupby("group", sort=False)) + [("all event labels", v[v["label"].str.startswith("event")])]:
        wrong = (d["verdict"] == "wrong_label").sum()
        unclear = (d["verdict"] == "unclear").sum()
        n = len(d) - unclear
        lo, hi = utils.wilson(wrong, n)
        rows.append({"group": g, "n": len(d), "ok": (d["verdict"] == "ok").sum(),
                     "date_off": (d["verdict"] == "date_off").sum(), "wrong": wrong, "unclear": unclear,
                     "err_rate": wrong / n if n else np.nan, "err_ci_low": lo, "err_ci_high": hi,
                     "err_rate_max": (wrong + unclear) / len(d)})
    groups = pd.DataFrame(rows)

    d = v[v["label"].str.startswith("event") & v["verdict"].isin(["ok", "date_off"])
          & v["ann_date"].notna() & v["true_date"].notna()].copy()
    d["err_days"] = (pd.to_datetime(d["ann_date"]) - pd.to_datetime(d["true_date"])).dt.days
    def stats(x):
        a = x["err_days"].abs()
        return pd.Series({"n": len(x), "median_abs_days": a.median(), "p90_abs_days": a.quantile(0.9),
                          "share_within_3d": (a <= 3).mean(), "share_early": (x["err_days"] < 0).mean(),
                          "max_abs_days": a.max()})
    dates = pd.concat([d.groupby("date_source").apply(stats, include_groups=False),
                       stats(d).to_frame("all").T]).round(3)
    return groups, dates, d[["company", "ann_date", "true_date", "date_source", "err_days"]]


def self_tender_clusters(fil, gap_days=config.CLUSTER_GAP_DAYS):
    """Issuer tender offers (SC TO-I) clustered like deal documents. Never events; counted for the waterfall."""
    f = add_side_flags(fil)
    st = f.loc[f["form"].isin(config.SELF_TENDER) & f["subject_or_self"], ["cik", "accession", "form", "filing_date"]]
    return cluster_events(st.assign(kind="self_tender"), gap_days)
