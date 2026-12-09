"""Target-side deal events from SEC filing metadata (coding-plan §4.3-4.5).

Pipeline: deal_documents -> cluster_events -> refine_announcement_date -> flag_acquirer_s4
-> add_completion -> finalize_events. build_events runs all of it on the stage-02 filings table.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd

from . import config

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


def flag_acquirer_s4(events, fil, window=config.S4_WINDOW):
    """acquirer_s4: the firm filed its own S-4 near its first merger proxy, so it is likely the buyer."""
    f = add_side_flags(fil)
    s4 = f.loc[f["form"].isin(config.OWN_S4) & (f["act"] == "33"), ["cik", "filing_date"]]
    m = events.loc[events["has_proxy"], ["event_id", "cik", "first_proxy_date"]].merge(s4, on="cik")
    lag = (m["filing_date"] - m["first_proxy_date"]).dt.days
    hit = set(m.loc[lag.between(*window), "event_id"])
    return events.assign(acquirer_s4=events["event_id"].isin(hit))


def add_completion(events, fil, snapshot_date, days=config.COMPLETION_DAYS):
    """Completed if the firm deregisters (Form 15/25) or reports a change in control (8-K 5.01) in time."""
    f = add_side_flags(fil)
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


def finalize_events(events):
    """Apply the keep rule. All clusters are returned; is_event marks the ones used as labels."""
    ev = events.copy()
    t, p, s4 = ev["has_tender"], ev["has_proxy"], ev["acquirer_s4"]
    ev["is_event"] = t | (p & ~s4) | (p & s4 & ev["completed"])
    ev["evidence"] = np.select([t & p, t, p], ["tender+proxy", "tender", "proxy"], "")
    ev["going_private"] = ev["has_13e3"]
    ev["drop_reason"] = np.select([ev["is_event"], ev["has_13e3"] & ~t & ~p, p & s4],
                                  ["", "13e3_only", "acquirer_s4"], "other")
    return ev


def build_events(fil, snapshot_date):
    docs, hints = deal_documents(fil)
    ev = cluster_events(docs)
    ev = refine_announcement_date(ev, hints)
    ev = flag_acquirer_s4(ev, fil)
    ev = add_completion(ev, fil, snapshot_date)
    return finalize_events(ev)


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


def self_tender_clusters(fil, gap_days=config.CLUSTER_GAP_DAYS):
    """Issuer tender offers (SC TO-I) clustered like deal documents. Never events; counted for the waterfall."""
    f = add_side_flags(fil)
    st = f.loc[f["form"].isin(config.SELF_TENDER) & f["subject_or_self"], ["cik", "accession", "form", "filing_date"]]
    return cluster_events(st.assign(kind="self_tender"), gap_days)
