"""Label rules on five worked cases (coding-plan §4.9) plus one synthetic case for the keep rule.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import json
import pathlib

import pandas as pd

from matk import labels, panel

FIX = pathlib.Path(__file__).parent / "fixtures"
SNAPSHOT = "2026-12-04"


def load(name):
    f = pd.DataFrame(json.loads((FIX / f"{name}.json").read_text()))
    for c in ("filing_date", "report_date"):
        f[c] = pd.to_datetime(f[c], errors="coerce")
    for c in ("act", "file_number", "items"):
        f[c] = f[c].fillna("").astype(str)
    return f


def events(name):
    ev = labels.build_events(load(name), SNAPSHOT)
    return ev[ev["is_event"]].reset_index(drop=True)


def near(d, target, days=3):
    return abs((pd.Timestamp(d) - pd.Timestamp(target)).days) <= days


def test_array_tender():
    ev = events("array")
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["evidence"] == "tender"
    assert near(e["ann_date"], "2019-06-17")
    assert e["completed"] and e["completion_date"] == pd.Timestamp("2019-07-29")


def test_twitter_proxy():
    ev = events("twitter")
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["evidence"] == "proxy"
    assert e["ann_date"] == pd.Timestamp("2022-04-25")  # not the unrelated 8-K 1.01 of Feb 2022
    assert e["completion_date"] == pd.Timestamp("2022-10-27")


def test_pioneer_proxy():
    ev = events("pioneer")
    assert len(ev) == 1
    assert ev.iloc[0]["evidence"] == "proxy"
    assert near(ev.iloc[0]["ann_date"], "2023-10-11")  # DEFM14A only came on 2024-01-08


def test_exxon_acquirer_has_no_event():
    assert events("exxon").empty  # S-4 and filer-side 425s, no own merger proxy


def test_pfizer_bidder_and_self_tender_are_not_events():
    assert events("pfizer").empty  # filer-side SC TO-T on Array; own SC TO-I in 2024
    assert len(labels.self_tender_clusters(load("pfizer"))) >= 1


def test_keep_rule_synthetic():
    def row(form, date, act="34", fn="001-00001", items=""):
        return dict(cik=1, accession=f"{form}-{date}", form=form, filing_date=pd.Timestamp(date),
                    report_date=pd.NaT, act=act, file_number=fn, items=items, is_xbrl=0)
    fil = pd.DataFrame([
        row("SC 13E3", "2015-03-01"),                       # going dark alone: not an event
        row("PREM14A", "2018-05-01"),                       # own proxy ...
        row("S-4", "2018-04-15", act="33", fn="333-1"),     # ... but own S-4 nearby and no completion
        row("DEFM14A", "2021-06-01"),                       # target proxy, then delisting
        row("25-NSE", "2021-09-01", fn="001-00001"),
    ])
    ev = labels.build_events(fil, SNAPSHOT).set_index("first_doc_date")
    assert ev.loc["2015-03-01", "drop_reason"] == "13e3_only"
    assert ev.loc["2018-05-01", "drop_reason"] == "acquirer_s4"
    assert ev.loc["2021-06-01", "is_event"] and ev.loc["2021-06-01", "completed"]



def firm_years(name):
    f = load(name)
    ev = labels.build_events(f, SNAPSHOT)
    fy, _ = panel.build_firm_years(f[f["form"] == "10-K"])
    return labels.assign_labels(fy, ev, SNAPSHOT)[0].set_index("F")


def test_array_fy2018_report_has_bid():
    fy = firm_years("array")
    assert fy.loc["2018-08-14", "y_bid"] == 1 and fy.loc["2018-08-14", "y_completed"] == 1
    assert fy["y_bid"].sum() == 1


def test_twitter_2022_report_has_bid():
    fy = firm_years("twitter")
    assert fy.loc["2022-02-16", "y_bid"] == 1
    assert fy["y_bid"].sum() == 1


def test_pioneer_2024_report_in_play():
    fy = firm_years("pioneer")
    assert fy.loc["2024-02-22", "in_play"]          # filed between announcement and completion
    assert fy.loc["2023-02-23", "y_bid"] == 1       # the report before the Oct 2023 announcement
