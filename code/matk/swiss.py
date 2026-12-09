"""Swiss takeover offers: loading and pre-use checks (coding-plan §6.1).

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import difflib
import re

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
