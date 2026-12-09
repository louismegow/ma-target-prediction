"""Read SEC bulk files (submissions, companyfacts) and extract compact tables for stage 02.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import json
import os
import zipfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date

import pandas as pd

from . import config

FILING_COLS = ["accessionNumber", "form", "filingDate", "reportDate", "act", "fileNumber", "items", "isXBRL"]


def _name(cik):
    return f"CIK{int(cik):010d}.json"


class SecRaw:
    """Reads from companyfacts.zip / submissions.zip if present, else from the unzipped folders."""

    def __init__(self, root=config.RAW):
        self.root = root
        self.cf_zip = root / "companyfacts.zip"
        self.sub_zip = root / "submissions.zip"
        self._zips = {}

    def __getstate__(self):  # zip handles cannot be sent to worker processes
        return {**self.__dict__, "_zips": {}}

    def _read(self, kind, member):
        zpath = self.cf_zip if kind == "companyfacts" else self.sub_zip
        if zpath.exists():
            z = self._zips.get(kind) or self._zips.setdefault(kind, zipfile.ZipFile(zpath))
            try:
                return json.loads(z.read(member))
            except KeyError:
                return None
        path = self.root / kind / member
        if not path.exists():
            return None
        with open(path, "rb") as f:
            return json.load(f)

    def cf_ciks(self):
        if self.cf_zip.exists():
            names = zipfile.ZipFile(self.cf_zip).namelist()
        else:
            names = [e.name for e in os.scandir(self.root / "companyfacts")]
        return sorted(int(n[3:13]) for n in names if n.startswith("CIK") and n.endswith(".json"))

    def companyfacts(self, cik):
        return self._read("companyfacts", _name(cik))

    def submissions(self, cik):
        """Company metadata and all filings (recent + every overflow file)."""
        s = self._read("submissions", _name(cik))
        if s is None:
            return None, None
        parts = [s["filings"]["recent"]]
        for f in s["filings"].get("files", []):
            extra = self._read("submissions", f["name"])  # overflow files keep the columns at top level
            if extra:
                parts.append(extra)
        frames = []
        for p in parts:
            n = len(p.get("accessionNumber", []))
            frames.append(pd.DataFrame({c: p.get(c, [""] * n) for c in FILING_COLS}, dtype=object))
        meta = {k: v for k, v in s.items() if k != "filings"}
        return meta, pd.concat(frames, ignore_index=True)


# --- filings -------------------------------------------------------------------------------

def select_filings(cik, fil):
    keep = fil["form"].isin(config.KEEP_FORMS)
    is_8k = fil["form"] == "8-K"
    items_hit = fil["items"].fillna("").str.split(",").apply(lambda xs: bool(config.EIGHT_K_ITEMS & set(xs)))
    out = fil[(keep | (is_8k & items_hit)) & (fil["filingDate"] >= config.FILINGS_FROM)].copy()
    out.loc[out["form"] != "8-K", "items"] = ""
    out = out.rename(columns={"accessionNumber": "accession", "filingDate": "filing_date",
                              "reportDate": "report_date", "fileNumber": "file_number", "isXBRL": "is_xbrl"})
    out.insert(0, "cik", cik)
    for c in ("act", "file_number", "items"):
        out[c] = out[c].fillna("").astype(str)
    out["is_xbrl"] = pd.to_numeric(out["is_xbrl"], errors="coerce").fillna(0).astype("int8")
    return out


SPAC_TRUST_TAGS = ("AssetsHeldInTrust", "AssetsHeldInTrustCurrent", "AssetsHeldInTrustNoncurrent")


def company_meta(cik, meta, fil, cf=None):
    gaap = (cf or {}).get("facts", {}).get("us-gaap", {})
    return {
        "cik": cik,
        "name": meta.get("name"),
        "entity_type": meta.get("entityType"),
        "sic": meta.get("sic") or None,
        "sic_description": meta.get("sicDescription"),
        "state_inc": meta.get("stateOfIncorporation"),
        "fiscal_year_end": meta.get("fiscalYearEnd"),
        "first_filing_date": fil["filingDate"].min(),
        "former_names": "|".join(f["name"] for f in meta.get("formerNames") or []),
        "trust_assets": any(t in gaap for t in SPAC_TRUST_TAGS),  # SPAC trust account, at any time
        "trust_first_end": _trust_end(gaap, min),                     # first and last date a trust was reported
        "trust_last_end": _trust_end(gaap, max),
        "trust_share_max": _trust_share(gaap),  # SPACs hold nearly all their assets in the trust
    }


def _trust_share(gaap):
    """Largest ratio of trust assets to total assets at the same balance-sheet date."""
    assets = {f["end"]: f["val"] for unit in gaap.get("Assets", {}).get("units", {}).values() for f in unit
              if f.get("end") and f.get("val")}
    shares = [f["val"] / assets[f["end"]] for t in SPAC_TRUST_TAGS for unit in gaap.get(t, {}).get("units", {}).values()
              for f in unit if f.get("end") in assets and f.get("val") is not None]
    return max(shares, default=None)


def _trust_end(gaap, pick):
    ends = [f.get("end", "") for t in SPAC_TRUST_TAGS for unit in gaap.get(t, {}).get("units", {}).values()
            for f in unit if f.get("end")]
    return pick(ends, default=None)


# --- point-in-time 10-K values -------------------------------------------------------------

def _minus_year(d):
    try:
        return d.replace(year=d.year - 1)
    except ValueError:  # 29 February
        return d.replace(year=d.year - 1, day=28)


def _tags_needed():
    cur = sorted({t for _, tags in config.TAGS.values() for t in tags})
    prev = sorted({t for v in config.PREV_VARS for t in config.TAGS[v][1]})
    return cur, prev


def extract_10k_values(cf, tenk, counts):
    """One row per original 10-K: raw tag values first reported in that filing.

    Matches facts on the accession number only (never `frame`, `fy` or `fp`), so each value is
    the one public at the filing date. Period end = latest Assets date in the same filing,
    falling back to reportDate. Durations must span 330-400 days.
    """
    gaap = cf.get("facts", {}).get("us-gaap", {})
    dei = cf.get("facts", {}).get("dei", {})
    accns = dict(zip(tenk["accessionNumber"], tenk["reportDate"]))

    def usd(facts, tag):
        return facts.get(tag, {}).get("units", {}).get("USD", [])

    # period end per accession: latest balance-sheet date in the filing (Assets, else L&SE)
    ends = {}
    for tag in ("LiabilitiesAndStockholdersEquity", "Assets"):  # Assets overwrites
        found = {}
        for r in usd(gaap, tag):
            if r.get("accn") in accns and "start" not in r and r.get("form") == "10-K":
                found[r["accn"]] = max(found.get(r["accn"], ""), r["end"])
        ends.update(found)
    period_end, pe = {}, {}
    for a, rep in accns.items():
        e = ends.get(a) or rep or None
        period_end[a] = e
        if not e:
            counts["no_period_end"] += 1
            continue
        pe[a] = date.fromisoformat(e)
        if rep and abs((pe[a] - date.fromisoformat(rep)).days) > 3:
            counts["period_end_differs"] += 1
    prev_end = {a: _minus_year(e) for a, e in pe.items()}

    cur_tags, prev_tags = _tags_needed()
    vals = {}  # (accn, column) -> set of values

    def add(a, col, v):
        vals.setdefault((a, col), set()).add(v)

    for tag in cur_tags:
        want_prev = tag in prev_tags
        for r in usd(gaap, tag):
            a = r.get("accn")
            if a not in pe or r.get("form") != "10-K":
                continue
            end = date.fromisoformat(r["end"])
            if "start" in r and not 330 <= (end - date.fromisoformat(r["start"])).days <= 400:
                continue
            if end == pe[a]:
                add(a, tag, r["val"])
            elif want_prev and abs((end - prev_end[a]).days) <= 15:
                add(a, tag + "_prev", r["val"])

    for r in usd(dei, "EntityPublicFloat"):
        a = r.get("accn")
        if a in pe:
            add(a, "public_float", r["val"])
            add(a, "float_date", r["end"])

    rows = {a: {"accession": a, "report_date": accns[a] or None, "period_end": period_end[a]} for a in pe}
    for (a, col), vs in vals.items():
        if len(vs) > 1:
            counts["duplicate_values"] += 1
        rows[a][col] = max(vs) if col == "float_date" else max(vs, key=abs)
    return pd.DataFrame(list(rows.values()))


# --- one company ---------------------------------------------------------------------------

def process_cik(raw, cik):
    """Everything stage 02 needs from one company. Companyfacts is parsed only for universe firms."""
    counts = Counter()
    meta, fil = raw.submissions(cik)
    if meta is None:
        counts["no_submissions"] += 1
        return {"cik": cik, "counts": counts, "max_date": None}
    max_date = max(fil["filingDate"], default=None)
    tenk = fil[(fil["form"] == "10-K") & (fil["filingDate"] >= config.FILINGS_FROM)]
    if not (tenk["filingDate"] >= config.UNIVERSE_10K_FROM).any():
        counts["not_universe"] += 1
        return {"cik": cik, "counts": counts, "max_date": max_date}
    counts["universe"] += 1
    cf = raw.companyfacts(cik) or {}
    vals = extract_10k_values(cf, tenk, counts)
    if len(vals):
        vals = vals.merge(tenk[["accessionNumber", "filingDate"]].rename(
            columns={"accessionNumber": "accession", "filingDate": "filing_date"}), on="accession")
        vals.insert(0, "cik", cik)
    counts["tenk"] += len(tenk)
    counts["tenk_with_values"] += len(vals)
    return {"cik": cik, "counts": counts, "max_date": max_date,
            "meta": company_meta(cik, meta, fil, cf), "filings": select_filings(cik, fil), "values": vals}


def _batch(raw, ciks):
    out = []
    for c in ciks:
        try:
            out.append(process_cik(raw, c))
        except Exception as e:  # one malformed file must not stop a long run
            out.append({"cik": c, "counts": Counter(errors=1), "max_date": None, "error": f"{type(e).__name__}: {e}"})
    return out


def run_extraction(raw, ciks, workers=None, log=None, chunk=50):
    """Process all CIKs in parallel. Returns (meta, filings, values, counts, snapshot_date)."""
    ciks = list(ciks)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    batches = [ciks[i:i + chunk] for i in range(0, len(ciks), chunk)]
    metas, filings, values, counts, max_dates = [], [], [], Counter(), []
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(_batch, raw, b) for b in batches]
        for fut in as_completed(futures):
            for res in fut.result():
                counts.update(res["counts"])
                if "error" in res and log:
                    log.warning("CIK %s failed: %s", res["cik"], res["error"])
                if res["max_date"]:
                    max_dates.append(res["max_date"])
                if "meta" in res:
                    metas.append(res["meta"])
                    filings.append(res["filings"])
                    if len(res["values"]):
                        values.append(res["values"])
            done += 1
            if log and (done % 20 == 0 or done == len(batches)):
                log.info("%d/%d batches, %d universe firms so far", done, len(batches), counts["universe"])
    return _finish(metas, filings, values), counts, max(max_dates) if max_dates else None


def _finish(metas, filings, values):
    meta = pd.DataFrame(metas).sort_values("cik", ignore_index=True)
    meta["first_filing_date"] = pd.to_datetime(meta["first_filing_date"])
    meta["sic"] = pd.to_numeric(meta["sic"], errors="coerce").astype("Int16")

    fil = pd.concat(filings, ignore_index=True)
    fil["filing_date"] = pd.to_datetime(fil["filing_date"])
    fil["report_date"] = pd.to_datetime(fil["report_date"].replace("", None), errors="coerce")
    fil["form"] = fil["form"].astype("category")
    fil["cik"] = fil["cik"].astype("int32")
    fil = fil.sort_values(["cik", "filing_date"], ignore_index=True)

    val = pd.concat(values, ignore_index=True)
    for c in ("report_date", "period_end", "float_date", "filing_date"):
        val[c] = pd.to_datetime(val[c], errors="coerce")
    val["cik"] = val["cik"].astype("int32")
    lead = ["cik", "accession", "filing_date", "report_date", "period_end", "public_float", "float_date"]
    val = val[lead + sorted(c for c in val.columns if c not in lead)]
    val = val.sort_values(["cik", "filing_date"], ignore_index=True)
    return meta, fil, val
