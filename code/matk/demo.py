"""Guided terminal demo: one company, one model trained live, one ranked list, checked against what happened.

Run with `python main.py --demo`. It follows the real pipeline for the 2024 test cohort: take the committed panel,
refit the random forest with its frozen parameters on cohorts 2012-2022, score every firm that filed a 10-K in
2024, then reveal which ones received a bid. Nothing is saved. Past cohorts only, no current predictions.

The 2024 cohort and Squarespace were picked after the results were known, as an illustration; the demo therefore
also shows all five test years and a miss (Twitter).

Author: Lou Megow (ADA 2026). AI assistance: Claude (Anthropic), generated; reviewed by the author.
"""
import json
import sys
import threading
import time

import numpy as np
import pandas as pd

from . import config, evaluate, models, splits

YEAR = 2024
FIRM = 1496963    # Squarespace: a held-out firm, so it is in no training fold
MISS = 1418091    # Twitter
FACTS = [("log_assets", "Total assets", "usd"), ("sales_growth", "Sales growth", "pct"),
         ("roa", "Return on assets", "pct"), ("liquidity", "Cash / assets", "pct"),
         ("leverage", "Liabilities / assets", "pct"), ("float_to_assets", "Public float / assets", "x"),
         ("block_13g_12m", "5% holder filings (13G), past year", "log1p")]
TTY = sys.stdout.isatty()


def paint(text, code):
    return f"\033[{code}m{text}\033[0m" if TTY else str(text)


def blue(t): return paint(t, "1;34")
def green(t): return paint(t, "1;32")
def grey(t): return paint(t, "90")
def bold(t): return paint(t, "1")


def fmt(v, kind):
    if pd.isna(v):
        return "n/a"
    if kind == "usd":
        return f"${np.exp(v) / 1e6:,.0f}m"
    if kind == "log1p":
        return f"{np.expm1(v):.0f}"
    return f"{100 * v:.1f}%" if kind == "pct" else f"{v:.2f}"


def step(n, title):
    print("\n" + blue(f"[{n}/6] {title}") + "\n" + grey("-" * 78))


def pause(auto):
    if not auto and sys.stdin.isatty():
        input(grey("\n      press Enter to continue "))


class Spinner:
    """Elapsed-time line while the model is being fitted."""

    def __init__(self, text):
        self.text, self.done = text, threading.Event()

    def _run(self):
        while not self.done.wait(0.1):
            print(f"\r{self.text} {time.time() - self.t:4.1f} s", end="", flush=True)

    def __enter__(self):
        self.t = time.time()
        self.thread = threading.Thread(target=self._run, daemon=True)
        if TTY:
            self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        if TTY:
            self.thread.join()
        print(f"{chr(13) if TTY else ''}{self.text} {time.time() - self.t:4.1f} s  done")


def load():
    panel = pd.read_parquet(config.PROC / "us_panel.parquet")
    meta = pd.read_parquet(config.PROC / "sec_company_meta.parquet", columns=["cik", "name", "sic_description"])
    events = pd.read_parquet(config.PROC / "us_events.parquet")
    return panel.merge(meta, on="cik", how="left"), events[events["is_event"]]


def bid_date(row, events):
    """Announcement date of the bid in the 12 months after this firm's 10-K (None if there was no bid)."""
    if row["y_bid"] != 1:
        return None
    d = events.loc[events["cik"] == row["cik"], "ann_date"]
    d = d[(d > row["F"]) & (d <= row["F"] + pd.Timedelta(days=config.HORIZON_DAYS))]
    return d.min() if len(d) else None


def train_and_score(panel):
    """The real walk-forward step for YEAR: returns the scored test cohort and the training rows."""
    params = json.loads((config.RESULTS / "cv" / "selected_params.json").read_text())["selected"]["rf"]["params"]
    feats = models.REGISTRY["rf"][0]
    (_, tr, te), = splits.walk_forward_folds(panel, test_cohorts=(YEAR,))
    train = panel[tr]
    print(f"Learning from {len(train):,} annual reports filed {train['cohort'].min()}-{train['cohort'].max()}, "
          f"of which {int(train['y_bid'].sum()):,} were followed by a bid.")
    print(f"{YEAR - 1} is skipped: in early {YEAR} its 12-month outcomes are not known yet.")
    print(f"{len(feats)} variables per report. Parameters were frozen before any test year was scored.\n")
    with Spinner("Training a random forest (300 trees) ..."):
        pipe = models.make_pipeline("rf", params).fit(train[feats], train["y_bid"].to_numpy())
    test = panel[te].copy()
    test["score"] = pipe.predict_proba(test[feats])[:, 1]
    test = test.sort_values(["score", "name"], ascending=[False, True]).reset_index(drop=True)
    test["rank"] = np.arange(1, len(test) + 1)
    return test, train


def check_saved(test):
    """Compare the live scores with the committed test predictions."""
    saved = pd.read_parquet(config.RESULTS / "predictions" / "predictions_us.parquet")
    saved = saved[(saved["model"] == "rf") & (saved["cohort"] == YEAR)]
    both = test[["fy_id", "score"]].merge(saved[["fy_id", "score"]], on="fy_id", suffixes=("", "_saved"))
    assert len(both) == len(test), "live and saved test cohorts differ"
    gap = (both["score"] - both["score_saved"]).abs().max()
    if gap < 1e-9:
        print("Check: identical to the scores used in the paper.")
    else:
        print(f"Check: scores differ from the paper's by at most {gap:.3f} (another platform or library build),\n"
              "so ranks and hit counts below can differ slightly from the saved results.")


def lookup(test, events, query):
    hits = test[test["name"].fillna("").str.contains(query, case=False, regex=False)]
    if hits.empty:
        print(f"  No {YEAR} test report for '{query}' (financial firms and very small firms are excluded).")
    for _, r in hits.head(5).iterrows():
        d = bid_date(r, events)
        out = green(f"bid announced {d:%d %b %Y}") if d is not None else ("bid" if r["y_bid"] == 1 else "no bid")
        print(f"  {r['name']}: rank {r['rank']:,} of {len(test):,} "
              f"(top {100 * r['rank'] / len(test):.1f}%), 10-K filed {r['F']:%d %b %Y}, {out}")


def run(auto=False):
    panel, events = load()
    cohort = panel[panel["cohort"] == YEAR]
    firm = cohort[cohort["cik"] == FIRM].iloc[0]

    step(1, "The question")
    print(bold("Which listed companies will receive a takeover bid in the next 12 months?"))
    print("We only use what was public on the day the company filed its annual report (10-K).")
    print(f"Data: {len(panel):,} annual reports of {panel['cik'].nunique():,} US companies, SEC EDGAR, "
          f"{panel['cohort'].min()}-{panel['cohort'].max()}.")
    pause(auto)

    step(2, f"One company: {firm['name']}")
    print(f"It is {firm['F']:%d %B %Y}. {firm['name']} has just filed its 10-K. Will someone bid for it?\n")
    print(f"{'What the model can see':<38}{'Company':>12}{f'Median {YEAR}':>14}")
    for col, label, kind in FACTS:
        print(f"{label:<38}{fmt(firm[col], kind):>12}{fmt(cohort[col].median(), kind):>14}")
    print(grey(f"... {len(FACTS)} of the {len(models.REGISTRY['rf'][0])} variables. "
               "Example chosen afterwards, for illustration; step 6 shows a miss."))
    pause(auto)

    step(3, "Train the model, live")
    test, train = train_and_score(panel)
    assert FIRM not in set(train["cik"]), "the example firm must not be in the training data"
    check_saved(test)
    print(f"{firm['name']} was never in the training data, in any year.")
    pause(auto)

    step(4, f"Rank all {len(test):,} companies of {YEAR}")
    print(f"{'Rank':>4}  {'Company':<34}{'Score':>6}   What happened in the next 12 months")
    for _, r in test.head(10).iterrows():
        d = bid_date(r, events)
        print(f"{r['rank']:>4}  {str(r['name'])[:32]:<34}{r['score']:>6.3f}   "
              + (green(f"BID on {d:%d %b %Y}") if d is not None else grey("no bid")))
    r = test[test["cik"] == FIRM].iloc[0]
    d = bid_date(r, events)
    print(f"{grey(' ...')}\n{r['rank']:>4}  {bold(f'{r['name'][:32]:<34}')}{r['score']:>6.3f}   "
          + green(f"BID on {d:%d %b %Y}") + f", {(d - r['F']).days} days after the 10-K")
    print(f"\n{r['name']} is in the top {100 * r['rank'] / len(test):.1f}%. "
          "The score ranks companies; it is not a probability.")
    pause(auto)

    k = evaluate.topk_table(test.assign(model="rf"), fracs=(0.05,))
    k = int(k.loc[k["cohort"].astype(str) == str(YEAR), "k"].iloc[0])
    top, base = test.head(k), test["y_bid"].mean()
    hits = int(top["y_bid"].sum())
    step(5, f"Keep the top 5%: {k} companies, one symbol each")
    marks = [green("■") if y == 1 else grey("·") for y in top["y_bid"]]
    for i in range(0, k, 39):
        print("   " + " ".join(marks[i:i + 39]))
    print(f"\n   {green('■')} received a bid: {hits}     {grey('·')} did not: {k - hits}")
    print(f"   Model's list: {bold(f'{hits} bids')} ({100 * hits / k:.1f}%).   "
          f"{k} random companies: about {k * base:.0f} ({100 * base:.1f}%).")
    print("   Most names on the list still get no bid: this is a screening tool, not a forecast of single deals.")
    pause(auto)

    step(6, "Is that luck? All five test years, and a miss")
    topk = pd.read_csv(config.RESULTS / "metrics" / "us_test_topk.csv", dtype={"cohort": str})
    topk = topk[(topk["model"] == "rf") & (topk["frac"] == 0.05)].set_index("cohort")
    print("Bid rate in the model's top 5% vs all companies (saved test results)\n")
    for c in [str(y) for y in config.TEST_COHORTS] + ["pooled"]:
        t = topk.loc[c]
        b = t["positives"] / t["n"]
        print(f"   {c:<7} top 5%  {blue('█' * round(300 * t['precision']))} {100 * t['precision']:.1f}%")
        print(f"   {'':<7} all     {grey('█' * round(300 * b))} {100 * b:.1f}%   ({t['lift']:.1f}x)")
    saved = pd.read_parquet(config.RESULTS / "predictions" / "predictions_us.parquet")
    saved = saved[(saved["model"] == "rf") & (saved["cohort"] == 2022)]
    pos = int((saved["score"] > saved.loc[saved["cik"] == MISS, "score"].iloc[0]).sum()) + 1
    print(f"\n   A miss: Twitter, 10-K filed 16 Feb 2022, bid on 25 Apr 2022. The model ranked it only "
          f"{pos:,} of {len(saved):,}.")
    ch = pd.read_csv(config.RESULTS / "metrics" / "ch_transfer.csv")
    ch = ch[(ch["sample"] == "Swiss 2014-2025") & (ch["model"] == "hgb_T")].iloc[0]
    print(f"   Switzerland: a US-trained model ranks Swiss targets with ROC-AUC {ch['roc_auc']:.2f} "
          f"[{ch['roc_auc_lo']:.2f}, {ch['roc_auc_hi']:.2f}]\n   (0.50 = random; only {int(ch['positives'])} offers, "
          "so indicative).")

    if not auto and sys.stdin.isatty():
        print("\n" + bold(f"Try it: type a company name to see its {YEAR} rank (Enter to finish)"))
        while q := input("> ").strip():
            lookup(test, events, q)
    print("\nFull results: python main.py --quick     Dashboard: streamlit run app.py")
