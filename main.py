"""One command for the whole project: rerun the pipeline and print the headline results.

    python main.py            # run_all.py (stages 03-07, each notebook in a fresh kernel), then the summary
    python main.py --quick    # summary only, from the committed results/
    python main.py --demo     # guided walk-through: train one model live and follow one company (add --auto: no pauses)

The summary only reads the committed CSVs in results/metrics/; the demo refits one test year through matk and saves
nothing. All analysis lives in code/ (notebooks, matk).

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), generated and reviewed by the author.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "results" / "metrics"

MODELS = {  # order and names as in tables/tab5_us_test.tex
    "logit_palepu": "Palepu logit",
    "logit_l1": "L1 logit",
    "tree": "Decision tree",
    "rf": "Random forest",
    "ada": "AdaBoost",
    "hgb": "Gradient boosting",
    "hgb_palepu": "Gradient boosting, [P] only",
    "mlp": "Neural network",
}
TWO_BY_TWO = [  # (comparison in us_test_2x2.csv, label)
    ("hgb_palepu - logit_palepu", "Nonlinearity, Palepu variables (boosting [P] - logit [P])"),
    ("hgb - logit_l1", "Nonlinearity, full variables   (boosting - L1 logit)"),
    ("logit_l1 - logit_palepu", "Information, in the logit      (L1 logit - logit [P])"),
    ("hgb - hgb_palepu", "Information, in boosting       (boosting - boosting [P])"),
    ("hgb - hgb_no_footprint", "Footprint ablation             (boosting - boosting without [F])"),
]


def ci(est, lo, hi, d=3):
    return f"{est:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


def pct_ci(est, lo, hi):
    return f"{100 * est:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def table(rows, header):
    """Plain-text table: first column left-aligned, the rest right-aligned."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    fmt = lambda r: "  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    print(fmt(header))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt(r))


def section(title):
    print(f"\n{title}\n{'=' * len(title)}")


def summary():
    met = pd.read_csv(METRICS / "us_test_metrics.csv").set_index("model")
    boot = pd.read_csv(METRICS / "us_test_bootstrap.csv").set_index(["model", "metric"])
    topk = pd.read_csv(METRICS / "us_test_topk.csv")
    top5 = topk[(topk["cohort"] == "pooled") & (topk["frac"] == 0.05)].set_index("model")

    r = met.loc["rf"]
    section("US walk-forward test, cohorts 2021-2025")
    print(f"Firm-years: {int(r['n']):,}   Bids: {int(r['positives']):,}   Base rate: {100 * r['base_rate']:.1f}%")

    section("Model comparison (95% CI, firm-clustered bootstrap)")
    rows = []
    for m, name in MODELS.items():
        pr, roc, p5 = (boot.loc[(m, k)] for k in ("pr_auc", "roc_auc", "p_at_5"))
        rows.append([name, ci(pr["estimate"], pr["ci_low"], pr["ci_high"]),
                     ci(roc["estimate"], roc["ci_low"], roc["ci_high"]),
                     pct_ci(p5["estimate"], p5["ci_low"], p5["ci_high"]), f"{top5.loc[m, 'lift']:.2f}"])
    table(rows, ["Model", "PR-AUC", "ROC-AUC", "Top-5% hit rate", "Lift"])
    print("Top 5% taken within each cohort, pooled over 2021-2025; lift = hit rate / base rate.")

    section("Nonlinearity vs. information (paired PR-AUC differences)")
    two = pd.read_csv(METRICS / "us_test_2x2.csv").dropna(subset=["comparison"]).set_index("comparison")
    w = max(len(lab) for _, lab in TWO_BY_TWO)
    for comp, lab in TWO_BY_TWO:
        d = two.loc[comp]
        print(f"{lab.ljust(w)}  {d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  "
              f"share <= 0: {d['share_le_0']:.3f}")

    section("Swiss transfer test (indicative only)")
    ch = pd.read_csv(METRICS / "ch_transfer.csv")
    ch = ch[ch["sample"] == "Swiss 2014-2025"].set_index("model")
    for m, name in (("hgb_T", "Gradient boosting [T]"), ("logit_T", "Logit [T]")):
        x = ch.loc[m]
        print(f"{name.ljust(22)} ROC-AUC {ci(x['roc_auc'], x['roc_auc_lo'], x['roc_auc_hi'])}")
    x = ch.loc["hgb_T"]
    print(f"Swiss firm-years: {int(x['n']):,}, offers: {int(x['positives'])}. "
          "Models trained on US data only, transfer variables [T].")
    print("Indicative only: few offers, wide intervals. Aggregate results only (licensed LSEG data).")

    section("Outputs")
    figs = sorted(p.name for p in (ROOT / "figures").glob("*.pdf"))
    tabs = sorted(p.name for p in (ROOT / "tables").glob("*.tex"))
    print(f"Figures ({len(figs)}): figures/  " + ", ".join(figs))
    print(f"Tables  ({len(tabs)}): tables/   " + ", ".join(tabs))
    print("Metrics CSVs: results/metrics/   Dashboard: streamlit run app.py")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="skip the rerun, print the summary from results/")
    ap.add_argument("--demo", action="store_true", help="guided walk-through with a model trained live (code/matk/demo.py)")
    ap.add_argument("--auto", action="store_true", help="with --demo: run without waiting for Enter")
    args = ap.parse_args()
    if args.demo:
        sys.path.insert(0, str(ROOT / "code"))
        from matk import demo
        demo.run(auto=args.auto)
        return
    if not args.quick:
        subprocess.run([sys.executable, str(ROOT / "run_all.py")], cwd=ROOT, check=True)
    summary()


if __name__ == "__main__":
    main()
