"""Dashboard for the committed results: US test metrics, annual screens, company lookup, Swiss transfer.

    streamlit run app.py

Reads only committed files (results/metrics, results/predictions/predictions_us.parquet, data/processed/us_panel
and sec_company_meta, figures/*.png). No model is fitted here. No Swiss firm-level data (licensed LSEG data).

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), generated and reviewed by the author.
"""
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import precision_recall_curve

ROOT = Path(__file__).resolve().parent
METRICS = ROOT / "results" / "metrics"
FIGS = ROOT / "figures"
TEST_COHORTS = [2021, 2022, 2023, 2024, 2025]
BLUE, GREY, LIGHT = "#257de0", "#7a7f87", "#b8bcc2"

MODELS = {  # names as in tables/tab5_us_test.tex
    "rf": "Random forest",
    "logit_palepu": "Palepu logit",
    "logit_l1": "L1 logit",
    "tree": "Decision tree",
    "ada": "AdaBoost",
    "hgb": "Gradient boosting",
    "hgb_palepu": "Gradient boosting, [P] only",
    "mlp": "Neural network",
}
FEATURES = {  # column -> (label, format)
    "log_assets": ("Total assets ($m)", "assets"),
    "roa": ("Return on assets", "pct"),
    "sales_growth": ("Sales growth", "pct"),
    "liquidity": ("Cash / assets", "pct"),
    "leverage": ("Liabilities / assets", "pct"),
    "float_to_book": ("Public float / book equity", "x"),
    "fcf_assets": ("Free cash flow / assets", "pct"),
    "ind_bid_rate_12m": ("Industry bid rate, past 12m", "pct"),
}
DEFAULT_CIK = 1418091  # Twitter: FY2021 10-K filed 16 Feb 2022, Musk bid announced 25 Apr 2022

st.set_page_config(page_title="M&A target prediction", layout="wide")
st.markdown(f"""<style>
  h1, h2, h3 {{ font-weight: 600; color: #1f2933; }}
  [data-testid="stMetricValue"] {{ color: #1f2933; }}
  [data-testid="stMetric"] {{ border-left: 3px solid {BLUE}; padding-left: 0.8rem; }}
  .stTabs [aria-selected="true"] {{ color: {BLUE}; }}
</style>""", unsafe_allow_html=True)


# ---------- data ----------
@st.cache_data
def csv(name, **kw):
    return pd.read_csv(METRICS / name, **kw)


@st.cache_data
def predictions():
    return pd.read_parquet(ROOT / "results" / "predictions" / "predictions_us.parquet")


@st.cache_data
def firms():
    """Test firm-years with name, industry and the displayed features."""
    cols = ["fy_id", "cik", "cohort", "F", "E", "y_bid", "sic"] + list(FEATURES)
    pan = pd.read_parquet(ROOT / "data" / "processed" / "us_panel.parquet", columns=cols)
    pan = pan[pan["cohort"].isin(TEST_COHORTS)]
    meta = pd.read_parquet(ROOT / "data" / "processed" / "sec_company_meta.parquet",
                           columns=["cik", "name", "sic_description", "former_names"])
    return pan.merge(meta, on="cik", how="left")


def fmt(v, kind):
    if pd.isna(v):
        return "n/a"
    if kind == "assets":
        return f"{np.exp(v) / 1e6:,.0f}"
    if kind == "pct":
        return f"{100 * v:.1f}%"
    return f"{v:.2f}"


def ci(row, d=3, lo="ci_low", hi="ci_high", est="estimate"):
    return f"{row[est]:.{d}f} [{row[lo]:.{d}f}, {row[hi]:.{d}f}]"


def line_chart(df, x, y, series, colors, dashed=(), height=320, y_title=None, x_type="O"):
    """Altair lines, fixed colours per series (blue = selected model), tooltip on every point."""
    names = list(colors)
    enc_color = alt.Color(f"{series}:N", scale=alt.Scale(domain=names, range=[colors[n] for n in names]),
                          legend=alt.Legend(orient="bottom", title=None))
    dash = alt.condition(alt.FieldOneOfPredicate(field=series, oneOf=list(dashed)),
                         alt.value([4, 3]), alt.value([1, 0]))
    base = alt.Chart(df).encode(x=alt.X(f"{x}:{x_type}", title=None if x_type == "O" else x),
                                y=alt.Y(f"{y}:Q", title=y_title or y), color=enc_color, strokeDash=dash)
    return (base.mark_line(strokeWidth=2) + base.mark_point(size=40, filled=True, opacity=0.01)
            .encode(tooltip=[series, x, alt.Tooltip(f"{y}:Q", format=".3f")])).properties(height=height)


# ---------- header ----------
st.title("Predicting US takeover targets from public filings")
st.caption("US 10-K firm-years 2012-2025 from SEC EDGAR; label: a takeover bid announced within 12 months after "
           "the 10-K filing. Walk-forward test on the 2021-2025 cohorts. Swiss transfer test on licensed LSEG data.")

tab_over, tab_screen, tab_firm, tab_ch, tab_how = st.tabs(
    ["Overview", "Annual screen", "Company lookup", "Switzerland", "How it works"])

met = csv("us_test_metrics.csv").set_index("model")
boot = csv("us_test_bootstrap.csv").set_index(["model", "metric"])
topk = csv("us_test_topk.csv", dtype={"cohort": str})
top5 = topk[(topk["cohort"] == "pooled") & (topk["frac"] == 0.05)].set_index("model")

# ---------- Overview ----------
with tab_over:
    rf, pal = met.loc["rf"], met.loc["logit_palepu"]
    c = st.columns(5)
    c[0].metric("Test firm-years, 2021-2025", f"{int(rf['n']):,}")
    c[1].metric("Bids", f"{int(rf['positives']):,}", help="Takeover bid announced within 12 months of the 10-K")
    c[2].metric("Base rate", f"{100 * rf['base_rate']:.1f}%")
    c[3].metric("PR-AUC, random forest", f"{rf['pr_auc']:.3f}",
                f"{rf['pr_auc'] - pal['pr_auc']:+.3f} vs Palepu logit ({pal['pr_auc']:.3f})")
    c[4].metric("Top-5% hit rate, random forest", f"{100 * top5.loc['rf', 'precision']:.1f}%",
                f"lift {top5.loc['rf', 'lift']:.2f} (Palepu {top5.loc['logit_palepu', 'lift']:.2f})")

    st.subheader("All models")
    rows = []
    for m, name in MODELS.items():
        rows.append({"Model": name, "PR-AUC [95% CI]": ci(boot.loc[(m, "pr_auc")]),
                     "ROC-AUC [95% CI]": ci(boot.loc[(m, "roc_auc")]),
                     "Top-5% hit rate": f"{100 * top5.loc[m, 'precision']:.1f}%",
                     "Lift": f"{top5.loc[m, 'lift']:.2f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("95% CIs from a firm-clustered bootstrap (B = 1000). Top 5% taken within each cohort, pooled; "
               "lift = hit rate / base rate.")

    model = st.selectbox("Model for the charts", list(MODELS), format_func=MODELS.get, key="over_model")
    left, right = st.columns(2)
    with left:
        st.subheader("Precision-recall curve")
        pred = predictions()
        curves = []
        for m in dict.fromkeys([model, "logit_palepu"]):
            d = pred[pred["model"] == m]
            p, r, _ = precision_recall_curve(d["y_bid"], d["score"])
            step = max(1, len(p) // 400)
            curves.append(pd.DataFrame({"recall": r[::step], "precision": p[::step], "series": MODELS[m]}))
        base = met.loc[model, "base_rate"]
        curves.append(pd.DataFrame({"recall": [0, 1], "precision": [base, base], "series": "Base rate"}))
        cdf = pd.concat(curves)
        colors = {MODELS[model]: BLUE, "Palepu logit": GREY, "Base rate": LIGHT}
        st.altair_chart(line_chart(cdf, "recall", "precision", "series", colors, dashed=["Base rate"],
                                   y_title="precision", x_type="Q"), width="stretch")
        st.caption("All test cohorts pooled, computed from the stored out-of-sample scores.")
    with right:
        st.subheader("PR-AUC by test cohort")
        pc = csv("us_test_per_cohort.csv").set_index("model")
        long = pc.loc[list(dict.fromkeys([model, "logit_palepu", "base rate"]))].rename(
            index={**MODELS, "base rate": "Base rate"}).reset_index(names="series").melt(
            id_vars="series", var_name="cohort", value_name="PR-AUC")
        st.altair_chart(line_chart(long, "cohort", "PR-AUC", "series", colors, dashed=["Base rate"],
                                   y_title="PR-AUC"), width="stretch")
        st.caption("A random ranking has PR-AUC equal to the cohort base rate.")

    st.subheader("Nonlinearity vs. information")
    two = csv("us_test_2x2.csv")
    est = two.dropna(subset=["model"]).set_index(["model", "metric"])
    g = lambda m: ci(est.loc[(m, "pr_auc")])
    a, b = st.columns([2, 3])
    a.dataframe(pd.DataFrame({"Palepu variables [P]": [g("logit_palepu"), g("hgb_palepu")],
                              "Full variables": [g("logit_l1"), g("hgb")]},
                             index=["Logit", "Gradient boosting"]), width="stretch")
    labels = {"hgb_palepu - logit_palepu": "Nonlinearity, Palepu variables",
              "hgb - logit_l1": "Nonlinearity, full variables",
              "logit_l1 - logit_palepu": "Information, in the logit",
              "hgb - hgb_palepu": "Information, in boosting",
              "hgb - hgb_no_footprint": "EDGAR footprint ablation"}
    diffs = two.dropna(subset=["comparison"]).set_index("comparison").loc[list(labels)]
    b.dataframe(pd.DataFrame({"Comparison": [labels[k] for k in diffs.index], "Models": diffs.index,
                              "PR-AUC difference [95% CI]": [ci(r, est="diff") for _, r in diffs.iterrows()],
                              "Share of draws <= 0": diffs["share_le_0"].round(3).to_numpy()}),
                hide_index=True, width="stretch")
    st.caption("Test PR-AUC [95% CI]; differences are paired over the same bootstrap draws. [P] = the eight "
               "Palepu-style variables; [F] = EDGAR footprint variables.")

# ---------- Annual screen ----------
with tab_screen:
    st.caption("Past test years only. These are out-of-sample scores from models trained on earlier cohorts "
               "(one-year embargo). There are no current or future predictions here.")
    a, b = st.columns(2)
    year = a.selectbox("Test year (10-K filing year)", TEST_COHORTS, index=len(TEST_COHORTS) - 1)
    model = b.selectbox("Model", list(MODELS), format_func=MODELS.get, key="screen_model")
    pred, fy = predictions(), firms()
    d = pred[(pred["model"] == model) & (pred["cohort"] == year)].merge(
        fy[["fy_id", "name", "sic", "sic_description", "F"]], on="fy_id", how="left")
    stats = topk[(topk["model"] == model) & (topk["cohort"] == str(year)) & (topk["frac"] == 0.05)].iloc[0]
    k = int(stats["k"])
    d = d.sort_values(["score", "name"], ascending=[False, True]).reset_index(drop=True)
    ties = (d["score"] == d.loc[k - 1, "score"]).sum() > (d.loc[:k - 1, "score"] == d.loc[k - 1, "score"]).sum()

    c = st.columns(4)
    c[0].metric("Firms in cohort", f"{int(stats['n']):,}")
    c[1].metric("Screened (top 5%)", f"{k}")
    c[2].metric("Hit rate in top 5%", f"{100 * stats['precision']:.1f}%",
                f"base rate {100 * stats['positives'] / stats['n']:.1f}%", delta_color="off")
    c[3].metric("Lift", f"{stats['lift']:.2f}")

    top = d.head(k)
    st.dataframe(pd.DataFrame({
        "Rank": np.arange(1, k + 1), "Company": top["name"], "CIK": top["cik"].astype(str),
        "Industry (SIC)": top["sic_description"].fillna("") + " (" + top["sic"].astype(str) + ")",
        "10-K filed": top["F"].dt.date, "Score": top["score"].round(3),
        "Bid within 12 months": np.where(top["y_bid"] == 1, "Yes", "No")}),
        hide_index=True, width="stretch", height=500)
    note = (" Several firms tie at the cut-off score; the hit rate and lift give them fractional credit, so the "
            "list order among them is arbitrary." if ties else "")
    st.caption("Score = model output; for the random forest, AdaBoost and gradient boosting it ranks firms but is "
               "not a calibrated probability." + note)

# ---------- Company lookup ----------
with tab_firm:
    fy = firms()
    names = fy.drop_duplicates("cik").set_index("cik")["name"].fillna("")
    q = st.text_input("Search by company name or CIK", value="Twitter")
    qs = q.strip()
    if qs.isdigit():
        hits = names[names.index == int(qs)]
    else:
        former = fy.drop_duplicates("cik").set_index("cik")["former_names"].fillna("")
        mask = names.str.contains(qs, case=False, regex=False) | former.str.contains(qs, case=False, regex=False)
        hits = names[mask]
    if hits.empty:
        st.info("No firm with a test-period 10-K (2021-2025) matches this search.")
    else:
        opts = list(hits.index)
        cik = st.selectbox("Company", opts, index=opts.index(DEFAULT_CIK) if DEFAULT_CIK in opts else 0,
                           format_func=lambda c: f"{names[c]} (CIK {c})")
        model = st.selectbox("Model", list(MODELS), format_func=MODELS.get, key="firm_model")
        pred = predictions()
        pm = pred[pred["model"] == model].copy()
        pm["pctile"] = pm.groupby("cohort")["score"].rank(pct=True, method="average")
        mine = pm[pm["cik"] == cik].merge(fy[["fy_id", "F", "E"]], on="fy_id").sort_values("cohort")
        st.dataframe(pd.DataFrame({
            "Test year": mine["cohort"].astype(str), "10-K filed": mine["F"].dt.date,
            "Fiscal year end": mine["E"].dt.date, "Score": mine["score"].round(3),
            "Percentile in cohort": (100 * mine["pctile"]).round(1),
            "In top 5%": np.where(mine["pctile"] > 0.95, "Yes", "No"),
            "Bid within 12 months": np.where(mine["y_bid"] == 1, "Yes", "No")}),
            hide_index=True, width="stretch")

        years = mine["cohort"].tolist()
        default = years.index(max(mine.loc[mine["y_bid"] == 1, "cohort"], default=years[-1]))
        yr = st.selectbox("Features for test year", years, index=default)
        row = fy[(fy["cik"] == cik) & (fy["cohort"] == yr)].iloc[0]
        cohort = fy[fy["cohort"] == yr]
        st.dataframe(pd.DataFrame({
            "Feature": [lab for lab, _ in FEATURES.values()],
            "Firm": [fmt(row[c], kind) for c, (_, kind) in FEATURES.items()],
            "Cohort median": [fmt(cohort[c].median(), kind) for c, (_, kind) in FEATURES.items()],
            "Firm percentile": [f"{100 * (cohort[c] < row[c]).mean():.0f}" if pd.notna(row[c]) else "n/a"
                                for c in FEATURES]}),
            hide_index=True, width="stretch")
        st.caption(f"{row['name']}, {row['sic_description']} (SIC {row['sic']}). Features as of the 10-K filed "
                   f"{row['F'].date()}, eight readable variables; the full-variable models "
                   "use 39. Test year = calendar year of the 10-K filing.")
        if cik == DEFAULT_CIK:
            st.caption("Example: Twitter's FY2021 10-K was filed on 16 Feb 2022 (test year 2022); Elon Musk's "
                       "bid was announced on 25 Apr 2022. None of the eight models ranks it in the top 5% of its "
                       "2022 cohort (closest: Palepu logit, 94th percentile), so it is a miss.")

# ---------- Switzerland ----------
with tab_ch:
    st.info("Indicative only: 29 offers in 1,646 Swiss firm-years, so intervals are wide. The Swiss data are "
            "licensed (LSEG Datastream/Worldscope) and may not be redistributed, so this page shows aggregate "
            "results only, no firm-level data or scores.")
    ch = csv("ch_transfer.csv")
    full = ch[ch["sample"] == "Swiss 2014-2025"].set_index("model")
    c = st.columns(4)
    c[0].metric("ROC-AUC, gradient boosting [T]", f"{full.loc['hgb_T', 'roc_auc']:.3f}",
                f"95% CI {full.loc['hgb_T', 'roc_auc_lo']:.3f}-{full.loc['hgb_T', 'roc_auc_hi']:.3f}",
                delta_color="off")
    c[1].metric("ROC-AUC, logit [T]", f"{full.loc['logit_T', 'roc_auc']:.3f}",
                f"95% CI {full.loc['logit_T', 'roc_auc_lo']:.3f}-{full.loc['logit_T', 'roc_auc_hi']:.3f}",
                delta_color="off")
    c[2].metric("Offers", f"{int(full.loc['hgb_T', 'positives'])}")
    c[3].metric("Base rate", f"{100 * full.loc['hgb_T', 'base_rate']:.1f}%")

    st.subheader("Transfer results by sample")
    st.dataframe(pd.DataFrame({
        "Sample": ch["sample"], "Model": ch["model"].map({"hgb_T": "Gradient boosting [T]", "logit_T": "Logit [T]"}),
        "Firm-years": ch["n"], "Offers": ch["positives"],
        "ROC-AUC [95% CI]": [ci(r, lo="roc_auc_lo", hi="roc_auc_hi", est="roc_auc") for _, r in ch.iterrows()],
        "PR-AUC [95% CI]": [ci(r, lo="pr_auc_lo", hi="pr_auc_hi", est="pr_auc") for _, r in ch.iterrows()],
        "Top-10% lift": ch["lift_top"].round(2)}), hide_index=True, width="stretch")
    bt = csv("ch_transfer_bootstrap.csv")
    bt = bt[(bt["model"] == "hgb_T") & (bt["metric"] == "roc_auc")]
    st.caption("Models trained on US firm-years with the 12 transfer variables [T] only, applied unchanged to "
               "Swiss firms. ROC-AUC gain of boosting over the logit: " + "; ".join(
                   f"{r['sample']}: {r['diff_vs_logit_T']:+.3f} [{r['diff_ci_low']:+.3f}, {r['diff_ci_high']:+.3f}]"
                   for _, r in bt.iterrows()) + ".")

    a, b = st.columns(2)
    with a:
        st.subheader("Offers per cohort")
        br = csv("ch_base_rate_by_cohort.csv")
        chart = alt.Chart(br).mark_bar(color=BLUE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("cohort:O", title=None), y=alt.Y("events:Q", title="offers"),
            tooltip=["cohort", "firm_years", "events", alt.Tooltip("rate_pct", title="rate (%)")])
        st.altair_chart(chart.properties(height=300), width="stretch")
    with b:
        st.subheader("Transfer test (figure 7)")
        st.image(str(FIGS / "fig7_transfer.png"), width="stretch")

    st.subheader("Single-variable ROC-AUC, US development vs. Switzerland")
    fa = csv("ch_feature_auc.csv", index_col=0)
    st.dataframe(pd.DataFrame({"Variable": fa.index, "US dev AUC": fa["us_dev_auc"].round(3),
                               "Swiss AUC": fa["ch_auc"].round(3), "US median": fa["us_median"].round(3),
                               "Swiss median": fa["ch_median"].round(3),
                               "Same direction": np.where(fa["same_direction"], "Yes", "No")}),
                 hide_index=True, width="stretch")

# ---------- How it works ----------
with tab_how:
    st.graphviz_chart(f"""digraph {{
        rankdir=LR; bgcolor="transparent";
        node [shape=box, style="rounded,filled", fillcolor="#f3f4f6", color="#c4c8ce", fontname="Helvetica",
              fontsize=11, margin="0.2,0.1"];
        edge [color="{GREY}"];
        sec [label="SEC EDGAR\\n10-K filings 2012-2025"];
        lab [label="Labels\\nbid within 12 months\\n(tender, merger proxy, 13E-3)"];
        feat [label="Features\\naccounting ratios, float,\\npast events, EDGAR footprint"];
        mod [label="8 models\\nlogit, tree, forest,\\nboosting, neural net"];
        test [label="Walk-forward test\\ncohorts 2021-2025", fillcolor="#e3eefb", color="{BLUE}"];
        ch [label="Swiss transfer\\n(LSEG, aggregate only)"];
        sec -> lab -> feat -> mod -> test; mod -> ch;
    }}""", width="stretch")
    st.markdown(
        "Each firm-year is one 10-K annual report filed with the SEC between 2012 and 2025; the cohort is the "
        "calendar year of the filing. The label is 1 if a takeover bid for the firm is announced within 12 months "
        "after the filing, detected from EDGAR deal filings (tender offers, merger proxies, going-private "
        "schedules) and checked by hand on a sample. Features use only information available on the filing date: "
        "Palepu-style accounting ratios, public float, past bid activity in the industry and EDGAR filing "
        "footprint such as 13D and 13G stakes. For each test year 2021-2025, the eight models are trained on "
        "all earlier cohorts with a one-year gap, so every score shown here is out of sample. The US models are "
        "then applied unchanged to Swiss listed firms as a transfer test.")
