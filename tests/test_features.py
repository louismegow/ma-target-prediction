"""Feature rules on small synthetic cases.

Author: Lou Megow (ADA 2026). AI assistance: Claude Code (Anthropic), reviewed by the author.
"""
import numpy as np
import pandas as pd

from matk import config, features


def test_debt_chain_uses_notes_tags_when_no_long_term_debt_tag():
    cols = ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligations",
            "ShortTermBorrowings"]
    v = pd.DataFrame([{c: np.nan for c in cols} | {"ConvertibleLongTermNotesPayable": 100.0, "SeniorLongTermNotes": 50.0}])
    for c in ["cik", "accession"]:
        v[c] = 1 if c == "cik" else "a"
    for c in ["Assets", "Liabilities", "LiabilitiesAndStockholdersEquity", "OperatingIncomeLoss", "AssetsCurrent",
              "LiabilitiesCurrent", "StockholdersEquity", "Revenues"]:
        v[c] = 1.0
    acc = features.accounting(v)
    assert acc.loc[0, "debt"] == 150.0 and acc.loc[0, "debt_missing"] == 0


def test_footprint_counts_only_filings_before_F():
    panel = pd.DataFrame({"fy_id": ["1:a"], "cik": [1], "F": [pd.Timestamp("2020-03-01")]})
    fil = pd.DataFrame({"cik": 1, "accession": ["x", "y", "z"], "form": ["SC 13D", "SC 13D", "SC 13D"],
                        "filing_date": pd.to_datetime(["2019-01-01", "2020-02-28", "2020-03-01"]),
                        "report_date": pd.NaT, "act": "34", "file_number": "005-1", "items": ""})
    ev = pd.DataFrame({"cik": pd.Series(dtype=int), "ann_date": pd.Series(dtype="datetime64[ns]"),
                       "resolution_date": pd.Series(dtype="datetime64[ns]"), "is_event": pd.Series(dtype=bool)})
    out = features.footprint(panel, fil, ev)
    assert out.loc[0, "activist_13d_12m"] == 1  # 2020-02-28 only: 2019-01-01 is too old, 2020-03-01 is F itself


def test_gr_mismatch_uses_previous_cohort_medians():
    p = pd.DataFrame({"cohort": [2012] * 3 + [2013] * 3,
                      "sales_growth": [0.0, 0.1, 0.2, 5.0, 5.0, 5.0],
                      "liquidity": [0.1, 0.2, 0.3, 0.0, 0.0, 0.0],
                      "leverage": [0.4, 0.5, 0.6, 0.9, 0.9, 0.9]})
    g = features.gr_mismatch(p)
    # 2013 rows: high growth, low liquidity, high leverage against 2012 medians (0.1, 0.2, 0.5) -> mismatch
    assert g.iloc[3:].eq(1).all()


def test_transfer_features_definitions():
    df = pd.DataFrame({"assets_usd": [2e6, 1e6], "assets": [100.0, 50.0], "liabilities": [60.0, 70.0],
                       "equity": [40.0, -20.0], "revenue": [110.0, 10.0], "revenue_prev": [100.0, 0.0],
                       "net_income": [5.0, -2.0], "cash_sti": [10.0, 5.0], "rnd": [np.nan, 1.0],
                       "capex": [4.0, 1.0], "cfo": [9.0, -1.0], "ppe": [30.0, 10.0], "dividends": [2.0, np.nan]})
    f = features.transfer_features(df)
    assert list(f.columns) == config.FEATURES_T
    assert np.isclose(f.loc[0, "log_assets"], np.log(2e6)) and np.isclose(f.loc[0, "sales_growth"], 0.1)
    assert np.isnan(f.loc[1, "sales_growth"])                          # prior revenue 0 -> undefined
    assert f.loc[0, "rnd_assets"] == 0 and f.loc[1, "div_payer"] == 0  # missing R&D / dividends -> 0
    assert f.loc[1, "neg_equity"] == 1 and f.loc[1, "loss"] == 1
    assert np.isclose(f.loc[1, "fcf_assets"], -2 / 50)


def test_swiss_name_normalisation():
    from matk import swiss
    assert swiss.ds_norm("Hügli Holding AG") == swiss.ds_norm("HUGLI HOLDING")
    assert swiss.ds_norm("Sulzer AG") == swiss.ds_norm("Sulzer 'R'")
    assert swiss.ds_norm("Absolute Invest AG") == swiss.ds_norm("Absolute Invest (Non-NASDAQ OTC)")
