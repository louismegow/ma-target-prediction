# Results report: US test 2021–2025, evaluation, Swiss transfer

*13 Dec 2026. Follows `docs/run_report.md` (pre-test, 10 Dec). Hyperparameters frozen at commit `0b57790`
(`results/cv/selected_params.json`, sha256 `0315a0c5…`, asserted in notebooks 05, 05b and 06). Test scored in
`2351e19` (the run started from 453c8a6 plus the uncommitted `walk_forward` code, committed right after; the
run metadata records 453c8a6). Evaluation `40639a7`. Swiss panel `e975b39`. Swiss transfer: notebook 06 (13 Dec).*

## 1. Verification

Four independent review agents (13 Dec) checked the code, the data, the test results and the Swiss panel.
- **No leakage, label or split bug found.** Labels recomputed by brute force on all 42,811 firm-years (0 mismatches);
  stage 03 rerun gives identical `us_panel`/`us_events`; `test_leakage` passes; 33/33 well-known targets have
  `y_bid = 1` in the right firm-year; 38 large acquirers have `y_bid = 0` (exception: AMD 2014, see §6).
- **Frozen parameters honoured.** `selected_params.json` is byte-identical to 0b57790; the re-run in 2351e19 changed
  only the `seconds` column of `cv_results.csv`.
- **Every committed US test number recomputed independently** from `predictions_us.parquet` (own ROC/AP/top-k code):
  all match to 1e-16; bootstrap CIs within Monte Carlo noise (≤ 0.004).
- **Refit on another machine** (Linux x86): 7 of 8 models identical; the random forest differs only by platform
  (PR-AUC 0.0779 → 0.0780, P@5% 73 → 74 hits). Cite the Mac run.
- **Swiss panel** rebuilt independently from the export: identical; scale (thousands → units), USD size and all 12
  transfer-feature formulas checked against the US side (0 mismatches on 42,811 US rows).

## 2. US test: all models (cohorts 2021–2025, 15,304 firm-years, 769 bids, base rate 5.02%)

Each model is refit per test year on cohorts ≤ Y − 2 (non-held-out firms) with its frozen parameters. 95% CIs from a
firm-clustered bootstrap (CIKs resampled, B = 1000); the PR-AUC difference against the Palepu logit uses the same
draws. Precision at the top k% is computed within each cohort, then pooled. Brier skill is against the constant training
base rate; class-weighted models are prior-corrected first.

| model | ROC-AUC [95% CI] | PR-AUC [95% CI] | PR-AUC − Palepu logit | P@1% | P@5% (lift) | P@10% | Brier skill | held-out firms PR-AUC / ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| logit_palepu | 0.544 [0.522, 0.565] | 0.059 [0.054, 0.066] | — | 0.059 | 0.072 (1.43×) | 0.069 | +0.000 | 0.055 / 0.521 |
| logit_l1 | 0.622 [0.604, 0.642] | 0.072 [0.066, 0.082] | +0.013 [+0.008, +0.021] | 0.085 | 0.081 (1.61×) | 0.084 | +0.004 | 0.069 / 0.627 |
| tree | 0.597 [0.577, 0.617] | 0.063 [0.058, 0.070] | +0.004 [−0.002, +0.010] | 0.065 | 0.068 (1.36×) | 0.063 | −0.001 | 0.062 / 0.608 |
| **rf** | **0.643 [0.625, 0.662]** | **0.078 [0.071, 0.088]** | **+0.019 [+0.012, +0.027]** | 0.098 | **0.095 (1.90×)** | 0.088 | −0.011 | 0.083 / 0.676 |
| ada | 0.632 [0.615, 0.651] | 0.073 [0.067, 0.082] | +0.014 [+0.008, +0.021] | 0.065 | 0.078 (1.56×) | 0.081 | −0.789 | 0.075 / 0.648 |
| hgb | 0.627 [0.609, 0.646] | 0.072 [0.066, 0.080] | +0.012 [+0.006, +0.019] | 0.092 | 0.077 (1.53×) | 0.082 | +0.006 | 0.081 / 0.665 |
| hgb_palepu | 0.619 [0.601, 0.640] | 0.070 [0.063, 0.079] | +0.011 [+0.004, +0.017] | 0.065 | 0.077 (1.53×) | 0.074 | +0.007 | 0.072 / 0.635 |
| mlp | 0.591 [0.569, 0.611] | 0.066 [0.060, 0.074] | +0.006 [+0.000, +0.013] | 0.078 | 0.071 (1.40×) | 0.071 | −0.037 | 0.057 / 0.547 |

Held-out firms: 3,004 firm-years, 147 bids (base rate 4.89%). Never used in any training fold.

**Reading.**
- Every model ranks above chance in every test year. The random forest is best on every ranking metric, as it was in
  development (dev PR-AUC 0.101 → test 0.078; the test years have a lower base rate, 5.0% vs 5.5%).
- The top-5% screen of the random forest contains 1.9× as many future targets as a random pick (73 hits in 765
  flagged firm-years over five years). The Palepu logit: 1.43×.
- On PR-AUC, logit_l1, rf, ada, hgb and hgb_palepu beat the Palepu logit with paired CIs that exclude zero (the MLP is
  borderline, the tree is not). On ROC-AUC all seven do.
- Results hold for firms the models never saw (held-out firms): rf 0.083, hgb 0.081 PR-AUC.
- Calibration: the logits and HGB (prior-corrected) are roughly calibrated; AdaBoost's scores are not probabilities
  (Brier skill −0.79) and the balanced random forest is slightly over-confident (−0.011). Ranking is unaffected.

## 3. Where does the gain come from? (2×2, Table 5c)

| | Palepu variables [P] | Full variables |
|---|---|---|
| Logit | 0.059 [0.054, 0.066] | 0.072 [0.066, 0.082] |
| Boosting (HGB) | 0.070 [0.063, 0.079] | 0.072 [0.066, 0.080] |
| HGB without footprint [F] | | 0.075 [0.068, 0.084] |

Paired PR-AUC differences: nonlinearity with Palepu variables (hgb_palepu − logit_palepu) +0.011 [+0.004, +0.017];
more information in a logit (logit_l1 − logit_palepu) +0.013 [+0.008, +0.021]; nonlinearity on top of full
information (hgb − logit_l1) −0.001 [−0.008, +0.005]; more information in boosting (hgb − hgb_palepu) +0.002
[−0.004, +0.008]; footprint (hgb − hgb without [F]) −0.003 [−0.008, +0.001].

**Reading.** Either nonlinearity or a richer feature set lifts the Palepu logit by about the same amount, but the
two gains do not add up: once one is there, the other adds nothing measurable. The EDGAR footprint features
(blockholders, activists, proxy fights, executive turnover, late filings) add nothing out of sample, although
`block_13g_12m` has the highest univariate dev AUC (0.57). A clean null result for the originality hypothesis.

## 4. Stability, subsets, robustness

PR-AUC per test year (base rate): 2021 4.4%, 2022 4.4%, 2023 5.2%, 2024 4.8%, 2025 6.5%. Every model is above the
base rate in every year; the random forest (0.074–0.105) is the best model in 4 of the 5 years (2023: L1-logit).

| run | model | n | bids | PR-AUC [95% CI] | P@5% | lift@5% |
|---|---|---|---|---|---|---|
| main (y_bid) | logit_palepu | 15,304 | 769 | 0.059 [0.054, 0.066] | 0.072 | 1.43 |
| main (y_bid) | hgb | 15,304 | 769 | 0.072 [0.066, 0.080] | 0.077 | 1.53 |
| R1 y_completed, embargo 2 | logit_palepu | 15,282 | 659 | 0.051 [0.046, 0.059] | 0.059 | 1.37 |
| R1 y_completed, embargo 2 | hgb | 15,282 | 659 | 0.068 [0.062, 0.077] | 0.082 | 1.91 |
| R2 float ≥ USD 100m | logit_palepu | 11,390 | 582 | 0.064 [0.057, 0.074] | 0.065 | 1.27 |
| R2 float ≥ USD 100m | hgb | 11,390 | 582 | 0.075 [0.066, 0.086] | 0.088 | 1.72 |

The HGB advantage over the Palepu logit holds for completed deals and for larger firms.

What drives the predictions (permutation importance of HGB, drop in test PR-AUC, mean over the 5 years): firm age,
float/assets (a Q proxy), size, 3-year ROA, public float, debt, sales growth, R&D, 5% blockholders. All drops are
small (≤ 0.005): the signal is spread over many weak variables.

## 5. Swiss transfer (notebook 06)

A model trained on US firms only, with the 12 transfer features [T] (size in USD, ROA, sales growth, liquidity,
leverage, loss, negative equity, R&D, capex, free cash flow, PP&E, dividend payer), scores SIX-listed Swiss
non-financial firms. Swiss cohort Y is scored by the US model trained on US cohorts ≤ Y − 2 (non-held-out firms).
`hgb_T` reuses the frozen `hgb` parameters, `logit_T` is the unpenalised logit. Swiss cohorts 2012–2013 have no US
training cohort and are not scored (fixed by design, before any Swiss result). CIs: firm-clustered bootstrap over
ISINs, B = 1000. Precision at the top 10% of each cohort.

**Swiss panel fixes (13 Dec, from the data review; label/sample rules, not tuned on results):**
- "No earlier offer" filter replaced by "listed at F" (as on the US side, firms that stay listed after a failed,
  partial or mandatory offer stay in the sample; it also fixed a bug that could drop a second offer's positive).
- In play until 9 months after the offer, or until delisting if the target is delisted within 24 months.
- LifeWatch 2016 added (SIX-listed; the export has only its Frankfurt line): `config.CH_PRIMARY_OVERRIDE`.
- Poenina 2021 added: statutory merger with Burkhalter, announced 19 Jan 2022 (ad hoc release), not on takeover.ch
  (`config.CH_STATUTORY_MERGERS`; the SER cross-check of §6.1).
- Panel: 1,893 → 1,940 firm-years, 180 → 182 firms, 33 → 35 offers (29 in the scored cohorts 2014–2025).

| sample | model | firm-years | offers | base rate | ROC-AUC [95% CI] | PR-AUC [95% CI] | P@10% (hits / flagged) | lift@10% |
|---|---|---|---|---|---|---|---|---|
| Swiss 2014–2025 | logit_T | 1,646 | 29 | 1.76% | 0.474 [0.337, 0.616] | 0.024 [0.013, 0.055] | 0.012 (2 / 163) | 0.70 |
| Swiss 2014–2025 | **hgb_T** | 1,646 | 29 | 1.76% | **0.683 [0.590, 0.770]** | 0.032 [0.020, 0.055] | 0.025 (4 / 163) | 1.39 |
| Swiss 2021–2025 | logit_T | 691 | 13 | 1.88% | 0.514 [0.305, 0.722] | 0.027 [0.012, 0.062] | 0.015 (1 / 68) | 0.78 |
| Swiss 2021–2025 | hgb_T | 691 | 13 | 1.88% | 0.727 [0.589, 0.849] | 0.045 [0.023, 0.102] | 0.029 (2 / 68) | 1.56 |

Paired, 2014–2025: hgb_T − logit_T ROC-AUC +0.208 [+0.058, +0.361]; PR-AUC +0.008 [−0.023, +0.027].
Before the panel fixes (27 offers): hgb_T ROC-AUC 0.705 [0.617, 0.792], logit_T 0.477. The conclusion is the same.

Same [T] models on the US test (for the decomposition): logit_T PR-AUC 0.061 / ROC-AUC 0.568; hgb_T 0.072 / 0.620,
equal to the full-feature `hgb` (0.072 / 0.627). On the US test, the 12 accounting variables carry all of HGB's
signal.

**Reading.**
- The nonlinear US model transfers in ranking: on Swiss firms its ROC-AUC (0.68) is at least as high as on US firms
  (0.62), and the CI excludes 0.5. The linear logit does not transfer (0.47).
- Univariate signals differ between the countries (`results/metrics/ch_feature_auc.csv`): Swiss targets have
  clearly lower ROA and growth and higher leverage (AUC 0.37, 0.41, 0.64), and size points the other way (US 0.52,
  CH 0.44). A logit with one global slope per variable suffers from such differences; trees use thresholds that
  hold in both.
- With 29 Swiss offers the CIs are wide: the test rules out a complete transfer failure for HGB, but it cannot pin
  down the size of the gain. Precision rests on 2–4 hits, so the Swiss top-k numbers are illustrative only.
- Per-firm Swiss scores stay local (`data/processed/ch_scores.parquet`, gitignored) until CEDIF confirms what the
  LSEG licence allows; committed outputs are aggregates.

## 6. Open issues for the paper (from the reviews)

- Label noise: 22% of sampled event labels wrong as sampled (Table 2). The rules fixed the error sources found;
  some acquirer-side cases remain (Charter 2015, Leidos 2016, Nielsen 2015, AMD 2014 tender, VMware 2019). Post-hoc
  sensitivity planned (clearly labelled post-hoc): drop tender clusters without a subject 14D-9 (mini-tenders) and
  keep post-completion firm-years of firms that stayed public (exchange transfers counted as completion).
- Some test-cohort labels were hand-corrected after the validation sample (AspenTech 2021, Linde 2022, Nixxy 2023,
  TechTarget 2024, plus the SPAC and holdco rules): disclose.
- Bid-rate features are biased low in cohort 2012 (universe needs a 10-K ≥ June 2011); training rows only.
- PP&E coverage drops from ~0.96 (2012–2019) to 0.83–0.88 (2021–2025).
- Evaluation code (fixed 14 Dec, no headline number changed): notebook 05 no longer overwrites the frozen
  parameters (a rerun checks that it reproduces them byte for byte, `reproduces_freeze` in run_meta); raw Brier is
  reported next to the prior-corrected one (raw Brier skill: rf −1.08, hgb −3.01, ada −0.79); permutation importance
  uses 10 repeats (ranking correlation with the 5-repeat run 0.99); held-out flags in `predictions_us_extra.parquet`
  fixed; run_meta marks runs from uncommitted code with `+dirty`. The final run must come from a committed tree.
- Full rerun on the Mac (14 Dec, 377 s for stages 02–06): data files byte-identical, all test predictions identical,
  Swiss panel and scores identical to the 13 Dec Linux run. Swiss robustness without mandatory offers added:
  hgb_T ROC-AUC 0.665 [0.577, 0.755] (27 offers), paired difference vs. logit_T +0.211 [+0.053, +0.374].
- R2 restricts training and test to float ≥ USD 100m; the §8.4 subset (test only) is a different number (0.071 vs
  0.075 for HGB): label both clearly.
- Swiss: 4 of the 35 offers are mandatory offers (robustness without them); Actelion 2017 is missing from the export;
  Worldscope values may be restated (US: first-reported); the Swiss size filter uses total market cap, not float.
- Random-forest scores are not bit-identical across platforms (Mac arm64 vs Linux x86); cite the Mac run.
- Tuning used labels observed up to about March 2021 (90-day buffer, S-4 screen 60 days ahead), not end-2020.
