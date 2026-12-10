# Run report: US labels → features → tuning (stopped before the test)

*10 Dec 2026. Stopped after committing `results/cv/selected_params.json` at commit `0b57790`. No test cohort
(2021–2025) has been scored. Cohort 2020 was never used (embargo).*

## Stop conditions

| Condition | Result |
|---|---|
| A cohort's base rate outside 1.5–8% | **No**: 4.41–6.54% (asserted in stage 03) |
| A held-out firm in any training fold | **No**: asserted in `splits._check` for every dev and walk-forward fold, and again in stage 05 |
| A feature using data dated on or after F | **No** for every filing- or event-based feature (brute-force test, see the checklist). Accounting values come from the 10-K filed *at* F by design (judgment call 10) |
| A [P] variable below 80% coverage | **No**: the lowest is gr_mismatch at 85.8% (asserted in stage 03) |
| Runtime blow-up | **No**: 452 fits in about 2 min; no §10 cut-lines applied |

## Sample

Waterfall (firm-years, firms and events assigned after each filter):

| step | firm_years | firms | events_assigned | firm_years_removed |
|---|---|---|---|---|
| original 10-Ks | 119,861 |  |  | 0 |
| catch-up 10-Ks removed | 118,275 | 14,436 | 3,979 | 1,586 |
| operating entity | 118,130 | 14,425 | 3,979 | 145 |
| SIC code present | 116,704 | 14,216 | 3,956 | 1,426 |
| not financial (SIC 6000-6999) | 87,676 | 10,280 | 2,942 | 29,028 |
| not a shell (SIC 9995) | 87,615 | 10,266 | 2,941 | 61 |
| not a SPAC shell (trust account) | 86,834 | 10,134 | 2,938 | 781 |
| XBRL assets > 0 | 68,244 | 9,743 | 2,702 | 18,590 |
| public float >= USD 10m | 49,230 | 7,079 | 2,383 | 19,014 |
| not in play | 48,411 | 7,035 | 2,365 | 819 |
| not after completion | 47,319 | 6,971 | 2,309 | 1,092 |
| window observable | 44,361 | 6,847 | 2,205 | 2,958 |
| cohorts 2012-2025 | 42,811 | 6,810 | 2,179 | 1,550 |

Base rate per cohort (42,811 firm-years, 2,179 events):

| cohort | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| firm_years | 3,199 | 3,064 | 3,105 | 3,192 | 3,111 | 2,959 | 2,978 | 2,974 | 2,925 | 2,994 | 3,355 | 3,247 | 3,063 | 2,645 |
| events | 162 | 150 | 156 | 164 | 190 | 163 | 145 | 151 | 129 | 133 | 148 | 169 | 146 | 173 |
| rate_pct | 5.06 | 4.90 | 5.02 | 5.14 | 6.11 | 5.51 | 4.87 | 5.08 | 4.41 | 4.44 | 4.41 | 5.20 | 4.77 | 6.54 |

## Features

Sets: P = Palepu benchmark (8), T = US→Swiss transfer (7), full = all 39 below. Winsorized = clipped at the
training fold's 1% and 99% quantiles inside the pipeline.

| feature | set | winsorized | definition |
|---|---|---|---|
| log_assets | P,T | yes | ln(total assets) from the 10-K filed at F (Assets → LiabilitiesAndStockholdersEquity) |
| roa | P,T | yes | net income / assets (NetIncomeLoss → ProfitLoss → …AvailableToCommonStockholdersBasic) |
| sales_growth | P,T | yes | revenue / prior-year revenue from the same 10-K − 1 (max over revenue tags; NaN if prior ≤ 0) |
| liquidity | P,T | yes | (cash + short-term investments) / assets |
| leverage | P,T | yes | total liabilities / assets (Liabilities, else L&SE − equity incl. NCI) |
| gr_mismatch | P |  | 1 if (growth, liquidity, leverage) = (high, low, high) or (low, high, low) vs the previous cohort's medians; NaN if a component is missing |
| float_to_book | P | yes | public float / book equity (NaN if equity ≤ 0) |
| ind_bid_rate_12m | P | yes | other non-financial firms' deal clusters (first document in [F−365 d, F)) / their 10-Ks in that window, same SIC2 |
| log_float |  | yes | ln(public float from the 10-K cover, after the §5.4 sanity rules) |
| roa_3y |  | yes | mean ROA over this and up to two earlier 10-Ks of the firm |
| debt_assets |  | yes | (long-term debt chain + short-term borrowings) / assets |
| debt_missing |  |  | 1 if no long-term debt tag at all |
| neg_equity | T |  | 1 if book equity ≤ 0 |
| float_to_assets |  | yes | public float / assets (Q proxy) |
| fcf_assets |  | yes | (operating cash flow − capex) / assets |
| rnd_assets |  | yes | R&D expense / assets (0 if not reported) |
| rnd_missing |  |  | 1 if no R&D tag |
| capex_assets |  | yes | capex / assets |
| ppe_assets |  | yes | net PP&E / assets |
| div_payer |  |  | 1 if dividends paid > 0 |
| loss | T |  | 1 if net income < 0 |
| op_income_is_pretax |  |  | 1 if operating income fell back to the pretax-income tag |
| log_age |  | yes | ln(1 + years since the firm's first EDGAR filing) (EDGAR starts mid-1990s: truncated) |
| mkt_bid_rate_12m |  | yes | as ind_bid_rate_12m, all non-financial industries |
| prior_bid_3y |  |  | 1 if the firm had an event announced in [F−3y, F) and resolved before F |
| block_13g_12m |  |  | log1p(# subject-side SC 13G/13G/A and SCHEDULE 13G/13G/A in [F−365 d, F)) |
| activist_13d_12m |  |  | # original subject-side SC 13D / SCHEDULE 13D in [F−365 d, F) |
| proxy_fight_24m |  |  | 1 if any DFAN14A in [F−730 d, F) |
| exec_turnover_12m |  |  | # own 8-Ks with item 5.02 in [F−365 d, F) |
| late_filer_24m |  |  | 1 if any NT 10-K in [F−730 d, F) |
| sic_div_A |  |  | 1 if SIC division A (SIC2 01–09); current SIC from submissions |
| sic_div_B |  |  | 1 if SIC division B (SIC2 10–14); current SIC from submissions |
| sic_div_C |  |  | 1 if SIC division C (SIC2 15–17); current SIC from submissions |
| sic_div_D |  |  | 1 if SIC division D (SIC2 20–39); current SIC from submissions |
| sic_div_E |  |  | 1 if SIC division E (SIC2 40–49); current SIC from submissions |
| sic_div_F |  |  | 1 if SIC division F (SIC2 50–51); current SIC from submissions |
| sic_div_G |  |  | 1 if SIC division G (SIC2 52–59); current SIC from submissions |
| sic_div_I |  |  | 1 if SIC division I (SIC2 70–89); current SIC from submissions |
| sic_div_J |  |  | 1 if SIC division J (SIC2 91–99); current SIC from submissions |

## Coverage (share of firm-years with a value, by cohort)

| feature | min | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| log_assets | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| roa | 0.992 | 0.992 | 0.994 | 0.992 | 0.992 | 0.994 | 0.994 | 0.994 | 0.998 | 0.996 | 0.996 | 0.995 | 0.998 | 0.997 | 0.998 |
| sales_growth | 0.869 | 0.888 | 0.901 | 0.901 | 0.889 | 0.883 | 0.895 | 0.888 | 0.901 | 0.895 | 0.889 | 0.869 | 0.880 | 0.887 | 0.886 |
| liquidity | 0.991 | 0.992 | 0.992 | 0.993 | 0.992 | 0.992 | 0.991 | 0.992 | 0.995 | 0.995 | 0.995 | 0.994 | 0.995 | 0.996 | 0.997 |
| leverage | 0.984 | 0.986 | 0.985 | 0.984 | 0.986 | 0.986 | 0.985 | 0.987 | 0.992 | 0.994 | 0.994 | 0.994 | 0.995 | 0.995 | 0.996 |
| gr_mismatch | 0.858 | 0.870 | 0.883 | 0.881 | 0.868 | 0.862 | 0.873 | 0.869 | 0.889 | 0.884 | 0.877 | 0.858 | 0.870 | 0.879 | 0.881 |
| float_to_book | 0.863 | 0.891 | 0.891 | 0.881 | 0.879 | 0.863 | 0.863 | 0.864 | 0.879 | 0.871 | 0.885 | 0.883 | 0.874 | 0.866 | 0.872 |
| ind_bid_rate_12m | 0.998 | 1.000 | 1.000 | 1.000 | 0.999 | 0.999 | 0.999 | 0.999 | 0.999 | 1.000 | 1.000 | 0.999 | 0.999 | 0.999 | 0.998 |
| log_float | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| roa_3y | 0.993 | 0.993 | 0.996 | 0.997 | 0.996 | 0.997 | 0.996 | 0.997 | 0.999 | 0.998 | 1.000 | 0.997 | 1.000 | 1.000 | 1.000 |
| debt_assets | 0.540 | 0.540 | 0.612 | 0.621 | 0.619 | 0.635 | 0.653 | 0.659 | 0.654 | 0.654 | 0.647 | 0.615 | 0.617 | 0.614 | 0.612 |
| debt_missing | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| neg_equity | 0.966 | 0.977 | 0.976 | 0.973 | 0.973 | 0.968 | 0.966 | 0.970 | 0.976 | 0.978 | 0.981 | 0.983 | 0.986 | 0.988 | 0.989 |
| float_to_assets | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| fcf_assets | 0.861 | 0.882 | 0.881 | 0.887 | 0.885 | 0.892 | 0.897 | 0.889 | 0.894 | 0.884 | 0.872 | 0.861 | 0.870 | 0.872 | 0.867 |
| rnd_assets | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| rnd_missing | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| capex_assets | 0.862 | 0.882 | 0.882 | 0.888 | 0.886 | 0.894 | 0.898 | 0.890 | 0.895 | 0.884 | 0.873 | 0.862 | 0.871 | 0.873 | 0.867 |
| ppe_assets | 0.829 | 0.952 | 0.957 | 0.961 | 0.960 | 0.959 | 0.963 | 0.961 | 0.961 | 0.921 | 0.884 | 0.867 | 0.855 | 0.839 | 0.829 |
| div_payer | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| loss | 0.992 | 0.992 | 0.994 | 0.992 | 0.992 | 0.994 | 0.994 | 0.994 | 0.998 | 0.996 | 0.996 | 0.995 | 0.998 | 0.997 | 0.998 |
| op_income_is_pretax | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| log_age | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| mkt_bid_rate_12m | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| prior_bid_3y | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| block_13g_12m | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| activist_13d_12m | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| proxy_fight_24m | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| exec_turnover_12m | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| late_filer_24m | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_A | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_B | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_C | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_D | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_E | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_F | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_G | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_I | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| sic_div_J | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

## Dev cross-validation

Folds: validate on cohort v ∈ {2016, 2017, 2018, 2019}, train on cohorts ≤ v−2 (one-cohort embargo). Held-out
firms (19.7% of firms, md5 hash of the CIK) are excluded from both. Criterion: mean PR-AUC over the 4 folds.

| model | dev PR-AUC | SD over folds | dev ROC-AUC | features | selected parameters |
|---|---|---|---|---|---|
| rf | 0.1010 | 0.0048 | 0.6504 | 39 | {'max_depth': None, 'min_samples_leaf': 20, 'max_features': 'sqrt', 'class_weight': 'balanced_subsample'} |
| hgb | 0.0944 | 0.0086 | 0.6368 | 39 | {'learning_rate': 0.03, 'max_leaf_nodes': 31, 'min_samples_leaf': 200, 'l2_regularization': 1.0, 'class_weight': 'balanced'} |
| ada | 0.0929 | 0.0077 | 0.6458 | 39 | {'learning_rate': 0.2} |
| hgb_palepu | 0.0823 | 0.0208 | 0.5912 | 8 | {'learning_rate': 0.03, 'max_leaf_nodes': 15, 'min_samples_leaf': 200, 'l2_regularization': 1.0, 'class_weight': None} |
| logit_l1 | 0.0810 | 0.0130 | 0.6180 | 39 | {'C': 0.3, 'class_weight': None} |
| tree | 0.0786 | 0.0054 | 0.6068 | 39 | {'max_depth': 5, 'class_weight': None} |
| mlp | 0.0758 | 0.0110 | 0.5844 | 39 | {'hidden': [32], 'alpha': 0.001} |
| logit_palepu | 0.0622 | 0.0030 | 0.5401 | 17 | — (no grid) |

PR-AUC per fold for the selected configs:

| model | 2016 | 2017 | 2018 | 2019 |
|---|---|---|---|---|
| ada | 0.093 | 0.088 | 0.087 | 0.104 |
| hgb | 0.102 | 0.085 | 0.089 | 0.101 |
| hgb_palepu | 0.105 | 0.094 | 0.062 | 0.068 |
| logit_l1 | 0.093 | 0.087 | 0.063 | 0.082 |
| logit_palepu | 0.067 | 0.061 | 0.061 | 0.060 |
| mlp | 0.088 | 0.079 | 0.062 | 0.073 |
| rf | 0.108 | 0.096 | 0.099 | 0.101 |
| tree | 0.085 | 0.079 | 0.072 | 0.079 |
| base rate | 0.064 | 0.056 | 0.049 | 0.052 |

How to read it: every model beats the base rate in every fold. The full-feature tree ensembles roughly double it
(PR-AUC ≈ 0.09–0.10 against ≈ 0.055). The Palepu logit is barely above it (ROC-AUC 0.54), in line with the weak
results the literature reports for Palepu-style models. Full grid: `results/cv/cv_results.csv` (452 rows).

## Judgment calls

**Labels**
1. The exclusions found in the validation are partly by hand (`config.PARTIAL_TENDERS`, `HOLDCO_REORGS`,
   `MANUAL_NON_EVENTS`) and partly by rule (SPACs, holdco successor names). Only the hand lists are specific to
   sampled cases.
2. SPAC detection: SIC 6770, an "Acquisition Corp" name (current or former), or a trust account that reached
   ≥ 80% of assets, was first reported within 2 years of the first filing, and lasted ≤ 4 years. I set the
   thresholds by inspecting known cases (Clover Leaf, NV Energy, Pepco, Kinder Morgan Canada, Diamond Resorts,
   JetPay), not by tuning on the labels.
3. SPAC shell period: up to 150 days after the last trust-account fact for events and panel rows, and 270 days
   for not counting Form 15/25 as completion (Clover Leaf's Form 25 came 227 days after its last trust fact).
4. Holdco reorganisations: dropped by the name rule unless an outside party got > 50% (your rule; 5 kept with
   hand dates in `config.HOLDCO_TAKEOVERS`).
5. Announcement date: the latest 8-K item 1.01 before the earliest deal-specific hint. This deviates from §4.4,
   whose rule failed the Twitter case. Validation: median error 1 day, 81% within 3 days.

**Sample**
6. Firm-years are keyed on CIK + accession (combined parent/subsidiary 10-Ks share an accession).
7. Labels are assigned on all 10-Ks before the filters, so a filtered 10-K never passes its event to an earlier one.
8. Float-flagged firm-years (§5.4) are dropped, not rescued: their bid rate (5.25%) equals the panel's (5.22%).
9. SIC is the current value from submissions, not point-in-time. It is used in the filters, the industry rates
   and the SIC dummies. A known limitation (§5.6), to state in the paper.

**Features**
10. Accounting variables come from the 10-K filed at F (first-reported values, same accession). The label window
    starts the day after F, so this is information available when the prediction is made. I read the stop rule
    "data dated on or after F" as applying to filings and events other than this 10-K.
11. I extended the revenue chain with OilAndGasRevenue, OilAndGasSalesRevenue, ContractsRevenue and
    RegulatedAndUnregulatedOperatingRevenue after the §5.2 coverage check (90.8% → 91.9%).
12. Bid rates: the numerator counts all deal clusters before the S-4 and completion checks (as §5.3 says, those
    look ahead), with a first document < F, at other non-financial firms. The denominator counts other
    non-financial firms' 10-Ks in the same window. Counts stand in for distinct firms. §5.3 does not say whether
    financials count; I excluded them on both sides.
13. gr_mismatch is NaN (not 0) when a component is missing; cohort 2012 uses its own medians (training only).
14. roa_3y uses the firm's earlier 10-Ks even if they are not in the panel (e.g. float below USD 10m that year).

**Models**
15. `make_logit` switches between `penalty=` (scikit-learn < 1.8) and `l1_ratio` / `C=inf` (≥ 1.8), because
    `penalty` is deprecated in the installed 1.9 and the Nuvolos version is unknown. Everything else is
    long-established API (HGB `class_weight` and AdaBoost `estimator` date from 1.2, late 2022).
16. Winsorizing also runs before HGB (harmless for trees). HGB gets no imputation (native NaN).
17. `logit_palepu` = [P] + SIC divisions; `hgb_palepu` = [P] only, as in §7.2.
18. Tie-break: only exact ties go to the simpler config (simplicity order per model in `models.REGISTRY`). Several
    models have near-ties (logit_l1: 9 of 10 configs within 0.002), so its C is not well identified. That hardly
    matters for ranking.
19. The tuning notebook drops cohorts ≥ 2020 before anything else, so it cannot touch test labels.
20. MLP layer sizes are stored as lists in JSON and turned back into tuples when the model is built.
21. HGB and MLP early stopping use a seeded random split of the training fold (§7.2 says to mention it).

## Appendix B leakage checklist (status now)

| Item | Status |
|---|---|
| Every feature uses only information dated before F | ✅ for filing- and event-based features: `tests/test_leakage.py` recomputes footprint, prior-bid and both bid-rate features for 300 random firm-years from items strictly before F, and all match. Every date upper bound in `features.py` is a strict `< F`. ⚠️ Accounting values are from the 10-K filed at F (call 10). ⚠️ SIC is current (call 9) |
| No `frame`, no `fy`-based periods, no 10-K/A values | ✅ facts matched on the original 10-K's accession with `form == "10-K"` only (`io_sec.extract_10k_values`) |
| Winsorizer and imputer inside Pipelines; gr_mismatch uses prior-cohort medians | ✅ `models.preprocess`; `tests/test_features.py` |
| Wave features use events before F | ✅ clusters whose first document is < F. This is stricter than ann_date < F, since the first document comes on or after the announcement |
| Embargo in dev CV and walk-forward; held-out firms never trained on (asserted) | ✅ asserted in `splits._check` for every fold |
| `selected_params.json` committed before the test predictions | ✅ committed at `0b57790`; no test predictions exist |
| PR plot with base-rate line; top-k within cohort | ⏳ not built yet (evaluation, §8) |
| CIs for every headline number; Swiss n stated | ⏳ evaluation not run |
| Label precision and miss rate stated in §5 and §8 of the paper | ⏳ the numbers exist (`results/metrics/label_validation_*.csv`); the paper is not written |
| 9 paper sections, ≥ 8 pages | ⏳ |
| Every figure and table produced by `07_figures_tables.ipynb` | ⏳ |
| Each notebook runs top-to-bottom in a fresh kernel | ✅ for 02, 03 and 05 (all run with nbconvert in a fresh kernel today); `run_all.py` ⏳ |
| No .DS_Store, pycache, checkpoints, venv, raw data, zip or mp4 in the repo | ✅ `git ls-files` shows only `data/raw/README.md` under data/raw and none of the rest |
| README runtimes, hardware, 4.25 statement; video link | ⏳ runtimes are in `results/run_meta/*.json` |
| AI appendix complete; attribution header in every module | ✅ every `.py` in code/ and tests/ and the first cell of every notebook has the header; `docs/ai_usage_log.md` updated per stage |

## Open items before the test run

- Nuvolos versions are still unknown, so `requirements.txt` stays provisional. If Nuvolos has scikit-learn < 1.8,
  `make_logit` uses `penalty=`; rerunning the tuning there should give the same selection (all seeded).
- Your go to score 2021–2025.
