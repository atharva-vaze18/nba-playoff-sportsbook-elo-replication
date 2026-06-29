# Final External Verification Report

## 1. Executive result

The exact common benchmark period is **2016-2022**. The common dataset contains
**17,070 team-perspective rows (8,535 games)**; its playoff analysis sample has
**1,082 team-perspective rows (541 games) in 99 series clusters**. The adjusted
playoff coefficients are **13.76 points for Paine Elo, 13.13 for archived
FiveThirtyEight, and 8.25 for the prespecified rolling logit**. All three remain
positive, with wild-bootstrap p = .001.

The original full-sample range of 4.33-13.13 points narrows to 8.25-13.76 on
identical games. Paine and FiveThirtyEight are not distinguishable. Paine exceeds
rolling by 5.51 points (series-clustered p = .042; stacked wild p = .049), while
the FiveThirtyEight-minus-rolling difference is imprecise (p = .110; wild p =
.131). Accordingly, broad **benchmark-dependent disagreement** overstates the
evidence. Supported language is: **Estimates vary across benchmark-period
combinations, but much of the apparent range reflects sample coverage. The sign
is stable across benchmarks, while the data do not precisely distinguish all
coefficient magnitudes.**

## 2. Data matching audit

Exact matching keys are `date`, `franchise`, and `opponent_franchise`. The
common-sample flag additionally requires the 2016-2022 overlap, paired closing
moneylines, valid no-vig sportsbook probability, all three valid pre-game model
probabilities, outcome and design fields, and unique ordered team-model rows.

| Item | Count or result |
| --- | ---: |
| Canonical source team rows | 36104 |
| Canonical 2016-2022 candidate rows | 17070 |
| Paine source rows, full preserved file | 151410 |
| Paine source rows, study period | 38324 |
| FiveThirtyEight source games / team rows | 8886 / 17772 |
| Rolling source games / team rows | 19162 / 38324 |
| Paine matched overlap rows / rate | 17070 / 100.0% |
| FiveThirtyEight matched overlap rows / rate | 17070 / 100.0% |
| Rolling matched overlap rows / rate | 17070 / 100.0% |
| Rows excluded outside overlap | 19034 |
| Rows excluded within overlap | 0 |
| Duplicate canonical / Paine / 538 / rolling / common keys | 0 / 0 / 0 / 0 / 0 |
| Missing market / Paine / 538 / rolling probabilities in overlap | 0 / 0 / 0 / 0 |
| Out-of-range market / Paine / 538 / rolling probabilities | 0 / 0 / 0 / 0 |
| Paine / 538 / rolling outcome mismatches | 0 / 0 / 0 |
| Games not represented by exactly two distinct team rows | 0 |
| Binary-success rows, all / playoffs | 868 / 101 |

Paired-probability checks:

| Probability | Maximum absolute pair-sum deviation | Mean absolute pair-sum deviation |
| --- | --- | --- |
| Sportsbook | 3.331e-16 | 4.398e-17 |
| Paine Elo | 9.992e-16 | 1.063e-17 |
| FiveThirtyEight | 2.220e-16 | 1.192e-17 |
| Rolling logit | 0.000e+00 | 0.000e+00 |

The canonical Paine values differ from the nine-decimal source file by at most
5.000e-10;
this is rounding, not an orientation change. The Paine source identifies
372 neutral-site team rows.
On non-neutral rows, Paine home flags, FiveThirtyEight team order, and rolling
team order each have zero conflicts with canonical home orientation. The
preserved FiveThirtyEight file has no explicit home flag, so predictions are
oriented by the exact ordered team/opponent key rather than an undocumented
assumption that `team1` is always home. The same canonical home and unknown-home
controls enter all equations.

Paine uses its preserved pre-game `elo_prob1` field. FiveThirtyEight probabilities
come from its pre-event checking-our-work archive. The rolling model trains only
on earlier seasons and computes within-season features before updating them with
the current outcome; it uses neither current-game outcomes, sportsbook prices,
nor success measures as predictors.

## 3. Common-sample regression table

| Benchmark | Est. | SE | 95% CI | Clustered p | Wild p | N | Games | Series | Mean book p | Mean model p | Book Brier | Model Brier | Book log loss | Model log loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Paine Elo | 13.76 | 2.84 | [8.18, 19.33] | 4.883e-06 | 0.001 | 1082 | 541 | 99 | 0.500 | 0.500 | 0.206 | 0.222 | 0.602 | 0.633 |
| Archived FiveThirtyEight | 13.13 | 2.89 | [7.46, 18.80] | 1.620e-05 | 0.001 | 1082 | 541 | 99 | 0.500 | 0.500 | 0.206 | 0.221 | 0.602 | 0.635 |
| Prespecified rolling logit | 8.25 | 2.05 | [4.24, 12.26] | 1.107e-04 | 0.001 | 1082 | 541 | 99 | 0.500 | 0.500 | 0.206 | 0.218 | 0.602 | 0.626 |

Each regression uses the same observations and covariate structure: binary
recent-success status, a quadratic in that benchmark's probability, canonical
home and unknown-home controls, playoff-round fixed effects, and season fixed
effects. Standard errors cluster by playoff series. Restricted Rademacher
wild-cluster bootstrap-t inference uses 999 repetitions, base seed 20260626, and
identical weights across the three benchmark equations.

## 4. Pairwise coefficient-difference tests

| Contrast | Difference | SE | 95% CI | Clustered p | Stacked wild p |
| --- | --- | --- | --- | --- | --- |
| Paine Elo minus Archived FiveThirtyEight | 0.63 | 1.56 | [-2.42, 3.68] | 0.687 | 0.739 |
| Paine Elo minus Prespecified rolling logit | 5.51 | 2.67 | [0.27, 10.74] | 0.042 | 0.049 |
| Archived FiveThirtyEight minus Prespecified rolling logit | 4.88 | 3.02 | [-1.04, 10.80] | 0.110 | 0.131 |

The two-equation stack duplicates each common team row once per compared model,
uses equation-specific probability controls and fixed effects, and clusters the
stack by the shared playoff series. The restriction is the difference between
the two dynasty coefficients. This preserves shared sportsbook probabilities,
team classifications, games, and series dependence.

## 5. Full-sample versus common-sample decomposition

| Sample | Benchmark | Coverage | N | Est. | SE | 95% CI | Wild p | Change from full |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_available | Archived FiveThirtyEight | 2016-2022 matched | 1082 | 13.13 | 2.89 | [7.46, 18.80] | 0.001 | 0.00 |
| exact_common_sample | Archived FiveThirtyEight | 2016-2022 | 1082 | 13.13 | 2.89 | [7.46, 18.80] | 0.001 | 0.00 |
| full_available | Paine Elo | 2009-2023 | 2252 | 8.65 | 1.87 | [4.99, 12.30] | 0.001 | 0.00 |
| exact_common_sample | Paine Elo | 2016-2022 | 1082 | 13.76 | 2.84 | [8.18, 19.33] | 0.001 | 5.11 |
| period_only_2016_2022 | Paine Elo | 2016-2022 | 1082 | 13.76 | 2.84 | [8.18, 19.33] | 0.001 | 5.11 |
| full_available | Prespecified rolling logit | 2009-2023 | 2252 | 4.33 | 1.49 | [1.42, 7.25] | 0.008 | 0.00 |
| exact_common_sample | Prespecified rolling logit | 2016-2022 | 1082 | 8.25 | 2.05 | [4.24, 12.26] | 0.001 | 3.92 |
| period_only_2016_2022 | Prespecified rolling logit | 2016-2022 | 1082 | 8.25 | 2.05 | [4.24, 12.26] | 0.001 | 3.92 |

Every eligible 2016-2022 canonical row matches all three forecasts. Therefore,
the Paine and rolling `period_only_2016_2022` rows are identical to their exact
common-sample rows: model-match selection contributes nothing beyond the period
restriction. Paine rises by 5.11 points and rolling by 3.92 points when moving
from 2009-2023 to 2016-2022. FiveThirtyEight has no wider full-period sample.
Variation reflects a combination of benchmark choice and calendar period, with
calendar coverage explaining much of the original 4.33-13.13 range.

## 6. Future-qualification placebo inference

| Horizon | Est. | One-way SE | One-way p | Raw wild p | Sorted rank | Holm multiplier | Holm p | Two-way SE | Two-way p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2.97 | 1.48 | 0.045 | 0.175 | 3 | 1 | 0.175 |  |  |
| 2 | 3.04 | 1.32 | 0.021 | 0.058 | 2 | 2 | 0.116 |  |  |
| 3 | 4.07 | 1.54 | 0.008 | 0.020 | 1 | 3 | 0.060 | 1.54 | 0.009 |

The multiple-testing family is exactly the three cumulative indicators for
qualification within one, two, and three seasons. Raw wild p-values sorted from
smallest to largest are .020, .058, and .175. Holm multiplication gives .060,
.116, and .175, already monotone. The bootstrap is the restricted Rademacher
wild-cluster bootstrap-t clustered by team-season, with 999 repetitions and
base seed 20260626 (seed offsets 7001, 7002, and 7003). For the three-year
coefficient, analytic two-way team-season/game inference uses 392 team-season
and 17,828 game clusters.

Required manuscript wording is supported: **Future qualification within three
years is associated with a 4.07-point gap. The analytic two-way clustered
p-value is .009, while the Holm-adjusted wild-bootstrap p-value across the three
tested horizons is .060.**

## 7. Interpretation decision

The supported interpretation is **stable sign, material calendar-period
composition, and incomplete precision about benchmark magnitudes**. This is not
a model-specific result because all three coefficients remain positive. It is
not strong general benchmark dependence because Paine and FiveThirtyEight are
nearly identical and the FiveThirtyEight-rolling difference is imprecise. The
Paine-rolling difference is economically material and borderline at five
percent under both analytic and wild inference, so the report does not claim
that all benchmark coefficients are equal.

## 8. Manuscript changes

1. Abstract: replaced the full-sample 4.33-13.13 range and broad
   “benchmark-dependent” conclusion with the exact common-sample estimates
   13.76, 13.13, and 8.25 and the coverage/precision conclusion.
2. Introduction: replaced “measures of beliefs” with “probability assessments.”
3. Introduction: replaced “receive higher” with the noncausal “exhibit higher
   no-vig sportsbook probabilities relative to the statistical benchmarks.”
4. Introduction: replaced general material benchmark variation with common-
   sample convergence and nonuniform pairwise precision.
5. Main Table 1: changed the future-qualification p-value cell from .009 alone
   to .009 / .060 and defined these as analytic two-way / Holm-adjusted one-way
   wild p-values.
6. Timing paragraph: now reports the 4.07 coefficient, two-way p = .009, and
   Holm-adjusted wild p = .060 together.
7. Main Table 2: replaced differing-period rows with the exact 2016-2022 common
   sample: Paine 13.76 (SE 2.84), 538 13.13 (2.89), rolling 8.25 (2.05), each
   with N = 1,082 and wild p = .001.
8. Main benchmark discussion: added full-versus-common decomposition, all three
   stacked pairwise tests, and common-sample Brier/log-loss values.
9. Conclusion: replaced “magnitude is benchmark-dependent” with the finding that
   much of the full-sample range reflects coverage and pairwise magnitudes are
   not uniformly distinguished.
10. Appendix: added the 17,070-row match audit, full/common decomposition table,
    and formal pairwise-difference table; renumbered the odds table.
11. Submission materials: updated highlights, cover letter, README, change log,
    and claim-to-code map to the common-sample result.
12. Appendix: removed the internal reproduction-map section from the reader-
    facing document; the same paths remain documented in the replication README.

## 9. Reproducibility information

Primary scripts:

- `scripts/20_common_benchmark_verification.py`
- `scripts/21_build_external_verification_report.py`
- Inputs inherited from `scripts/13_benchmark_analysis.py`,
  `scripts/11_canonical_event_placebo.py`, and
  `scripts/18_dependence_correction.py`.

Primary datasets and outputs:

- `outputs/common_benchmark_sample.csv`
- `outputs/common_benchmark_match_audit.csv`
- `outputs/common_benchmark_exclusions.csv`
- `outputs/common_benchmark_regressions.csv`
- `outputs/common_benchmark_pairwise_tests.csv`
- `outputs/benchmark_period_decomposition.csv`
- `outputs/future_qualification_placebo_inference.csv`
- `outputs/frozen_benchmark_results.csv`
- `outputs/frozen_benchmark_results.json`

Randomization: base seed **20260626**; **999** wild-bootstrap repetitions for
each benchmark regression and stacked pairwise test. The placebo family uses the
same base seed and 999 repetitions with documented horizon offsets.

Software: Python 3.12.13; pandas 2.2.3; NumPy
2.5.0; SciPy 1.18.0. Git HEAD: `48f92f5feac11a5515406c98505befb081c070fa`. Repository
state at report generation: **dirty working tree (63 porcelain-status entries)**. Existing unrelated working-tree changes
were not reverted or incorporated into the analysis.

Key SHA-256 hashes:

| Path | SHA-256 |
| --- | --- |
| outputs/final_audit/canonical_analysis_team_games.csv | a5db02d5683698b1e1a724a39dee5b1e53562ad1ec61f6fe891319087ea0f37d |
| data/raw/nba_elo_neil.csv | be12a0ffcf49820ec967bfc4e838d477728a345753e4ebcc8e1b455cc98d8bff |
| data/external/fivethirtyeight/checking_our_work_nba_games.csv | fb99d5a4870ae761684313b36433926f9f53b0e0d272b922c73aa287da20ab20 |
| outputs/final_audit/rolling_benchmark_game_predictions.csv | 025c00bc9b8a157477cd2d7e71487ef0a116122764617d8c324c63c5e5672ce6 |
| scripts/13_benchmark_analysis.py | 76702628c09ce56ea8be73394e317f8606b998940f29bdebbb13f9a0d9953b7b |
| scripts/20_common_benchmark_verification.py | 9c3a0a10d1fb922899197b3c1eb0a97155c25e2a0c4403d977f567be31ee120e |
| scripts/21_build_external_verification_report.py | 665af8c7c39aa81cd296c601f46eae349ebd4dd34ed0b8c78262275506784541 |
| outputs/common_benchmark_sample.csv | e50ff39cc706c27023f3996ce0710742175691a7c9698f7d7d93a35287025540 |
| outputs/common_benchmark_match_audit.csv | 2851001dfca724a1f6c9e06ca6213d087e41ea2f3a8a0cf57b9be3a0034efd95 |
| outputs/common_benchmark_regressions.csv | 17db8c93fb386345de845f238a84cc0a1d9452e474a6b7d3225de7bdd813ebd0 |
| outputs/common_benchmark_pairwise_tests.csv | 1579a04ab5e61ea61a1f5314204651d4fa2089468cd9565024e3e2f502d84a9c |
| outputs/benchmark_period_decomposition.csv | ab41b8a39dfe87cf37bfd13e68c7191a4e6e5f721b28f80781fe260ad9cea493 |
| outputs/future_qualification_placebo_inference.csv | 47c1f0a020543c352cb27ab66e7f69766ec0003f8111a22eb664cf4d0fe2d8ab |

## 10. Unresolved concerns

- The FiveThirtyEight archive is demonstrably pre-event but does not preserve a
  stable model-version or player-availability field for every forecast.
- The preserved FiveThirtyEight file lacks an explicit home flag. Exact ordered
  team/opponent matching, zero non-neutral order conflicts, paired complements,
  and outcome agreement support alignment; neutral-site nominal order is not
  used to orient probabilities.
- The rolling logit is prespecified and leakage-free but intentionally simple;
  it is not a player-adjusted structural model.
- The Paine-minus-rolling difference is borderline (wild p = .049), while the
  other two contrasts are imprecise. Additional data could change the precision
  of benchmark-difference conclusions.
- Bookmaker continuity, timestamped opening lines, bettor shares, and complete
  pre-game player availability remain unavailable. The analysis does not
  establish sportsbook error, causal reputation effects, bettor sentiment,
  market inefficiency, or profitability.
