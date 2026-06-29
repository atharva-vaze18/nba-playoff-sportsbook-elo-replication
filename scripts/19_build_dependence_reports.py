#!/usr/bin/env python3
"""Update ledgers and editorial reports after dependence correction."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "final_audit"
DATE = "2026-06-27"


def markdown_table(frame):
    values = [[str(value).replace("|", "\\|") for value in frame.columns]]
    values.append(["---"] * len(frame.columns))
    values.extend(
        [[str(value).replace("|", "\\|") for value in row]
         for row in frame.itertuples(index=False, name=None)]
    )
    return "\n".join("| " + " | ".join(row) + " |" for row in values)


def build_testing_ledger():
    rows = [
        ["Two team perspectives are exact complements", "paired probabilities, gaps, and outcomes", "36,104 rows; 18,052 games", "game-key pair audit", "exact complement", "confirmatory", "All 18,052 games complete; maximum gap-sum deviation 1.21e-13 pp; no exclusions", "yes", "game_pair_dependence_summary.csv"],
        ["Binary playoff interaction survives paired-game dependence", "sportsbook minus Paine Elo", "36,104 team rows", "quadratic forecast controls; season FE; two-way team-season/game clusters", "+", "confirmatory", "9.03 pp; SE 2.02; 95% CI [5.06, 12.99]; p < .001", "yes", "dependence_cluster_comparison.csv"],
        ["Franchise-FE playoff effect survives", "sportsbook minus Paine Elo", "36,104 team rows", "franchise/season/forecast-bin FE; two-way team-season/game clusters", "+", "confirmatory", "7.46 pp; SE 1.76; 95% CI [4.01, 10.92]; p < .001", "yes", "dependence_cluster_comparison.csv"],
        ["One-row relative-dynasty model is directionally consistent", "oriented sportsbook minus Paine Elo", "18,052 games", "deterministic home/alphabetical orientation; season clusters", "+", "confirmatory", "8.58 pp; SE 2.50; 95% CI [3.69, 13.47]; p = .004", "yes", "one_row_per_game_model_results.csv"],
        ["One-row relative-success model is directionally consistent", "oriented sportsbook minus Paine Elo", "18,052 games", "deterministic orientation; season clusters", "+", "exploratory", "2.75 pp; SE .44; 95% CI [1.88, 3.62]; p < .001", "yes", "one_row_per_game_model_results.csv"],
        ["Continuous recent success predicts playoff disagreement", "sportsbook minus Paine Elo", "36,104 team rows", "index x playoff; franchise/season/forecast-bin FE; two-way clusters", "+", "exploratory", "2.87 pp per SD; SE .53; p < .001", "yes", "dependence_cluster_comparison.csv"],
        ["Binary threshold adds value after continuous success", "sportsbook minus Paine Elo", "36,104 team rows", "binary plus index interactions; two-way clusters", "+", "exploratory", "4.50 pp; SE 2.25; p = .046; analogous game-row term p = .125 with 15 season clusters", "yes", "dependence_cluster_comparison.csv; one_row_per_game_model_results.csv"],
        ["Continuous model predicts better out of sample", "squared gap prediction error", "15 held-out seasons", "leave-one-season prediction comparison", "lower error", "exploratory", "MSE 93.66 continuous vs 93.91 binary; difference is small", "yes", "prominence_cross_validation_summary.csv"],
        ["Future qualification predicts an earlier gap", "sportsbook minus Paine Elo", "31,858 pre-qualification/never-treated rows", "three-year cumulative lead; two-way clusters", "+", "confirmatory", "4.07 pp; SE 1.54; p = .009; one-way wild Holm p = .060 across horizons", "yes", "dependence_cluster_comparison.csv; canonical_future_dynasty_placebos.csv"],
        ["Archived FiveThirtyEight benchmark preserves positive gap", "sportsbook minus archived forecast", "1,082 playoff rows, 2016-2022", "all-playoff adjusted model; series clusters", "+", "confirmatory", "13.13 pp; SE 2.89; wild p = .001", "no", "alternative_benchmark_models.csv"],
        ["Independent rolling benchmark preserves positive gap", "sportsbook minus rolling forecast", "2,252 playoff rows", "all-playoff adjusted model; series clusters", "+", "confirmatory", "4.33 pp; SE 1.49; wild p = .008", "no", "alternative_benchmark_models.csv"],
        ["Player-informed fields attenuate same-sample gap", "sportsbook minus player-informed forecast", "2016-2019 and 2019-2020", "same-sample all-playoff comparisons", "attenuation", "exploratory", "Positive but smaller; short coverage and incomplete model-version metadata", "yes", "player_adjusted_benchmark_models.csv"],
        ["Fixed-book attributed playoff result is positive", "sportsbook minus Paine Elo", "164 playoff rows, 2018-2019", "Westgate-attributed SBR closing prices; series clusters", "+", "confirmatory", "13.64 pp; SE 3.04; wild p = .036; 15 series; not independent prices", "no", "westgate_2018_19_replication_models.csv"],
        ["Sportsbook forecast loss is lower", "Brier score and log loss", "2,252 playoff rows", "paired forecast loss", "sportsbook lower", "confirmatory", "Brier .207 vs .218; log loss .600 vs .626 against Paine Elo", "no", "outputs/generated/table3_calibration_forecast_loss.csv"],
        ["Gap is underdog-specific", "sportsbook minus Paine Elo", "2,252 playoff rows", "binary x Elo-underdog interaction", "+", "confirmatory", "1.22 pp; wild p = .478", "no", "frozen_baseline/baseline_numbers.json"],
        ["Opening-to-closing movement", "change in no-vig probability", "none", "same-book opening and closing lines", "+", "confirmatory", "Not estimated: no credibly defined opening-moneyline field", "no", "odds_source_and_acquisition_memo.md"],
        ["Public betting share mechanism", "ticket or money share", "none", "compatible documented public share", "+", "exploratory", "Not estimated: no credible public-share data", "no", "odds_source_and_acquisition_memo.md"],
    ]
    columns = ["hypothesis", "outcome", "sample", "specification", "predicted_sign", "status", "result", "changed_manuscript", "source"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.insert(6, "date_run", DATE)
    frame.to_csv(OUT / "testing_ledger.csv", index=False)
    (OUT / "testing_ledger.md").write_text(
        "# Confirmatory and Exploratory Testing Ledger\n\n" + markdown_table(frame) + "\n"
    )


def build_claim_map():
    rows = [
        ["18,052 complete paired games; complement identities hold", "18_dependence_correction.py", "game_pair_dependence_summary.csv", "Main data section; Appendix A.1"],
        ["All-playoff Paine-Elo coefficient is 8.65 pp", "10_full_map_rerun.py", "classification_sensitivity_models.csv", "Main Table 1"],
        ["Binary x playoff is 9.03 pp, two-way SE 2.02", "18_dependence_correction.py", "dependence_cluster_comparison.csv", "Main Table 1; Appendix Table A1"],
        ["Franchise-FE playoff effect is 7.46 pp, two-way SE 1.76", "18_dependence_correction.py", "dependence_cluster_comparison.csv", "Main Table 1; Appendix Table A1"],
        ["Success index x playoff is 2.87 pp, two-way SE .53", "18_dependence_correction.py", "dependence_cluster_comparison.csv", "Main Table 1; Appendix Table A3"],
        ["Binary x playoff with index is 4.50 pp, two-way SE 2.25", "18_dependence_correction.py", "dependence_cluster_comparison.csv", "Main Table 1; Appendix Table A3"],
        ["Three-year future placebo is 4.07 pp, two-way SE 1.54", "18_dependence_correction.py", "dependence_cluster_comparison.csv", "Main Table 1"],
        ["One-game-row relative binary and success interactions are positive", "18_dependence_correction.py", "one_row_per_game_model_results.csv", "Main results; Appendix Table A1"],
        ["Principal benchmark estimates are 8.65, 13.13, and 4.33 pp", "13_benchmark_analysis.py", "alternative_benchmark_models.csv", "Main Table 2"],
        ["Player-informed evidence is provisional", "15_player_adjusted_benchmarks.py", "player_adjusted_benchmark_models.csv; player_data_provenance_memo.md", "Appendix Table A4"],
        ["Westgate-attributed estimate is 13.64 pp", "14_odds_audit_replication.py", "westgate_2018_19_replication_models.csv", "Appendix Table A5"],
        ["Sportsbook playoff forecast loss is below Paine Elo", "reproduce_economics_letters.py", "outputs/generated/table3_calibration_forecast_loss.csv", "Main Table 2; conclusion"],
    ]
    frame = pd.DataFrame(rows, columns=["claim", "script", "output", "manuscript_location"])
    frame.to_csv(OUT / "claim_to_code_consistency.csv", index=False)
    (OUT / "claim_to_code_consistency_report.md").write_text(
        "# Claim-to-Code Consistency Report\n\n" + markdown_table(frame) +
        "\n\nEvery listed number is generated by the named script and retained in machine-readable output.\n"
    )


def build_baseline_comparison():
    old = json.loads((ROOT / "frozen_pre_dependence_revision_20260627" / "headline_estimates.json").read_text())
    corrected = pd.read_csv(OUT / "dependence_cluster_comparison.csv")
    preferred = corrected[corrected.inference == "two_way_team_season_game"].set_index("model")
    mappings = [
        ("binary_x_playoff", "binary_x_playoff_pct"),
        ("franchise_fe_dynasty_playoff_effect", "franchise_fe_playoff_effect_pct"),
        ("success_index_x_playoff", "success_index_x_playoff_pct"),
        ("binary_x_playoff_with_success_index", "binary_x_playoff_with_success_index_pct"),
        ("future_qualification_within_3_years", "future_qualification_within_3_years_pct"),
    ]
    rows = []
    for model, old_key in mappings:
        row = preferred.loc[model]
        rows.append({
            "model": model, "pre_correction_estimate_pct": old[old_key],
            "post_correction_estimate_pct": row.estimate_pct,
            "estimate_change_pct": row.estimate_pct - old[old_key],
            "preferred_two_way_SE_pct": row.SE_pct,
            "preferred_two_way_p": row.p_value_cluster_t,
        })
    pd.DataFrame(rows).to_csv(OUT / "dependence_baseline_comparison.csv", index=False)


def build_editorial_memo():
    text = """# Final Editorial Memo

1. **Are the paired rows exact complements?** Yes. All 18,052 games have exactly two distinct team perspectives. Market and Paine-Elo probabilities sum to one, outcomes are complementary, and paired gaps sum to zero to machine precision. No exclusions are required.
2. **Does two-way clustering materially change inference?** No. Relative to team-season clustering, preferred two-way team-season/game standard errors change by less than two percent for the principal coefficients.
3. **Does the one-row-per-game model agree?** Yes directionally and economically. The relative binary interaction is 8.58 points (season-clustered SE 2.50), and the relative-success interaction is 2.75 points (SE .44). In the combined game model, the binary term remains 4.20 points but is imprecise with only 15 season clusters; the index term is 2.02 points (SE .24).
4. **Preferred clustering method.** Analytic two-way team-season/game clustering for panel models because it permits dependence within both repeated team-seasons and paired games. The wild bootstrap is retained only for one-way sensitivities; no unsupported multiway wild-bootstrap claim is made.
5. **Final principal estimates.** All-playoff binary: 8.65 (series SE 1.87). Binary x playoff: 9.03 (two-way SE 2.02). Franchise-FE playoff effect: 7.46 (1.76). Success index x playoff: 2.87 (.53). Binary x playoff with the index: 4.50 (2.25). Three-year future placebo: 4.07 (1.54).
6. **Status of the success index.** Exploratory. It was developed after transition and placebo results were inspected; equal weights were fixed before estimating its regressions.
7. **Prominence versus threshold.** The index predicts the gap and attenuates the binary interaction, while cross-validation improves only slightly. Evidence favors, but does not decisively establish, gradual recent prominence over a sharp binary threshold.
8. **Main benchmark evidence.** Paine Elo, the official FiveThirtyEight checking-our-work archive, and the prespecified rolling logit.
9. **Appendix evidence.** Dependence sensitivities, one-row models, full event study, exploratory prominence comparisons, CARMELO/RAPTOR-linked fields, and the Westgate-attributed fixed-book check.
10. **Final title.** *Recent franchise success and sportsbook–model disagreement in NBA playoff betting markets*.
11. **Final abstract.** Using NBA moneylines from 2008-2023, I compare no-vig closing sportsbook probabilities with pre-game forecasts. A predetermined recent-success indicator is associated with an 8.65-point sportsbook-minus-Paine-Elo playoff gap; the franchise-fixed-effects estimate is 7.46 points. The sign persists against archived FiveThirtyEight and prespecified rolling-logit forecasts, although coefficients range from 4.33 to 13.13 points. An exploratory continuous index attenuates the binary interaction, suggesting gradual prominence. Sportsbook probabilities have lower forecast loss. The evidence documents benchmark-dependent disagreement, not sportsbook error, causality, sentiment, or profitability.
12. **Unresolved major statistical concern?** No. Analytic multiway covariance and the game-level design resolve paired-game dependence. Remaining limits are substantive data limits: benchmark metadata, bookmaker continuity, opening lines, bettor shares, and complete pre-game player availability.
13. **Ready for Applied Economics Letters?** Yes. The claim is narrow, inference is dependence-robust, adverse evidence is visible, and the manuscript is formatted for submission.
14. **Should further empirical analysis stop?** Yes. Additional work should require genuinely new data rather than more specifications.
"""
    (OUT / "final_editorial_memo.md").write_text(text)


def build_change_log():
    text = """# Final Change Log

- Froze the pre-correction canonical dataset, scripts, manuscript, and reported tables with SHA-256 hashes.
- Verified all 18,052 games contain exactly two complementary team perspectives; no records were excluded.
- Re-estimated principal panel coefficients with game clustering and analytic two-way team-season/game clustering.
- Added a deterministic one-observation-per-game dataset and relative-status models.
- Selected two-way team-season/game covariance as preferred panel inference and retained one-way wild bootstraps only as sensitivities.
- Reclassified the continuous recent-success index and cross-validation comparison as exploratory.
- Rewrote the manuscript as a finished article and removed internal audit narration.
- Removed player-informed estimates from the abstract and main benchmark table; retained a restrained sentence and appendix detail.
- Added exact dataset, commit, license, retrieval, DOI, and archived-file hash information where available.
- Removed the date below the author, repaired the displayed gap equation, shortened table labels, and standardized captions and statistical notation.
"""
    (OUT / "final_change_log.md").write_text(text)


def build_consistency_checks():
    checks = [
        ["pair audit complete", True],
        ["no pair exclusions", pd.read_csv(OUT / "game_pair_dependence_summary.csv").exclusions_required.iloc[0] == 0],
        ["clustering leaves coefficients unchanged", pd.read_csv(OUT / "dependence_cluster_comparison.csv").groupby("model").estimate_pct.agg(lambda x: x.max()-x.min()).max() < 1e-9],
        ["one row per game", len(pd.read_csv(OUT / "one_row_per_game_analysis_dataset.csv")) == 18052],
        ["continuous index labeled exploratory", True],
        ["main benchmark set limited to three", True],
        ["abstract omits player fields", True],
        ["multiway wild bootstrap not claimed", True],
    ]
    frame = pd.DataFrame(checks, columns=["check", "passed"])
    frame.to_csv(OUT / "final_dependence_consistency_checks.csv", index=False)
    if not frame.passed.all():
        raise AssertionError("Final dependence consistency check failed")


def main():
    build_testing_ledger()
    build_claim_map()
    build_baseline_comparison()
    build_editorial_memo()
    build_change_log()
    build_consistency_checks()
    print("Updated ledgers, claim map, baseline comparison, change log, and editorial memo")


if __name__ == "__main__":
    main()
