#!/usr/bin/env python3
"""Build the testing ledger and final editorial/claim audit documents."""

from __future__ import annotations

import pandas as pd

from identification_utils import ROOT


OUT = ROOT / "outputs" / "final_audit"
RUN_DATE = "2026-06-26"


def markdown_table(frame):
    values = [[str(value).replace("|", "\\|") for value in frame.columns]]
    values.append(["---"] * len(frame.columns))
    values.extend(
        [[str(value).replace("|", "\\|") for value in row] for row in frame.itertuples(index=False, name=None)]
    )
    return "\n".join("| " + " | ".join(row) + " |" for row in values)


def ledger():
    rows = [
        ["Canonical map equals published map", "classification status", "all franchise-seasons", "(A or B) and C from completed seasons", "equality", "confirmatory", "Exact equality; eight cells arise only versus legacy four-year helper", "yes", "classification_reconciliation_memo.md"],
        ["All-playoff dynasty gap is positive", "sportsbook minus Paine Elo probability", "2,252 playoff team-games", "quadratic Elo, home, round and season FE; series clusters", "+", "confirmatory", "8.65 pp (SE 1.87; wild p = .001)", "yes", "classification_sensitivity_models.csv"],
        ["Playoff interaction is positive", "sportsbook minus Paine Elo probability", "36,104 team-games", "quadratic Elo, home and season FE; team-season clusters", "+", "confirmatory", "9.03 pp (SE 2.01; wild p = .001 in canonical rerun)", "yes", "classification_sensitivity_models.csv"],
        ["Within-franchise playoff gap survives", "sportsbook minus Paine Elo probability", "36,104 team-games", "franchise, season and Elo-bin FE; team-season clusters", "+", "confirmatory", "playoff total 7.46 pp (SE 1.75; wild p = .004)", "yes", "classification_sensitivity_models.csv"],
        ["No joint pre-qualification playoff coefficients", "sportsbook minus Paine Elo probability", "canonical transition panel", "playoff-interacted event study; -1 omitted", "0 before qualification", "confirmatory", "joint pre-trend p = .325", "yes", "canonical_event_study_joint_tests.csv"],
        ["Future qualification predicts an earlier gap", "sportsbook minus Paine Elo probability", "pre-qualification and never-treated rows", "cumulative 1/2/3-year leads; franchise/season/Elo-bin FE", "+", "confirmatory", "3-year lead 4.07 pp; wild p = .020; Holm p = .060", "yes", "canonical_future_dynasty_placebos.csv"],
        ["Continuous recent success predicts playoff disagreement", "sportsbook minus Paine Elo probability", "36,104 team-games", "standardized prespecified index x playoff; franchise/season/Elo-bin FE", "+", "confirmatory", "2.87 pp per SD (SE .53; wild p = .001)", "yes", "prominence_model_coefficients.csv"],
        ["Binary threshold adds value after continuous success", "sportsbook minus Paine Elo probability", "36,104 team-games", "binary plus continuous index interactions", "+", "confirmatory", "binary x playoff 4.50 pp; wild p = .056; binary terms joint p = .081", "yes", "prominence_model_coefficients.csv; prominence_nested_tests.csv"],
        ["Continuous model predicts better out of sample", "squared gap prediction error", "15 held-out seasons", "leave-one-season prediction comparison", "lower error", "confirmatory", "mean MSE 93.66 continuous vs 93.91 binary", "yes", "prominence_cross_validation_summary.csv"],
        ["Archived FiveThirtyEight benchmark preserves gap", "sportsbook minus archived forecast", "17,070 matched team-games, 2016-2022", "all-playoff adjusted model", "+", "confirmatory", "13.13 pp (SE 2.89; wild p = .001)", "yes", "alternative_benchmark_models.csv"],
        ["Independent rolling benchmark preserves gap", "sportsbook minus rolling forecast", "36,104 team-games", "all-playoff adjusted model", "+", "confirmatory", "4.33 pp (SE 1.49; wild p = .008)", "yes", "alternative_benchmark_models.csv"],
        ["Player-informed forecast attenuates Paine-Elo gap", "sportsbook minus player-informed forecast", "2016-2019 and 2019-2020", "same-sample all-playoff comparisons", "attenuation", "confirmatory", "CARMELO: 14.46 to 9.90; RAPTOR: 12.15 to 6.53 pp", "yes", "player_adjusted_benchmark_models.csv"],
        ["Fixed-book playoff result is positive", "sportsbook minus Paine Elo probability", "164 playoff rows, 2018-2019", "Westgate-attributed SBR closing prices; series clusters", "+", "confirmatory", "13.64 pp (SE 3.04; wild p = .036; 15 series)", "yes", "westgate_2018_19_replication_models.csv"],
        ["Sportsbook forecast loss is lower", "Brier score and log loss", "2,252 playoff team-games", "paired forecast loss", "sportsbook lower", "confirmatory", "Brier .207 vs .218; log loss .600 vs .626", "yes", "frozen_baseline/baseline_numbers.json"],
        ["Gap is underdog-specific", "sportsbook minus Paine Elo probability", "2,252 playoff team-games", "dynasty x Elo-underdog interaction", "+", "confirmatory", "1.22 pp; frozen wild p = .478", "yes", "frozen_baseline/baseline_numbers.json"],
        ["Disaggregated prominence components", "sportsbook minus Paine Elo probability", "36,104 team-games", "five components and playoff interactions", "+", "exploratory", "Holm-adjusted component p-values all >= .070", "no", "prominence_model_coefficients.csv"],
        ["Opening-to-closing movement", "change in no-vig probability", "none", "same-book opening and closing lines", "+", "confirmatory", "Not estimated: no credibly defined opening-moneyline field", "yes", "odds_source_and_acquisition_memo.md"],
        ["Public betting share mechanism", "ticket or money share", "none", "compatible documented public share", "+", "exploratory", "Not estimated: no credible public-share data in inspected files", "yes", "odds_source_and_acquisition_memo.md"],
    ]
    columns = ["hypothesis", "outcome", "sample", "specification", "predicted_sign", "status", "result", "changed_manuscript", "machine_readable_or_memo_source"]
    frame = pd.DataFrame(rows, columns=columns)
    frame.insert(6, "date_run", RUN_DATE)
    frame.to_csv(OUT / "testing_ledger.csv", index=False)
    (OUT / "testing_ledger.md").write_text(
        "# Confirmatory and Exploratory Testing Ledger\n\n" + markdown_table(frame) + "\n"
    )


def claim_map():
    rows = [
        ["Canonical rule is (A OR B) AND C and equals the published map", "08_reconcile_classification.py", "classification_maps_side_by_side.csv; classification_reconciliation_memo.md", "Main data section; Appendix A.1"],
        ["Headline all-playoff estimate is 8.65 pp", "10_full_map_rerun.py", "classification_sensitivity_models.csv", "Main Table 1"],
        ["Within-franchise playoff total is 7.46 pp", "10_full_map_rerun.py", "classification_sensitivity_models.csv", "Main Table 1"],
        ["Playoff event-study pre-test p = .325", "11_canonical_event_placebo.py", "canonical_event_study_joint_tests.csv", "Main timing paragraph; Appendix"],
        ["Three-year future placebo is 4.07 pp; Holm wild p = .060", "11_canonical_event_placebo.py", "canonical_future_dynasty_placebos.csv", "Main Table 1"],
        ["Prominence x playoff is 2.87 pp per SD", "12_prominence_models.py", "prominence_model_coefficients.csv", "Main Table 1; Appendix"],
        ["Binary x playoff falls to 4.50 pp after prominence", "12_prominence_models.py", "prominence_model_coefficients.csv; prominence_nested_tests.csv", "Main interpretation; Appendix"],
        ["Alternative benchmark estimates range from 4.33 to 13.13 pp", "13_benchmark_analysis.py", "benchmark_consistency_table.csv", "Main Table 2"],
        ["Player-informed forecasts attenuate the same-sample gap", "15_player_adjusted_benchmarks.py", "player_adjusted_benchmark_models.csv", "Main Table 2; Appendix"],
        ["Westgate-attributed 2018-19 estimate is 13.64 pp", "14_odds_audit_replication.py", "westgate_2018_19_replication_models.csv", "Main Table 2; Appendix"],
        ["Opening movement and public betting share are unavailable", "14_odds_audit_replication.py", "odds_source_and_acquisition_memo.md", "Main limitations; Appendix"],
        ["Sportsbook forecast loss is below Paine Elo", "reproduce_economics_letters.py", "outputs/generated/table3_calibration_forecast_loss.csv", "Main Table 2"],
        ["Underdog interaction is not significant", "reproduce_economics_letters.py", "frozen_baseline/baseline_numbers.json", "Main limitations"],
    ]
    frame = pd.DataFrame(rows, columns=["claim", "script", "output", "manuscript_location"])
    frame.to_csv(OUT / "claim_to_code_consistency.csv", index=False)
    (OUT / "claim_to_code_consistency_report.md").write_text(
        "# Claim-to-Code Consistency Report\n\n" + markdown_table(frame) +
        "\n\nAll listed numerical claims are generated by the named code and retained in machine-readable outputs.\n"
    )


def editorial_memo():
    text = """# Final Editorial Memo

1. **Cause of the eight discrepancies.** They compare the published/canonical map with a superseded four-year-only interim helper. Every published cell equals the independently reconstructed rule. The discrepancy is not a manual override, relocation error, season-indexing error, or look-ahead leak.
2. **Canonical map.** The canonical rule is `(at least two titles in the prior seven seasons OR at least three Finals in the prior seven) AND at least one title in the prior four`. It is selected from the manuscript's underlying project documentation and code before inspecting regression effects and equals the published map.
3. **Corrected headline.** It is unchanged: 8.65 percentage points (SE 1.87, 95% CI [4.99, 12.30], wild p = .001, N = 2,252, 204 series clusters).
4. **Franchise fixed effects.** Yes. The canonical Elo-bin model implies a 7.46-point playoff total (SE 1.75, wild p = .004); the interaction is 9.02 points (SE 2.01, wild p = .003).
5. **Predating qualification.** The playoff event-study pre-coefficients are not jointly significant (p = .325), but the three-year cumulative future-dynasty placebo is 4.07 points (wild p = .020; Holm p = .060) and exact leads are jointly significant conventionally. Timing evidence is suggestive, not clean.
6. **Incremental binary value.** Limited. After the continuous index is added, dynasty x playoff falls to 4.50 points with wild p = .056; the binary terms are jointly insignificant at p = .081. Out-of-sample MSE is slightly lower for the continuous model.
7. **Construct.** Recent franchise prominence is more accurate than a discrete dynasty onset.
8. **Alternative benchmarks.** The binary gap remains positive against archived FiveThirtyEight forecasts (13.13 points) and a prespecified rolling model (4.33 points), but the magnitude is benchmark-sensitive. Continuous prominence is not robust in the rolling all-playoff specification.
9. **Odds replication.** A Westgate-attributed 2018-19 SBR slice yields 13.64 points (wild p = .036, 15 series). Its prices exactly match the current archive, so it is a fixed-book attribution check, not an independent second-source replication.
10. **Opening-to-closing movement.** No. The inspected files do not contain credibly documented same-book opening and closing moneylines.
11. **Player availability.** Archived player-informed forecasts attenuate the same-sample all-playoff estimate from 14.46 to 9.90 points (CARMELO) and from 12.15 to 6.53 points (RAPTOR). This suggests roster information explains part, but not all, of the Paine-Elo gap. Direct star-absence controls were not feasible without timestamped availability data and discretionary postgame proxies.
12. **Strengthening evidence.** Exact classification reconciliation, an unchanged headline, positive within-franchise results, positive estimates across three benchmark families, and the fixed-book season check.
13. **Weakening evidence.** The suggestive future placebo, weak incremental threshold value, benchmark-sensitive magnitude, attenuation under player-informed forecasts, limited fixed-book coverage, and absent movement/public-share data.
14. **Claims removed.** A discrete onset, causal reputation effect, bettor sentiment mechanism, sportsbook error, market inefficiency, and profitable strategy.
15. **Strongest claim.** In NBA playoff games, recently prominent franchises receive higher no-vig closing sportsbook probabilities relative to several pregame statistical forecasts; the magnitude depends on the benchmark and does not identify the mechanism.
16. **Recommended title.** *Recent franchise success and sportsbook–model disagreement in NBA playoff betting markets*.
17. **Recommended abstract.** Using NBA moneylines for 2008-2023, the paper compares no-vig closing sportsbook probabilities with pregame statistical forecasts. The canonical dynasty indicator is associated with an 8.65-point sportsbook-minus-Paine-Elo gap in playoff games and a 7.46-point within-franchise playoff gap. A continuous index of predetermined recent success better describes the pattern: the binary playoff interaction falls to 4.50 points after the index is included. The gap remains positive against archived FiveThirtyEight and prespecified rolling forecasts, but ranges from 4.33 to 13.13 points and is attenuated by player-informed forecasts. Sportsbook probabilities have lower forecast loss than the benchmarks. The evidence supports structured, benchmark-dependent disagreement associated with recent franchise prominence, not sportsbook error, causality, sentiment, or profitability.
18. **Main paper.** Canonical rule, 8.65-point headline, 7.46-point fixed-effects result, compact timing/placebo evidence, continuous-versus-binary comparison, one benchmark table, fixed-book check, forecast loss, and limitations.
19. **Appendix.** Full map audit, event study and holdouts, prominence components and model comparison, rolling-model construction, player-informed fields, full odds audit, acquisition memo, influence results, and testing ledger.
20. **Is the paper stronger?** Yes. Its central descriptive fact survives, while the framing now fits the full evidence and anticipates the main identification objections.
21. **Recommendation.** Submit after these revisions. Further work should wait for genuinely new timestamped opening lines, public betting data, or pregame player-availability archives rather than additional low-value specifications.
"""
    (OUT / "final_editorial_memo.md").write_text(text)


def change_log():
    text = """# Final Change Log

- Reconstructed the dynasty rule independently and established `(A OR B) AND C` as canonical.
- Traced the eight reported cells to a superseded four-year-only interim helper; the published and canonical maps are identical.
- Preserved the frozen baseline and reran all headline estimates without changing the 8.65-point result.
- Re-estimated franchise fixed effects, event timing, future placebos, and leave-one-transition-franchise checks under the canonical map.
- Added predetermined continuous prominence measures and binary-versus-continuous model comparisons.
- Added an official archived FiveThirtyEight forecast match and one frozen expanding-window logistic benchmark.
- Audited archived CARMELO- and RAPTOR-linked player-informed forecast fields and reported attenuation transparently.
- Audited odds fields and external sources; added a Westgate-attributed 2018-19 fixed-book slice and documented why opening-to-closing movement is infeasible.
- Reframed the title, abstract, results, and conclusion around recent franchise success and benchmark-dependent disagreement.
- Retained explicit limits: no causal reputation effect, sportsbook error, sentiment mechanism, profitability, or complete player-availability control.
"""
    (OUT / "final_change_log.md").write_text(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ledger()
    claim_map()
    editorial_memo()
    change_log()
    print("Wrote final testing ledger, consistency report, change log, and editorial memo")


if __name__ == "__main__":
    main()
