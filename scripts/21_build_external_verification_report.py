#!/usr/bin/env python3
"""Build the standalone common-benchmark external-verification materials."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import scipy


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def number(value, digits=2) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.{digits}f}"


def pvalue(value) -> str:
    value = float(value)
    if value < 0.001:
        return f"{value:.3e}"
    return f"{value:.3f}"


def markdown_table(headers: list[str], rows: list[list]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines += ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    return "\n".join(lines)


def audit_lookup(audit: pd.DataFrame, metric: str):
    row = audit[audit.metric.eq(metric)]
    if len(row) != 1:
        raise AssertionError(f"Expected one audit row for {metric}, found {len(row)}")
    return row.iloc[0].value


def git_state() -> tuple[str, str]:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.splitlines()
        state = f"dirty working tree ({len(status)} porcelain-status entries)" if status else "clean"
        return head, state
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unavailable", "Git metadata unavailable"


def build_change_log() -> str:
    return """# Final External-Verification Change Log

- Froze the previously reported 8.65, 13.13, and 4.33 benchmark estimates before new analysis.
- Recorded SHA-256 hashes for the canonical analysis dataset, Paine source file, FiveThirtyEight source file, rolling predictions, and prior benchmark script.
- Constructed an exact 2016-2022 common sample with 17,070 team rows and no within-overlap exclusions.
- Verified ordered team/opponent matches, outcomes, probability bounds, duplicates, game pairs, and paired-probability complements.
- Re-estimated Paine Elo, archived FiveThirtyEight, and rolling-logit gaps on the same 1,082 playoff team rows.
- Added stacked same-series coefficient-difference tests with analytic series-cluster inference and restricted wild-cluster bootstrap-t p-values.
- Decomposed the prior full-sample range into calendar-period and benchmark components.
- Verified the cumulative one-, two-, and three-season future-qualification Holm family and exported both analytic two-way and adjusted wild inference.
- Replaced broad benchmark-dependence language with coverage-sensitive, common-sample language.
- Replaced Main Table 2 with exact common-sample estimates and added the formal differences to the text and appendix.
- Added both p = .009 and Holm-adjusted wild p = .060 to Main Table 1 and the timing discussion.
- Applied the requested noncausal wording changes in the introduction.
- Updated the appendix, highlights, cover letter, README, and claim-to-code ledger.
"""


def build_claim_map() -> tuple[pd.DataFrame, str]:
    rows = [
        ["Exact common sample has 17,070 team rows and 8,535 games", "20_common_benchmark_verification.py", "common_benchmark_sample.csv; common_benchmark_match_audit.csv", "Main results; Appendix benchmark section"],
        ["Common playoff sample has 1,082 rows, 541 games, and 99 series", "20_common_benchmark_verification.py", "common_benchmark_regressions.csv", "Main Table 2"],
        ["Common-sample coefficients are 13.76, 13.13, and 8.25 points", "20_common_benchmark_verification.py", "common_benchmark_regressions.csv", "Abstract; Main Table 2; conclusion"],
        ["Paine-minus-538 difference is 0.63 points; wild p = .739", "20_common_benchmark_verification.py", "common_benchmark_pairwise_tests.csv", "Main results; Appendix Table A5"],
        ["Paine-minus-rolling difference is 5.51 points; wild p = .049", "20_common_benchmark_verification.py", "common_benchmark_pairwise_tests.csv", "Main results; Appendix Table A5"],
        ["538-minus-rolling difference is 4.88 points; wild p = .131", "20_common_benchmark_verification.py", "common_benchmark_pairwise_tests.csv", "Main results; Appendix Table A5"],
        ["Much of the original range reflects calendar coverage", "20_common_benchmark_verification.py", "benchmark_period_decomposition.csv", "Abstract; Main results; conclusion"],
        ["Three-year future gap is 4.07 points; two-way p = .009; Holm wild p = .060", "20_common_benchmark_verification.py", "future_qualification_placebo_inference.csv", "Main Table 1; timing text"],
        ["Sportsbook forecast loss is below each common-sample model", "20_common_benchmark_verification.py", "common_benchmark_regressions.csv", "Main Table 2; results"],
    ]
    frame = pd.DataFrame(rows, columns=["claim", "script", "output", "manuscript_location"])
    markdown = "# Final External Claim-to-Code Consistency Report\n\n" + markdown_table(
        frame.columns.tolist(), frame.values.tolist()
    ) + "\n\nEvery numerical claim above is generated from the exact common-sample pipeline.\n"
    return frame, markdown


def main() -> None:
    audit = pd.read_csv(OUT / "common_benchmark_match_audit.csv", dtype={"value": str}).fillna("")
    models = pd.read_csv(OUT / "common_benchmark_regressions.csv")
    pairs = pd.read_csv(OUT / "common_benchmark_pairwise_tests.csv")
    decomposition = pd.read_csv(OUT / "benchmark_period_decomposition.csv")
    placebo = pd.read_csv(OUT / "future_qualification_placebo_inference.csv")
    frozen = json.loads((OUT / "frozen_benchmark_results.json").read_text())

    change_log = build_change_log()
    (OUT / "final_external_verification_changelog.md").write_text(change_log)
    claim_frame, claim_markdown = build_claim_map()
    claim_frame.to_csv(OUT / "final_external_claim_to_code_consistency.csv", index=False)
    (OUT / "final_external_claim_to_code_consistency_report.md").write_text(claim_markdown)

    model_table = []
    for row in models.itertuples(index=False):
        model_table.append([
            row.benchmark, number(row.estimate_pct), number(row.SE_pct),
            f"[{number(row.ci_low_pct)}, {number(row.ci_high_pct)}]",
            pvalue(row.p_value_cluster_t), pvalue(row.p_value_wild_cluster),
            int(row.N), int(row.unique_games), int(row.cluster_count_1),
            number(row.mean_sportsbook_probability, 3), number(row.mean_model_probability, 3),
            number(row.sportsbook_brier, 3), number(row.model_brier, 3),
            number(row.sportsbook_log_loss, 3), number(row.model_log_loss, 3),
        ])

    pair_table = []
    for row in pairs.itertuples(index=False):
        pair_table.append([
            row.contrast, number(row.difference_pct), number(row.SE_pct),
            f"[{number(row.ci_low_pct)}, {number(row.ci_high_pct)}]",
            pvalue(row.p_value_cluster_t), pvalue(row.p_value_stacked_wild_cluster),
        ])

    decomp_table = []
    order = {"full_available": 0, "exact_common_sample": 1, "period_only_2016_2022": 2}
    decomp_view = decomposition.sort_values(["benchmark", "sample_type"], key=lambda x: x.map(order) if x.name == "sample_type" else x)
    for row in decomp_view.itertuples(index=False):
        decomp_table.append([
            row.sample_type, row.benchmark, row.coverage, int(row.N),
            number(row.estimate_pct), number(row.SE_pct),
            f"[{number(row.ci_low_pct)}, {number(row.ci_high_pct)}]",
            pvalue(row.p_value_wild_cluster), number(row.change_from_full_pct),
        ])

    placebo_table = []
    for row in placebo.sort_values("horizon_seasons").itertuples(index=False):
        placebo_table.append([
            int(row.horizon_seasons), number(row.estimate_pct),
            number(row.one_way_team_season_SE_pct), pvalue(row.one_way_clustered_p),
            pvalue(row.raw_wild_bootstrap_p), int(row.raw_wild_p_sorted_rank),
            int(row.holm_multiplier), pvalue(row.holm_adjusted_wild_p),
            number(row.two_way_team_season_game_SE_pct),
            pvalue(row.two_way_team_season_game_p) if not pd.isna(row.two_way_team_season_game_p) else "",
        ])

    complement_table = []
    for label, column in [
        ("Sportsbook", "market_prob"), ("Paine Elo", "paine_probability"),
        ("FiveThirtyEight", "fte_probability"), ("Rolling logit", "rolling_probability"),
    ]:
        complement_table.append([
            label,
            f"{float(audit_lookup(audit, column + '_maximum_abs_pair_sum_minus_one')):.3e}",
            f"{float(audit_lookup(audit, column + '_mean_abs_pair_sum_minus_one')):.3e}",
        ])

    key_paths = list(frozen["input_sha256"].keys()) + [
        "scripts/20_common_benchmark_verification.py",
        "scripts/21_build_external_verification_report.py",
        "outputs/common_benchmark_sample.csv",
        "outputs/common_benchmark_match_audit.csv",
        "outputs/common_benchmark_regressions.csv",
        "outputs/common_benchmark_pairwise_tests.csv",
        "outputs/benchmark_period_decomposition.csv",
        "outputs/future_qualification_placebo_inference.csv",
    ]
    hash_rows = [[path, sha256(ROOT / path)] for path in key_paths]
    head, state = git_state()

    report = f"""# Final External Verification Report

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
| Canonical source team rows | {audit_lookup(audit, 'canonical_team_rows')} |
| Canonical 2016-2022 candidate rows | {audit_lookup(audit, 'canonical_overlap_team_rows')} |
| Paine source rows, full preserved file | {audit_lookup(audit, 'paine_source_rows')} |
| Paine source rows, study period | {audit_lookup(audit, 'paine_study_period_team_rows')} |
| FiveThirtyEight source games / team rows | {audit_lookup(audit, 'fte_source_games')} / {audit_lookup(audit, 'fte_source_team_rows')} |
| Rolling source games / team rows | {audit_lookup(audit, 'rolling_source_games')} / {audit_lookup(audit, 'rolling_source_team_rows')} |
| Paine matched overlap rows / rate | {audit_lookup(audit, 'Paine Elo_matched_overlap_rows')} / {float(audit_lookup(audit, 'Paine Elo_overlap_match_rate')):.1%} |
| FiveThirtyEight matched overlap rows / rate | {audit_lookup(audit, 'Archived FiveThirtyEight_matched_overlap_rows')} / {float(audit_lookup(audit, 'Archived FiveThirtyEight_overlap_match_rate')):.1%} |
| Rolling matched overlap rows / rate | {audit_lookup(audit, 'Prespecified rolling logit_matched_overlap_rows')} / {float(audit_lookup(audit, 'Prespecified rolling logit_overlap_match_rate')):.1%} |
| Rows excluded outside overlap | {audit_lookup(audit, 'outside_common_coverage_rows')} |
| Rows excluded within overlap | {audit_lookup(audit, 'within_overlap_excluded_rows')} |
| Duplicate canonical / Paine / 538 / rolling / common keys | {audit_lookup(audit, 'canonical_duplicate_team_model_keys')} / {audit_lookup(audit, 'paine_duplicate_team_model_keys')} / {audit_lookup(audit, 'fte_duplicate_team_model_keys')} / {audit_lookup(audit, 'rolling_duplicate_team_model_keys')} / {audit_lookup(audit, 'common_duplicate_team_model_keys')} |
| Missing market / Paine / 538 / rolling probabilities in overlap | {audit_lookup(audit, 'overlap_missing_market_prob')} / {audit_lookup(audit, 'overlap_missing_paine_probability')} / {audit_lookup(audit, 'overlap_missing_fte_probability')} / {audit_lookup(audit, 'overlap_missing_rolling_probability')} |
| Out-of-range market / Paine / 538 / rolling probabilities | {audit_lookup(audit, 'overlap_out_of_bounds_market_prob')} / {audit_lookup(audit, 'overlap_out_of_bounds_paine_probability')} / {audit_lookup(audit, 'overlap_out_of_bounds_fte_probability')} / {audit_lookup(audit, 'overlap_out_of_bounds_rolling_probability')} |
| Paine / 538 / rolling outcome mismatches | {audit_lookup(audit, 'paine_outcome_mismatches')} / {audit_lookup(audit, 'fte_outcome_mismatches')} / {audit_lookup(audit, 'rolling_outcome_mismatches')} |
| Games not represented by exactly two distinct team rows | {audit_lookup(audit, 'games_not_exactly_two_rows')} |
| Binary-success rows, all / playoffs | {audit_lookup(audit, 'binary_success_team_rows_all')} / {audit_lookup(audit, 'binary_success_team_rows_playoffs')} |

Paired-probability checks:

{markdown_table(['Probability', 'Maximum absolute pair-sum deviation', 'Mean absolute pair-sum deviation'], complement_table)}

The canonical Paine values differ from the nine-decimal source file by at most
{float(audit_lookup(audit, 'paine_probability_max_abs_file_difference')):.3e};
this is rounding, not an orientation change. The Paine source identifies
{audit_lookup(audit, 'paine_source_neutral_team_rows')} neutral-site team rows.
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

{markdown_table(['Benchmark', 'Est.', 'SE', '95% CI', 'Clustered p', 'Wild p', 'N', 'Games', 'Series', 'Mean book p', 'Mean model p', 'Book Brier', 'Model Brier', 'Book log loss', 'Model log loss'], model_table)}

Each regression uses the same observations and covariate structure: binary
recent-success status, a quadratic in that benchmark's probability, canonical
home and unknown-home controls, playoff-round fixed effects, and season fixed
effects. Standard errors cluster by playoff series. Restricted Rademacher
wild-cluster bootstrap-t inference uses 999 repetitions, base seed 20260626, and
identical weights across the three benchmark equations.

## 4. Pairwise coefficient-difference tests

{markdown_table(['Contrast', 'Difference', 'SE', '95% CI', 'Clustered p', 'Stacked wild p'], pair_table)}

The two-equation stack duplicates each common team row once per compared model,
uses equation-specific probability controls and fixed effects, and clusters the
stack by the shared playoff series. The restriction is the difference between
the two dynasty coefficients. This preserves shared sportsbook probabilities,
team classifications, games, and series dependence.

## 5. Full-sample versus common-sample decomposition

{markdown_table(['Sample', 'Benchmark', 'Coverage', 'N', 'Est.', 'SE', '95% CI', 'Wild p', 'Change from full'], decomp_table)}

Every eligible 2016-2022 canonical row matches all three forecasts. Therefore,
the Paine and rolling `period_only_2016_2022` rows are identical to their exact
common-sample rows: model-match selection contributes nothing beyond the period
restriction. Paine rises by 5.11 points and rolling by 3.92 points when moving
from 2009-2023 to 2016-2022. FiveThirtyEight has no wider full-period sample.
Variation reflects a combination of benchmark choice and calendar period, with
calendar coverage explaining much of the original 4.33-13.13 range.

## 6. Future-qualification placebo inference

{markdown_table(['Horizon', 'Est.', 'One-way SE', 'One-way p', 'Raw wild p', 'Sorted rank', 'Holm multiplier', 'Holm p', 'Two-way SE', 'Two-way p'], placebo_table)}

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

Software: Python {platform.python_version()}; pandas {pd.__version__}; NumPy
{np.__version__}; SciPy {scipy.__version__}. Git HEAD: `{head}`. Repository
state at report generation: **{state}**. Existing unrelated working-tree changes
were not reverted or incorporated into the analysis.

Key SHA-256 hashes:

{markdown_table(['Path', 'SHA-256'], hash_rows)}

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
"""
    (OUT / "final_external_verification_report.md").write_text(report)
    print("Wrote standalone external-verification report, change log, and claim map")


if __name__ == "__main__":
    main()
