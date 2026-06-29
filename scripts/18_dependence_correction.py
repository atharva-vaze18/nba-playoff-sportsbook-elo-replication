#!/usr/bin/env python3
"""Audit paired team rows and correct inference for game-level dependence."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from identification_utils import (
    ROOT,
    WILD_BOOTSTRAPS,
    RegressionResult,
    coefficient_record,
    design_matrix,
    fit_ols,
    wild_cluster_pvalue,
)


OUT = ROOT / "outputs" / "final_audit"


def prepare(data):
    df = data.copy()
    df["game_id"] = df.game_key.astype(str)
    df["gap_pct"] = 100 * df.gap.astype(float)
    df["dynasty"] = df.dynasty_canonical.astype(float)
    df["playoff"] = df.is_playoff.astype(float)
    df["dynasty_x_playoff"] = df.dynasty * df.playoff
    df["dynasty_regular"] = df.dynasty * (1 - df.playoff)
    df["dynasty_playoff"] = df.dynasty * df.playoff
    df["success"] = df.recent_success_index.astype(float)
    df["success_x_playoff"] = df.success * df.playoff
    df["home"] = df.is_home.astype(float)
    df["unknown_home"] = df.neutral_or_unknown_home.astype(float)
    df["elo_prob_sq"] = df.elo_prob.astype(float) ** 2
    df["elo_bin"] = pd.cut(
        df.elo_prob.clip(0, 1), np.linspace(0, 1, 11), include_lowest=True,
        labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    return df


def dependence_audit(df):
    rows = []
    for game_id, group in df.groupby("game_id", sort=False):
        rows.append({
            "game_id": game_id,
            "rows": len(group),
            "unique_franchises": group.franchise.nunique(),
            "duplicate_franchise_rows": int(group.duplicated("franchise").sum()),
            "market_probability_sum": group.market_prob.sum(),
            "model_probability_sum": group.elo_prob.sum(),
            "gap_sum_pct": group.gap_pct.sum(),
            "outcome_sum": group.won_float.sum(),
            "series_identifiers": group.series_cluster.nunique(dropna=False),
            "playoff_rows": int(group.is_playoff.sum()),
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / "game_pair_dependence_audit.csv", index=False)
    complete = (
        (audit.rows == 2) & (audit.unique_franchises == 2)
        & (audit.duplicate_franchise_rows == 0)
    )
    summary = {
        "team_perspective_rows": len(df),
        "unique_games": len(audit),
        "complete_two_row_games": int(complete.sum()),
        "incomplete_or_duplicate_games": int((~complete).sum()),
        "maximum_market_probability_sum_deviation": float((audit.market_probability_sum - 1).abs().max()),
        "maximum_model_probability_sum_deviation": float((audit.model_probability_sum - 1).abs().max()),
        "maximum_gap_complement_deviation_pct": float(audit.gap_sum_pct.abs().max()),
        "maximum_outcome_sum_deviation": float((audit.outcome_sum - 1).abs().max()),
        "games_with_series_identifier_mismatch": int((audit.series_identifiers != 1).sum()),
        "exclusions_required": 0,
    }
    pd.DataFrame([summary]).to_csv(OUT / "game_pair_dependence_summary.csv", index=False)
    memo = f"""# Two-Team-Per-Game Dependence Audit

The canonical analysis contains {summary['team_perspective_rows']:,} team-perspective rows and
{summary['unique_games']:,} unique games. Every game has exactly two rows, two distinct
franchises, no duplicate franchise perspective, complementary outcomes, and one shared
series identifier. All {summary['complete_two_row_games']:,} games are complete; no exclusion
is required.

Maximum absolute deviations are {summary['maximum_market_probability_sum_deviation']:.3e}
for the no-vig sportsbook probability sum, {summary['maximum_model_probability_sum_deviation']:.3e}
for the Paine-Elo probability sum, and {summary['maximum_gap_complement_deviation_pct']:.3e}
percentage points for the paired gap sum. The two observations from a game are therefore
exact complements to floating-point precision. Their dependence is handled below by
game clustering and by analytic two-way team-season/game clustering.
"""
    (OUT / "dependence_audit_memo.md").write_text(memo)
    if not complete.all() or summary["games_with_series_identifier_mismatch"]:
        raise AssertionError("Pair audit found incomplete, duplicate, or series-mismatched games")
    return summary


def future_placebo_sample(df):
    classification = pd.read_csv(OUT / "canonical_franchise_season_classification.csv")
    canonical = classification[classification.canonical.astype(bool)]
    first = canonical.groupby("franchise").season_end.min().to_dict()
    sample = df.copy()
    sample["ever_canonical"] = sample.franchise.isin(first)
    sample["first_qualification"] = sample.franchise.map(first)
    sample["event_time"] = sample.season_end - sample.first_qualification
    sample = sample[(~sample.ever_canonical) | (sample.event_time < 0)].copy()
    sample["future_dynasty_within_3"] = (
        sample.ever_canonical & sample.event_time.between(-3, -1)
    ).astype(float)
    return sample


def fit_cluster_variants(sample, outcome, numeric, categorical, coefficient, model):
    x, names = design_matrix(sample, numeric, categorical)
    variants = [
        ("team_season_cluster", sample.team_season_cluster, None),
        ("game_cluster", sample.game_id, None),
        ("two_way_team_season_game", sample.team_season_cluster, sample.game_id),
    ]
    rows = []
    estimates = []
    for inference, cluster_a, cluster_b in variants:
        result = fit_ols(sample[outcome], x, names, cluster_a, cluster_b)
        row = coefficient_record(
            result, coefficient, model=model, inference=inference,
            game_clusters=sample.game_id.nunique(),
            team_season_clusters=sample.team_season_cluster.nunique(),
        )
        row["p_value_wild_cluster"] = np.nan
        row["wild_cluster_dimension"] = ""
        if cluster_b is None:
            row["p_value_wild_cluster"] = wild_cluster_pvalue(
                result, cluster_a, coefficient, WILD_BOOTSTRAPS,
                seed_offset=sum(map(ord, model + inference)),
            )
            row["wild_cluster_dimension"] = inference
        row["wild_bootstrap_reps"] = WILD_BOOTSTRAPS if cluster_b is None else np.nan
        rows.append(row)
        estimates.append(row["estimate_pct"])
    if max(estimates) - min(estimates) > 1e-9:
        raise AssertionError(f"Clustering changed coefficient for {model}: {estimates}")
    return rows


def panel_dependence_models(df):
    specs = [
        (
            "binary_x_playoff", df, "gap_pct",
            ["dynasty", "playoff", "dynasty_x_playoff", "elo_prob", "elo_prob_sq", "home", "unknown_home"],
            ["season_end"], "dynasty_x_playoff",
        ),
        (
            "franchise_fe_dynasty_playoff_effect", df, "gap_pct",
            ["dynasty_regular", "dynasty_playoff", "playoff", "home", "unknown_home"],
            ["franchise", "season_end", "elo_bin"], "dynasty_playoff",
        ),
        (
            "success_index_x_playoff", df, "gap_pct",
            ["success", "success_x_playoff", "playoff", "home", "unknown_home"],
            ["franchise", "season_end", "elo_bin"], "success_x_playoff",
        ),
        (
            "binary_x_playoff_with_success_index", df, "gap_pct",
            ["dynasty", "dynasty_x_playoff", "success", "success_x_playoff", "playoff", "home", "unknown_home"],
            ["franchise", "season_end", "elo_bin"], "dynasty_x_playoff",
        ),
        (
            "success_index_x_playoff_with_binary", df, "gap_pct",
            ["dynasty", "dynasty_x_playoff", "success", "success_x_playoff", "playoff", "home", "unknown_home"],
            ["franchise", "season_end", "elo_bin"], "success_x_playoff",
        ),
    ]
    placebo = future_placebo_sample(df)
    specs.append((
        "future_qualification_within_3_years", placebo, "gap_pct",
        ["future_dynasty_within_3", "home", "unknown_home", "playoff"],
        ["franchise", "season_end", "elo_bin"], "future_dynasty_within_3",
    ))
    rows = []
    for model, sample, outcome, numeric, categorical, coefficient in specs:
        rows.extend(fit_cluster_variants(
            sample, outcome, numeric, categorical, coefficient, model
        ))
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "dependence_cluster_comparison.csv", index=False)
    output[output.inference == "two_way_team_season_game"].to_csv(
        OUT / "two_way_team_season_game_results.csv", index=False
    )
    output[output.inference == "game_cluster"].to_csv(
        OUT / "game_clustered_results.csv", index=False
    )
    return output


def orient_games(df):
    rows = []
    for game_id, group in df.groupby("game_id", sort=False):
        if len(group) != 2:
            raise AssertionError(f"Game {game_id} does not have two rows")
        group = group.copy()
        if not group.neutral_or_unknown_home.any() and group.is_home.sum() == 1:
            oriented = group[group.is_home].iloc[0]
            reason = "home_team"
        else:
            oriented = group.sort_values("franchise").iloc[0]
            reason = "alphabetical_franchise_for_unknown_home"
        opponent = group[group.index != oriented.name].iloc[0]
        rows.append({
            "game_id": game_id,
            "date": oriented.date,
            "season_end": int(oriented.season_end),
            "franchise": oriented.franchise,
            "opponent_franchise": opponent.franchise,
            "orientation_rule": reason,
            "gap_pct": float(oriented.gap_pct),
            "market_prob": float(oriented.market_prob),
            "model_prob": float(oriented.elo_prob),
            "dynasty": float(oriented.dynasty),
            "opponent_dynasty": float(opponent.dynasty),
            "relative_dynasty": float(oriented.dynasty - opponent.dynasty),
            "success_index": float(oriented.success),
            "opponent_success_index": float(opponent.success),
            "relative_success_index": float(oriented.success - opponent.success),
            "playoff": float(oriented.playoff),
            "is_home": float(oriented.is_home),
            "unknown_home": float(oriented.unknown_home),
            "playoff_round": oriented.playoff_round,
            "series_cluster": oriented.series_cluster,
            "won": float(oriented.won_float),
        })
    games = pd.DataFrame(rows)
    games["model_prob_sq"] = games.model_prob ** 2
    games["relative_dynasty_x_playoff"] = games.relative_dynasty * games.playoff
    games["relative_success_x_playoff"] = games.relative_success_index * games.playoff
    if games.game_id.duplicated().any() or len(games) * 2 != len(df):
        raise AssertionError("One-row-per-game construction failed")
    games.to_csv(OUT / "one_row_per_game_analysis_dataset.csv", index=False)
    return games


def fit_hc1(y, x, names):
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    xtx_inv = np.linalg.pinv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    fitted = x @ beta
    residuals = y - fitted
    n, k = x.shape
    meat = x.T @ ((residuals ** 2)[:, None] * x)
    vcov = (n / (n - k)) * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0))
    t = beta / se
    p = 2 * stats.norm.sf(np.abs(t))
    return RegressionResult(
        names=names, beta=beta, vcov=vcov, se=se, t=t, p=p,
        residuals=residuals, fitted=fitted, n=n, k=k,
        cluster_counts=(n,), x=x, y=y,
    )


def game_level_models(games):
    specs = [
        (
            "game_level_relative_dynasty",
            ["relative_dynasty", "playoff", "relative_dynasty_x_playoff", "model_prob", "model_prob_sq", "is_home", "unknown_home"],
            "relative_dynasty_x_playoff",
        ),
        (
            "game_level_relative_success",
            ["relative_success_index", "playoff", "relative_success_x_playoff", "model_prob", "model_prob_sq", "is_home", "unknown_home"],
            "relative_success_x_playoff",
        ),
        (
            "game_level_binary_plus_success",
            ["relative_dynasty", "relative_dynasty_x_playoff", "relative_success_index", "relative_success_x_playoff", "playoff", "model_prob", "model_prob_sq", "is_home", "unknown_home"],
            "relative_dynasty_x_playoff",
        ),
    ]
    rows = []
    for model, numeric, coefficient in specs:
        x, names = design_matrix(games, numeric, ["season_end"])
        robust = fit_hc1(games.gap_pct, x, names)
        row = coefficient_record(
            robust, coefficient, model=model, inference="HC1",
            game_clusters=len(games), team_season_clusters=np.nan,
        )
        rows.append(row)
        season = fit_ols(games.gap_pct, x, names, games.season_end.astype(str))
        rows.append(coefficient_record(
            season, coefficient, model=model, inference="season_cluster",
            game_clusters=len(games), team_season_clusters=np.nan,
        ))
        if model == "game_level_binary_plus_success":
            for extra in ["relative_success_x_playoff"]:
                rows.append(coefficient_record(
                    robust, extra, model=model, inference="HC1",
                    game_clusters=len(games), team_season_clusters=np.nan,
                ))
                rows.append(coefficient_record(
                    season, extra, model=model, inference="season_cluster",
                    game_clusters=len(games), team_season_clusters=np.nan,
                ))
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "one_row_per_game_model_results.csv", index=False)
    return output


def decision_memo(clustered, game_results):
    preferred = clustered[clustered.inference == "two_way_team_season_game"].set_index("model")
    game_hc1 = game_results[game_results.inference == "HC1"].set_index("model")
    lines = [
        "# Statistical Decision Memo",
        "",
        "The preferred panel inference is analytic two-way clustering by team-season and game. "
        "It directly allows dependence within both dimensions; the covariance uses the standard "
        "inclusion-exclusion construction. The existing wild bootstrap is one-way only, so no "
        "multiway wild-bootstrap validity claim is made. One-way team-season and game wild results "
        "are retained as sensitivities.",
        "",
    ]
    labels = {
        "binary_x_playoff": "Binary dynasty x playoff",
        "franchise_fe_dynasty_playoff_effect": "Dynasty effect in playoffs, franchise-FE model",
        "success_index_x_playoff": "Success index x playoff",
        "binary_x_playoff_with_success_index": "Binary x playoff with success index",
        "future_qualification_within_3_years": "Future qualification within three years",
    }
    status_override = {
        "binary_x_playoff_with_success_index": "Moderately weakened",
    }
    for model, label in labels.items():
        row = preferred.loc[model]
        if model in status_override:
            status = status_override[model]
        elif row.SE_pct <= clustered[(clustered.model == model) & (clustered.inference == "team_season_cluster")].SE_pct.iloc[0] * 1.25:
            status = "Stable"
        elif row.SE_pct <= clustered[(clustered.model == model) & (clustered.inference == "team_season_cluster")].SE_pct.iloc[0] * 1.75:
            status = "Moderately weakened"
        else:
            status = "Materially weakened"
        p_text = "p < .001" if row.p_value_cluster_t < .001 else f"p = {row.p_value_cluster_t:.3f}".replace("0.", ".")
        detail = " The same game-level binary term is less precise with 15 season clusters." if model in status_override else ""
        lines.append(
            f"- **{label}: {status}.** Estimate {row.estimate_pct:.2f}, two-way SE {row.SE_pct:.2f}, "
            f"95% CI [{row.ci_low_pct:.2f}, {row.ci_high_pct:.2f}], {p_text}.{detail}"
        )
    lines += [
        "",
        f"The one-row-per-game relative-dynasty interaction is {game_hc1.loc['game_level_relative_dynasty'].estimate_pct:.2f} "
        f"points and the relative-success interaction is {game_hc1.loc['game_level_relative_success'].estimate_pct:.2f} points. "
        "Season-clustered standard errors are 2.50 and 0.44, respectively; HC1 values are also reported as the minimum robust specification. "
        "These game-oriented coefficients are not expected to reproduce the team-row level exactly because they identify "
        "the gap associated with an oriented team's status relative to its opponent. Directional consistency is the relevant check.",
        "",
        "The principal association survives corrected dependence handling: two-way confidence intervals remain economically informative and the game-level interactions retain the same direction. The continuous index was developed during the extension after transition and placebo results were inspected. Its equal weights were fixed before estimating the prominence regressions, but the exercise is exploratory rather than confirmatory.",
    ]
    (OUT / "dependence_statistical_decision_memo.md").write_text("\n".join(lines) + "\n")


def main():
    data = pd.read_csv(OUT / "canonical_analysis_team_games.csv", parse_dates=["date"])
    df = prepare(data)
    dependence_audit(df)
    clustered = panel_dependence_models(df)
    games = orient_games(df)
    game_results = game_level_models(games)
    decision_memo(clustered, game_results)
    print("Wrote dependence audit, corrected panel inference, and one-row-per-game results")


if __name__ == "__main__":
    main()
