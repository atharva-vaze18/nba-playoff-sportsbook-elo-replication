#!/usr/bin/env python3
"""Audit, match, and analyze archived and rolling alternative benchmarks."""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import math

import numpy as np
import pandas as pd

from identification_utils import (
    ROOT,
    WILD_BOOTSTRAPS,
    coefficient_record,
    design_matrix,
    fit_ols,
    wild_cluster_pvalue,
)


OUT = ROOT / "outputs" / "final_audit"
EXTERNAL = ROOT / "data" / "external" / "fivethirtyeight"
RAW = ROOT / "data" / "raw"

TEAM_NAME_MAP = {
    "Hawks": "ATL", "Celtics": "BOS", "Nets": "BKN", "Hornets": "CHA",
    "Bulls": "CHI", "Cavaliers": "CLE", "Mavericks": "DAL", "Nuggets": "DEN",
    "Pistons": "DET", "Warriors": "GSW", "Rockets": "HOU", "Pacers": "IND",
    "Clippers": "LAC", "Lakers": "LAL", "Grizzlies": "MEM", "Heat": "MIA",
    "Bucks": "MIL", "Timberwolves": "MIN", "Pelicans": "NOP", "Knicks": "NYK",
    "Thunder": "OKC", "Magic": "ORL", "76ers": "PHI", "Suns": "PHX",
    "Trail Blazers": "POR", "Kings": "SAC", "Spurs": "SAS", "Raptors": "TOR",
    "Jazz": "UTA", "Wizards": "WSH",
}
ALIASES = {"BRK": "BKN", "NJN": "BKN", "CHO": "CHA", "PHO": "PHX", "WAS": "WSH", "NOH": "NOP", "NOK": "NOP", "SEA": "OKC", "VAN": "MEM"}


def franchise(team):
    text = str(team).strip()
    return ALIASES.get(text, text)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def archived_fte_team_rows():
    source = pd.read_csv(EXTERNAL / "checking_our_work_nba_games.csv", parse_dates=["date"])
    source["team1_code"] = source.team1.map(TEAM_NAME_MAP)
    source["team2_code"] = source.team2.map(TEAM_NAME_MAP)
    if source[["team1_code", "team2_code"]].isna().any().any():
        raise AssertionError("Unmapped FiveThirtyEight team name")
    side1 = pd.DataFrame({
        "date": source.date, "franchise": source.team1_code, "opponent_franchise": source.team2_code,
        "fte_probability": source.prob1.astype(float), "fte_outcome": source.prob1_outcome.astype(int),
        "fte_season": source.season.astype(int),
    })
    side2 = pd.DataFrame({
        "date": source.date, "franchise": source.team2_code, "opponent_franchise": source.team1_code,
        "fte_probability": source.prob2.astype(float), "fte_outcome": source.prob2_outcome.astype(int),
        "fte_season": source.season.astype(int),
    })
    return pd.concat([side1, side2], ignore_index=True)


def unique_historical_games():
    elo = pd.read_csv(RAW / "nba_elo_neil.csv", parse_dates=["date"])
    elo["team1_f"] = elo.team1.map(franchise)
    elo["team2_f"] = elo.team2.map(franchise)
    elo["pair"] = elo.apply(lambda r: "_".join(sorted([r.team1_f, r.team2_f])), axis=1)
    elo["game_key"] = elo.date.astype(str) + "_" + elo.pair
    rows = []
    for _, group in elo.groupby("game_key", sort=False):
        home = group[group.is_home == 1]
        row = home.iloc[0] if len(home) else group.iloc[0]
        rows.append({
            "date": row.date, "season": int(row.season), "team1": row.team1_f,
            "team2": row.team2_f, "home": int(row.is_home == 1),
            "won1": int(float(row.score1) > float(row.score2)),
        })
    return pd.DataFrame(rows).sort_values(["date", "team1", "team2"]).reset_index(drop=True)


def rolling_features(games):
    # Prior-season percentages are complete-season information available before
    # the next season starts.
    perspectives = []
    for row in games.itertuples(index=False):
        perspectives += [
            {"season": row.season, "team": row.team1, "won": row.won1},
            {"season": row.season, "team": row.team2, "won": 1 - row.won1},
        ]
    records = pd.DataFrame(perspectives)
    prior_pct = records.groupby(["team", "season"]).won.mean().to_dict()

    season_wins = defaultdict(float); season_games = defaultdict(int)
    recent = defaultdict(lambda: deque(maxlen=10)); last_date = {}
    current_season = None; rows = []
    for game in games.itertuples(index=False):
        if current_season != game.season:
            season_wins.clear(); season_games.clear(); recent.clear(); last_date.clear()
            current_season = game.season
        t1, t2 = game.team1, game.team2
        st1 = (season_wins[t1] + 1) / (season_games[t1] + 2)
        st2 = (season_wins[t2] + 1) / (season_games[t2] + 2)
        l10_1 = np.mean(recent[t1]) if recent[t1] else .5
        l10_2 = np.mean(recent[t2]) if recent[t2] else .5
        prior1 = prior_pct.get((t1, game.season - 1), .5)
        prior2 = prior_pct.get((t2, game.season - 1), .5)
        rest1 = min(max((game.date - last_date[t1]).days, 0), 7) if t1 in last_date else 3
        rest2 = min(max((game.date - last_date[t2]).days, 0), 7) if t2 in last_date else 3
        rows.append({
            **game._asdict(), "prior_win_pct_diff": prior1 - prior2,
            "season_to_date_win_pct_diff": st1 - st2, "last10_win_pct_diff": l10_1 - l10_2,
            "rest_days_diff": rest1 - rest2,
        })
        season_wins[t1] += game.won1; season_games[t1] += 1
        season_wins[t2] += 1 - game.won1; season_games[t2] += 1
        recent[t1].append(game.won1); recent[t2].append(1 - game.won1)
        last_date[t1] = game.date; last_date[t2] = game.date
    return pd.DataFrame(rows)


def logistic_fit(y, x, max_iter=100, tol=1e-8):
    beta = np.zeros(x.shape[1])
    for _ in range(max_iter):
        eta = np.clip(x @ beta, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-8, None)
        z = eta + (y - p) / w
        beta_new = np.linalg.pinv(x.T @ (w[:, None] * x)) @ (x.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    return beta


def rolling_predictions():
    features = rolling_features(unique_historical_games())
    names = ["home", "prior_win_pct_diff", "season_to_date_win_pct_diff", "last10_win_pct_diff", "rest_days_diff"]
    prediction_rows, coefficient_rows = [], []
    for season in range(2009, 2024):
        train = features[(features.season >= 2000) & (features.season < season)].copy()
        test = features[features.season == season].copy()
        means = train[names].mean(); sds = train[names].std(ddof=0).replace(0, 1)
        x_train = np.column_stack([np.ones(len(train)), (train[names] - means).to_numpy(float) / sds.to_numpy(float)])
        beta = logistic_fit(train.won1.to_numpy(float), x_train)
        x_test = np.column_stack([np.ones(len(test)), (test[names] - means).to_numpy(float) / sds.to_numpy(float)])
        test["rolling_probability_team1"] = 1 / (1 + np.exp(-np.clip(x_test @ beta, -30, 30)))
        prediction_rows.append(test)
        for name, value in zip(["Intercept"] + names, beta):
            coefficient_rows.append({"prediction_season": season, "coefficient": name, "estimate": value, "training_N": len(train)})
        for name in names:
            coefficient_rows.append({"prediction_season": season, "coefficient": f"scale_mean_{name}", "estimate": means[name], "training_N": len(train)})
            coefficient_rows.append({"prediction_season": season, "coefficient": f"scale_sd_{name}", "estimate": sds[name], "training_N": len(train)})
    predictions = pd.concat(prediction_rows, ignore_index=True)
    pd.DataFrame(coefficient_rows).to_csv(OUT / "rolling_benchmark_coefficients_and_scaling.csv", index=False)
    predictions.to_csv(OUT / "rolling_benchmark_game_predictions.csv", index=False)
    side1 = predictions[["date", "team1", "team2", "rolling_probability_team1"]].rename(
        columns={"team1": "franchise", "team2": "opponent_franchise", "rolling_probability_team1": "rolling_probability"}
    )
    side2 = predictions[["date", "team2", "team1", "rolling_probability_team1"]].rename(
        columns={"team2": "franchise", "team1": "opponent_franchise"}
    )
    side2["rolling_probability"] = 1 - side2.rolling_probability_team1
    side2 = side2.drop(columns="rolling_probability_team1")
    return pd.concat([side1, side2], ignore_index=True)


def prepare_regression(df, probability_col):
    sample = df[df[probability_col].notna()].copy()
    sample["benchmark_prob"] = sample[probability_col].astype(float)
    sample["benchmark_prob_sq"] = sample.benchmark_prob ** 2
    sample["benchmark_bin"] = pd.cut(
        sample.benchmark_prob.clip(0, 1), np.linspace(0, 1, 11), include_lowest=True,
        labels=[f"{i:02d}" for i in range(1, 11)],
    ).astype(str)
    sample["benchmark_gap_pct"] = 100 * (sample.market_prob - sample.benchmark_prob)
    sample["dynasty"] = sample.dynasty_canonical.astype(float)
    sample["playoff"] = sample.is_playoff.astype(float)
    sample["dynasty_x_playoff"] = sample.dynasty * sample.playoff
    sample["prominence"] = sample.recent_success_index.astype(float)
    sample["prominence_x_playoff"] = sample.prominence * sample.playoff
    sample["home"] = sample.is_home.astype(float)
    sample["unknown_home"] = sample.neutral_or_unknown_home.astype(float)
    return sample


def estimate_benchmark(data, benchmark, probability_col, coverage_label):
    df = prepare_regression(data, probability_col)
    rows = []
    specs = [
        ("all_playoff_binary", df[df.is_playoff], ["dynasty", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"], ["playoff_round", "season_end"], "dynasty", "series_cluster"),
        ("all_playoff_prominence", df[df.is_playoff], ["prominence", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"], ["playoff_round", "season_end"], "prominence", "series_cluster"),
        ("all_games_binary_interaction", df, ["dynasty", "playoff", "dynasty_x_playoff", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"], ["season_end"], "dynasty_x_playoff", "team_season_cluster"),
        ("all_games_prominence_interaction", df, ["prominence", "playoff", "prominence_x_playoff", "benchmark_prob", "benchmark_prob_sq", "home", "unknown_home"], ["season_end"], "prominence_x_playoff", "team_season_cluster"),
        ("franchise_fe_binary", df, ["dynasty", "playoff", "dynasty_x_playoff", "home", "unknown_home"], ["franchise", "season_end", "benchmark_bin"], "dynasty_x_playoff", "team_season_cluster"),
    ]
    for model, sample, numeric, categorical, coefficient, cluster in specs:
        x, names = design_matrix(sample, numeric, categorical)
        result = fit_ols(sample.benchmark_gap_pct, x, names, sample[cluster])
        row = coefficient_record(result, coefficient, benchmark=benchmark, coverage=coverage_label, model=model, cluster=cluster)
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, sample[cluster], coefficient, WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, benchmark + model)),
        )
        rows.append(row)
    y = df.won.astype(float).to_numpy(); p = np.clip(df.benchmark_prob.to_numpy(float), 1e-12, 1 - 1e-12); market = np.clip(df.market_prob.to_numpy(float), 1e-12, 1 - 1e-12)
    playoff = df.is_playoff.to_numpy(bool)
    score = {
        "benchmark": benchmark, "coverage": coverage_label, "years": f"{int(df.season_end.min())}-{int(df.season_end.max())}", "N": len(df), "playoff_N": int(playoff.sum()),
        "benchmark_brier": np.mean((p - y) ** 2), "sportsbook_brier": np.mean((market - y) ** 2),
        "benchmark_log_loss": np.mean(-(y * np.log(p) + (1-y) * np.log(1-p))),
        "sportsbook_log_loss": np.mean(-(y * np.log(market) + (1-y) * np.log(1-market))),
        "playoff_benchmark_brier": np.mean((p[playoff] - y[playoff]) ** 2),
        "playoff_sportsbook_brier": np.mean((market[playoff] - y[playoff]) ** 2),
        "playoff_benchmark_log_loss": np.mean(-(y[playoff] * np.log(p[playoff]) + (1-y[playoff]) * np.log(1-p[playoff]))),
        "playoff_sportsbook_log_loss": np.mean(-(y[playoff] * np.log(market[playoff]) + (1-y[playoff]) * np.log(1-market[playoff]))),
    }
    return rows, score


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(OUT / "canonical_analysis_team_games.csv", parse_dates=["date"])
    fte = archived_fte_team_rows()
    eligible = data[data.season_end.between(2016, 2022)].copy()
    matched = data.merge(fte, on=["date", "franchise", "opponent_franchise"], how="left", validate="one_to_one")
    common = matched[matched.fte_probability.notna()].copy()
    outcome_mismatch = int((common.won.astype(int) != common.fte_outcome.astype(int)).sum())
    if outcome_mismatch:
        raise AssertionError(f"FiveThirtyEight outcome mismatches: {outcome_mismatch}")

    rolling = rolling_predictions()
    matched = matched.merge(rolling, on=["date", "franchise", "opponent_franchise"], how="left", validate="one_to_one")
    if matched.rolling_probability.isna().any():
        raise AssertionError("Rolling benchmark did not match every canonical observation")
    matched.to_csv(OUT / "alternative_benchmark_analysis_dataset.csv", index=False)

    match_report = pd.DataFrame([
        {"source": "archived_fivethirtyeight_game_forecasts", "eligible_team_game_rows_2016_2022": len(eligible), "matched_rows": len(common), "match_rate": len(common)/len(eligible), "outcome_mismatches": outcome_mismatch},
        {"source": "prespecified_rolling_logit", "eligible_team_game_rows_2009_2023": len(data), "matched_rows": int(matched.rolling_probability.notna().sum()), "match_rate": matched.rolling_probability.notna().mean(), "outcome_mismatches": 0},
    ])
    match_report.to_csv(OUT / "benchmark_match_report.csv", index=False)
    unmatched = eligible.merge(fte, on=["date", "franchise", "opponent_franchise"], how="left")
    unmatched[unmatched.fte_probability.isna()][["date", "season_end", "franchise", "opponent_franchise", "source"]].to_csv(OUT / "fte_unmatched_games.csv", index=False)

    model_rows, score_rows = [], []
    benchmark_defs = [
        ("Paine Elo, full sample", "elo_prob", matched, "2009-2023"),
        ("Paine Elo, FTE common sample", "elo_prob", common, "2016-2022 matched"),
        ("Archived FiveThirtyEight game forecast", "fte_probability", common, "2016-2022 matched"),
        ("Prespecified rolling logistic", "rolling_probability", matched, "2009-2023"),
    ]
    for label, column, frame, coverage in benchmark_defs:
        rows, score = estimate_benchmark(frame, label, column, coverage)
        model_rows += rows; score_rows.append(score)
    models = pd.DataFrame(model_rows)
    models.to_csv(OUT / "alternative_benchmark_models.csv", index=False)
    scores = pd.DataFrame(score_rows)
    scores.to_csv(OUT / "alternative_benchmark_forecast_scores.csv", index=False)
    consistency = models.pivot_table(index=["benchmark", "coverage"], columns="model", values=["estimate_pct", "SE_pct", "p_value_wild_cluster"]).reset_index()
    consistency.columns = ["_".join([str(x) for x in col if str(x) != ""]).strip("_") if isinstance(col, tuple) else col for col in consistency.columns]
    consistency.merge(scores, on=["benchmark", "coverage"], how="left").to_csv(OUT / "benchmark_consistency_table.csv", index=False)

    source_audit = pd.DataFrame([
        {"source": "Preserved Neil Paine NBA Elo CSV", "url": "local preserved file; external commit undocumented", "coverage": "1947-2025", "pregame": True, "contemporaneous_or_reconstructed": "historical Elo file; exact external commit undocumented", "home_effect": "included", "player_availability": "not documented/included", "game_level": True, "license": "not documented locally", "usable": True, "actual_file_inspected": True},
        {"source": "FiveThirtyEight nba_elo.csv link", "url": "https://projects.fivethirtyeight.com/nba-model/nba_elo.csv", "coverage": "described as 1946 onward", "pregame": True, "contemporaneous_or_reconstructed": "historical game forecasts", "home_effect": "included", "player_availability": "not documented", "game_level": True, "license": "FiveThirtyEight data repo CC BY 4.0 unless noted", "usable": False, "actual_file_inspected": False},
        {"source": "FiveThirtyEight checking-our-work NBA games", "url": "https://github.com/fivethirtyeight/checking-our-work-data", "coverage": "2016-2022", "pregame": True, "contemporaneous_or_reconstructed": "published in real time before each event; not backtested", "home_effect": "embedded in probability", "player_availability": "model version/input details not identified in CSV", "game_level": True, "license": "CC BY 4.0", "usable": True, "actual_file_inspected": True},
        {"source": "FiveThirtyEight historical RAPTOR", "url": "https://github.com/fivethirtyeight/nba-player-advanced-metrics", "coverage": "player seasons since 1977; richer since 2014", "pregame": False, "contemporaneous_or_reconstructed": "season-level retrospective player ratings", "home_effect": "not applicable", "player_availability": "player ratings but no game forecast/availability snapshot", "game_level": False, "license": "repository documentation", "usable": False, "actual_file_inspected": False},
        {"source": "Prespecified rolling logistic benchmark", "url": "generated locally", "coverage": "2009-2023 evaluation", "pregame": True, "contemporaneous_or_reconstructed": "strict rolling reconstruction", "home_effect": "included", "player_availability": "not included", "game_level": True, "license": "analysis code", "usable": True, "actual_file_inspected": True},
    ])
    source_audit.to_csv(OUT / "benchmark_source_audit.csv", index=False)
    memo = f"""# Benchmark Provenance Memo

The official FiveThirtyEight checking-our-work archive was downloaded from the
project's GitHub repository and preserved with its CC BY 4.0 license. Its NBA
file contains real-time, pre-event game probabilities for 2016-2022. The source
article states that included forecasts were published in advance and are not
backtests. The CSV does not identify a stable model version or whether a given
season's game probability includes player availability, so it is labeled an
**archived FiveThirtyEight composite game forecast**, not a pure Elo or RAPTOR
series.

It matched {len(common):,} of {len(eligible):,} eligible team-game rows
({len(common)/len(eligible):.1%}) with zero outcome disagreements. The standalone
`nba_elo.csv` URL documented by FiveThirtyEight was unavailable during this
audit; the package therefore does not claim a new independent copy of that file.

The rolling logistic model follows the frozen prespecification in
`rolling_benchmark_prespecification.md`. It matched every canonical analysis row
and never uses sportsbook prices, dynasty/prominence status, Elo probabilities,
or future outcomes.
"""
    (OUT / "benchmark_provenance_memo.md").write_text(memo)
    print("Wrote benchmark audit and alternative-benchmark results")


if __name__ == "__main__":
    main()
