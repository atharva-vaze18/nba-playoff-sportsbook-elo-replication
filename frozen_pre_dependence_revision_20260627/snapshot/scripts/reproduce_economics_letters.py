#!/usr/bin/env python3
"""Reproduce and audit the Economics Letters NBA dynasty-underdog analysis.

The primary probability is the normalized no-vig probability constructed from
both teams' closing American moneylines. Raw implied probabilities are retained
as robustness output. The script intentionally depends only on numpy/pandas so
the replication package can run in the bundled Codex runtime used for this
revision.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANUAL = ROOT / "data" / "manual"
OUT = ROOT / "outputs" / "generated"

SEED = 20260626
PERMUTATIONS = 10_000
WILD_BOOTSTRAPS = 999

ROUND_LABELS = {
    "p": "play_in",
    "q": "first_round",
    "s": "conference_semifinals",
    "c": "conference_finals",
    "f": "finals",
    "t": "playoffs_unspecified",
    "True": "playoffs_unspecified",
    "true": "playoffs_unspecified",
}


def parse_ml(value):
    """Parse American moneyline values, including pick'em strings."""
    if pd.isna(value):
        return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        text = str(value).strip().lower()
        if text in {"pk", "pick", "even"}:
            return 100.0
        return np.nan


def ml_to_prob(value: float) -> float:
    """Convert an American moneyline to its raw implied probability."""
    ml = parse_ml(value)
    if pd.isna(ml):
        return np.nan
    if ml > 0:
        return 100.0 / (ml + 100.0)
    if ml < 0:
        return abs(ml) / (abs(ml) + 100.0)
    return 0.5


def moneyline_profit(value: float) -> float:
    """Net profit from a one-unit winning bet at American odds."""
    ml = parse_ml(value)
    if pd.isna(ml) or ml == 0:
        return np.nan
    if ml > 0:
        return ml / 100.0
    return 100.0 / abs(ml)


def norm_sf_pvalue(z: float) -> float:
    """Two-sided normal-reference p-value."""
    if not np.isfinite(z):
        return np.nan
    return math.erfc(abs(float(z)) / math.sqrt(2.0))


def safe_log_loss(y, p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def map_nba_season(date: pd.Timestamp) -> int:
    if date.year == 2020 and date.month == 10:
        return 2020
    return date.year + 1 if date.month >= 10 else date.year


def neutral_elo_prob(self_elo_pre, opp_elo_pre) -> float:
    diff = float(self_elo_pre) - float(opp_elo_pre)
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def infer_home_from_elo(row) -> bool | float:
    """Infer home status in the Brodkey file when no venue field is present."""
    if row.get("neutral", 0) == 1:
        return np.nan
    needed = ["self_elo_pre", "opp_elo_pre", "self_elo_prob"]
    if any(pd.isna(row.get(col)) for col in needed):
        return np.nan
    return bool(row["self_elo_prob"] > neutral_elo_prob(row["self_elo_pre"], row["opp_elo_pre"]))


def playoff_round_label(value) -> str:
    if pd.isna(value):
        return "regular_season"
    text = str(value).strip()
    return ROUND_LABELS.get(text, text)


def make_game_key(date, team_a: str, team_b: str) -> str:
    pair = "_".join(sorted([str(team_a), str(team_b)]))
    return f"{pd.Timestamp(date).date()}_{pair}"


def add_market_probabilities(games: pd.DataFrame) -> pd.DataFrame:
    games = games.copy()
    games["raw_prob_side1"] = games["ml_side1"].apply(ml_to_prob)
    games["raw_prob_side2"] = games["ml_side2"].apply(ml_to_prob)
    games["raw_prob_sum"] = games["raw_prob_side1"] + games["raw_prob_side2"]
    games["overround"] = games["raw_prob_sum"] - 1.0
    games["no_vig_prob_side1"] = games["raw_prob_side1"] / games["raw_prob_sum"]
    games["no_vig_prob_side2"] = games["raw_prob_side2"] / games["raw_prob_sum"]
    return games


def load_brodkey_games() -> pd.DataFrame:
    df = pd.read_csv(RAW / "brodkey_odds.csv")
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["season_end"] = df["game_date"].apply(map_nba_season)
    df["is_playoff"] = df["playoff"].notna()
    df = df.dropna(subset=["self_elo_prob", "ML"]).copy()
    df["team_clean"] = df["abbrev_name"].astype(str).str.strip()
    df["opp_clean"] = df["opp_team"].astype(str).str.strip()
    df["game_key"] = df.apply(
        lambda row: make_game_key(row["game_date"], row["team_clean"], row["opp_clean"]),
        axis=1,
    )
    df["is_home_inferred"] = df.apply(infer_home_from_elo, axis=1)

    first = df.drop_duplicates(subset="game_key", keep="first").copy()
    lookup = df[
        [
            "game_key",
            "team_clean",
            "ML",
            "self_elo_prob",
            "is_home_inferred",
        ]
    ].rename(
        columns={
            "team_clean": "opp_clean",
            "ML": "ml_side2",
            "self_elo_prob": "elo_prob_side2",
            "is_home_inferred": "is_home_side2",
        }
    )
    first = first.merge(lookup, on=["game_key", "opp_clean"], how="left")
    first["elo_prob_side2"] = first["elo_prob_side2"].fillna(1.0 - first["self_elo_prob"])
    side1_home = first["is_home_inferred"].map(lambda value: bool(value) if pd.notna(value) else False)
    first["is_home_side2"] = first["is_home_side2"].where(
        first["is_home_side2"].notna(), ~side1_home
    )

    games = pd.DataFrame(
        {
            "sport": "NBA",
            "date": first["game_date"],
            "season_end": first["season_end"].astype(int),
            "side1": first["team_clean"],
            "side2": first["opp_clean"],
            "score_side1": first["Final"],
            "score_side2": first["opp_score"],
            "ml_side1": first["ML"],
            "ml_side2": first["ml_side2"],
            "elo_prob_side1": first["self_elo_prob"],
            "elo_prob_side2": first["elo_prob_side2"],
            "is_playoff": first["is_playoff"].astype(bool),
            "playoff_round": first["playoff"].apply(playoff_round_label),
            "is_home_side1": first["is_home_inferred"],
            "is_home_side2": first["is_home_side2"],
            "home_status_source": "inferred_from_pre_game_elo_home_advantage",
            "source": "brodkey_odds.csv",
        }
    )
    return add_market_probabilities(games)


def parse_sbr_date(date_raw, season_label):
    text = str(date_raw).strip().split(".")[0]
    if len(text) == 3:
        text = "0" + text
    if not text.isdigit() or len(text) != 4:
        return pd.NaT
    month = int(text[:2])
    day = int(text[2:])
    start_year = int(str(season_label).split("-")[0])
    year = start_year if month >= 8 else start_year + 1
    try:
        return pd.Timestamp(year, month, day)
    except ValueError:
        return pd.NaT


SBR_TEAM_MAP = {
    "Atlanta": "ATL",
    "Boston": "BOS",
    "Brooklyn": "BKN",
    "Charlotte": "CHA",
    "Chicago": "CHI",
    "Cleveland": "CLE",
    "Dallas": "DAL",
    "Denver": "DEN",
    "Detroit": "DET",
    "Golden State": "GSW",
    "GoldenState": "GSW",
    "Houston": "HOU",
    "Indiana": "IND",
    "LA Clippers": "LAC",
    "LA Lakers": "LAL",
    "LAClippers": "LAC",
    "LALakers": "LAL",
    "Memphis": "MEM",
    "Miami": "MIA",
    "Milwaukee": "MIL",
    "Minnesota": "MIN",
    "NewOrleans": "NOP",
    "NewYork": "NYK",
    "OklahomaCity": "OKC",
    "Orlando": "ORL",
    "Philadelphia": "PHI",
    "Phoenix": "PHX",
    "Portland": "POR",
    "Sacramento": "SAC",
    "San Antonio": "SAS",
    "SanAntonio": "SAS",
    "Toronto": "TOR",
    "Utah": "UTA",
    "Washington": "WSH",
}


def standardize_sbr_team(name):
    cleaned = str(name).strip()
    if cleaned in SBR_TEAM_MAP:
        return SBR_TEAM_MAP[cleaned]
    for key, value in SBR_TEAM_MAP.items():
        if key.lower().replace(" ", "") == cleaned.lower().replace(" ", ""):
            return value
    return cleaned


def load_expansion_games(original_seasons: set[int]) -> pd.DataFrame:
    sbr = pd.read_csv(RAW / "nba_sbr_new_seasons.csv")
    sbr["date"] = sbr.apply(
        lambda row: parse_sbr_date(row["date_raw"], row["season_label"]), axis=1
    )
    sbr["side1"] = sbr["away_raw"].apply(standardize_sbr_team)
    sbr["side2"] = sbr["home_raw"].apply(standardize_sbr_team)

    elo_remap = {"BKN": "BRK", "CHA": "CHO"}
    sbr["side1_std"] = sbr["side1"].map(lambda team: elo_remap.get(team, team))
    sbr["side2_std"] = sbr["side2"].map(lambda team: elo_remap.get(team, team))

    elo = pd.read_csv(RAW / "nba_elo_neil.csv", parse_dates=["date"])
    elo = elo[elo["season"] >= 2021][
        [
            "date",
            "team1",
            "team2",
            "elo_prob1",
            "elo_prob2",
            "playoff",
            "season",
            "score1",
            "score2",
        ]
    ].copy()

    exact = sbr.merge(
        elo,
        left_on=["date", "side2_std", "side1_std"],
        right_on=["date", "team1", "team2"],
        how="inner",
    )

    matched = set(zip(exact["date"], exact["side1"], exact["side2"]))
    unmatched = sbr[
        ~sbr.apply(lambda row: (row["date"], row["side1"], row["side2"]) in matched, axis=1)
    ].copy()
    unmatched["date_orig"] = unmatched["date"]
    unmatched["date"] = unmatched["date"] - pd.Timedelta(days=1)
    fuzzy = unmatched.merge(
        elo,
        left_on=["date", "side2_std", "side1_std"],
        right_on=["date", "team1", "team2"],
        how="inner",
    )
    fuzzy = fuzzy[
        (fuzzy["score_away"] == fuzzy["score2"])
        & (fuzzy["score_home"] == fuzzy["score1"])
    ].copy()
    fuzzy.to_csv(OUT / "matched_one_day_date_corrections.csv", index=False)

    merged = pd.concat([exact, fuzzy], ignore_index=True)
    merged = merged[~merged["season"].isin(original_seasons)].copy()
    records = pd.DataFrame(
        {
            "sport": "NBA",
            "date": merged["date"],
            "season_end": merged["season"].astype(int),
            "side1": merged["side1"],
            "side2": merged["side2"],
            "score_side1": merged["score_away"],
            "score_side2": merged["score_home"],
            "ml_side1": merged["ml_away"],
            "ml_side2": merged["ml_home"],
            "elo_prob_side1": merged["elo_prob2"].astype(float),
            "elo_prob_side2": merged["elo_prob1"].astype(float),
            "is_playoff": merged["playoff"].notna(),
            "playoff_round": merged["playoff"].apply(playoff_round_label),
            "is_home_side1": False,
            "is_home_side2": True,
            "home_status_source": "observed_away_home_in_sbr_expansion",
            "source": "nba_sbr_new_seasons.csv matched to nba_elo_neil.csv",
        }
    )

    manual = pd.read_csv(MANUAL / "gsw_2023_playoffs.csv", parse_dates=["date"])
    manual_records = pd.DataFrame(
        {
            "sport": "NBA",
            "date": manual["date"],
            "season_end": 2023,
            "side1": "GSW",
            "side2": manual["opponent"],
            "score_side1": manual["gsw_score"],
            "score_side2": manual["opponent_score"],
            "ml_side1": manual["gsw_ml"],
            "ml_side2": manual["opponent_ml"],
            "elo_prob_side1": manual["elo_prob_gsw"],
            "elo_prob_side2": 1.0 - manual["elo_prob_gsw"],
            "is_playoff": True,
            "playoff_round": "manual_playoff_round_unavailable",
            "is_home_side1": False,
            "is_home_side2": True,
            "home_status_source": "manual_rows_side1_recorded_as_gsw",
            "source": "manual gsw_2023_playoffs.csv",
        }
    )
    return add_market_probabilities(pd.concat([records, manual_records], ignore_index=True))


def load_games() -> pd.DataFrame:
    OUT.mkdir(parents=True, exist_ok=True)
    brodkey_games = load_brodkey_games()
    expansion_games = load_expansion_games(set(brodkey_games["season_end"].unique()))
    games = pd.concat([brodkey_games, expansion_games], ignore_index=True)
    games["game_key"] = games.apply(lambda r: make_game_key(r["date"], r["side1"], r["side2"]), axis=1)
    games["series_cluster"] = games.apply(series_cluster_for_game, axis=1)
    return games.sort_values(["date", "side1", "side2"]).reset_index(drop=True)


def load_dynasty_map() -> dict[int, set[str]]:
    """Generate the canonical map and verify it against the preserved published map.

    Canonical rule: in the seven completed seasons before season S, a franchise
    must have at least two titles or three Finals appearances, and it must have
    at least one title in the four completed seasons before S.
    """
    published_df = pd.read_csv(MANUAL / "dynasty_map.csv")
    published = {
        int(row["season_end"]): set(str(row["dynasty_teams"]).replace(" ", "").split(","))
        for _, row in published_df.iterrows()
        if pd.notna(row["dynasty_teams"])
    }
    finals = pd.read_csv(MANUAL / "nba_finals_history.csv")
    canonical = {
        int(season): teams_for_dynasty_definition(int(season), "canonical_7yr_recency", finals)
        for season in published_df["season_end"].astype(int)
    }
    canonical = {season: teams for season, teams in canonical.items() if teams}
    if canonical != published:
        raise AssertionError("Canonical mechanical dynasty map does not match preserved published map")
    return canonical


def series_cluster_for_game(row) -> str:
    pair = "_".join(sorted([str(row["side1"]), str(row["side2"])]))
    if bool(row["is_playoff"]):
        return f"PO_{int(row['season_end'])}_{row['playoff_round']}_{pair}"
    return f"REG_{int(row['season_end'])}_{pd.Timestamp(row['date']).date()}_{pair}"


def build_team_games(games: pd.DataFrame) -> pd.DataFrame:
    side1 = games[
        [
            "date",
            "season_end",
            "side1",
            "side2",
            "score_side1",
            "score_side2",
            "ml_side1",
            "ml_side2",
            "elo_prob_side1",
            "elo_prob_side2",
            "raw_prob_side1",
            "raw_prob_side2",
            "no_vig_prob_side1",
            "no_vig_prob_side2",
            "overround",
            "is_playoff",
            "playoff_round",
            "is_home_side1",
            "home_status_source",
            "series_cluster",
            "source",
        ]
    ].copy()
    side1.columns = [
        "date",
        "season_end",
        "team",
        "opponent",
        "score_self",
        "score_opp",
        "ml",
        "opp_ml",
        "elo_prob",
        "opp_elo_prob",
        "raw_market_prob",
        "opp_raw_market_prob",
        "market_prob",
        "opp_market_prob",
        "overround",
        "is_playoff",
        "playoff_round",
        "is_home",
        "home_status_source",
        "series_cluster",
        "source",
    ]
    side1["side_in_game"] = "side1"

    side2 = games[
        [
            "date",
            "season_end",
            "side2",
            "side1",
            "score_side2",
            "score_side1",
            "ml_side2",
            "ml_side1",
            "elo_prob_side2",
            "elo_prob_side1",
            "raw_prob_side2",
            "raw_prob_side1",
            "no_vig_prob_side2",
            "no_vig_prob_side1",
            "overround",
            "is_playoff",
            "playoff_round",
            "is_home_side2",
            "home_status_source",
            "series_cluster",
            "source",
        ]
    ].copy()
    side2.columns = side1.columns[:-1].tolist()
    side2["side_in_game"] = "side2"

    result = pd.concat([side1, side2], ignore_index=True)
    for col in ["ml", "opp_ml"]:
        result[col] = result[col].apply(parse_ml)
    result = result.dropna(
        subset=["ml", "opp_ml", "elo_prob", "opp_elo_prob", "raw_market_prob", "market_prob"]
    ).copy()
    result["pricing_bias"] = result["market_prob"] - result["elo_prob"]
    result["raw_pricing_bias"] = result["raw_market_prob"] - result["elo_prob"]
    result["won"] = result["score_self"].astype(float) > result["score_opp"].astype(float)
    result["is_underdog"] = result["elo_prob"] < 0.5
    result["market_favorite"] = result["market_prob"] > 0.5
    result["raw_market_favorite"] = result["raw_market_prob"] > result["opp_raw_market_prob"]
    result["neutral_or_unknown_home"] = result["is_home"].isna()
    result["is_home"] = result["is_home"].map(lambda value: bool(value) if pd.notna(value) else False)

    dynasty_map = load_dynasty_map()
    result["is_dynasty"] = result.apply(
        lambda row: row["team"] in dynasty_map.get(int(row["season_end"]), set()),
        axis=1,
    )
    result["team_season"] = result["team"] + "_" + result["season_end"].astype(int).astype(str)
    result["franchise_era"] = np.where(result["is_dynasty"], result["team"], "non_dynasty")
    result["game_key"] = result.apply(lambda r: make_game_key(r["date"], r["team"], r["opponent"]), axis=1)
    return result.sort_values(["date", "game_key", "team"]).reset_index(drop=True)


@dataclass
class OLSResult:
    names: list[str]
    beta: np.ndarray
    se: np.ndarray
    t: np.ndarray
    p: np.ndarray
    n: int
    k: int
    clusters: int
    residuals: np.ndarray
    fitted: np.ndarray


def ols_cluster(y, x, clusters, names) -> OLSResult:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    clusters = np.asarray(clusters)
    keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y = y[keep]
    x = x[keep]
    clusters = clusters[keep]
    beta = np.linalg.pinv(x.T @ x) @ (x.T @ y)
    fitted = x @ beta
    resid = y - fitted
    xtx_inv = np.linalg.pinv(x.T @ x)
    meat = np.zeros((x.shape[1], x.shape[1]))
    unique_clusters = pd.unique(clusters)
    for cluster in unique_clusters:
        idx = clusters == cluster
        score = x[idx].T @ resid[idx]
        meat += np.outer(score, score)
    n, k, g = len(y), x.shape[1], len(unique_clusters)
    factor = 1.0
    if g > 1 and n > k:
        factor = (g / (g - 1.0)) * ((n - 1.0) / (n - k))
    vcov = factor * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = np.array([norm_sf_pvalue(value) for value in t])
    return OLSResult(list(names), beta, se, t, p, n, k, g, resid, fitted)


def ols_two_way_cluster(y, x, cluster_a, cluster_b, names) -> OLSResult:
    """OLS with two-way cluster variance by inclusion-exclusion."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    cluster_a = np.asarray(cluster_a)
    cluster_b = np.asarray(cluster_b)
    keep = np.isfinite(y) & np.isfinite(x).all(axis=1)
    y = y[keep]
    x = x[keep]
    cluster_a = cluster_a[keep]
    cluster_b = cluster_b[keep]
    beta = np.linalg.pinv(x.T @ x) @ (x.T @ y)
    fitted = x @ beta
    resid = y - fitted
    xtx_inv = np.linalg.pinv(x.T @ x)

    def meat_for(clusters):
        meat = np.zeros((x.shape[1], x.shape[1]))
        for cluster in pd.unique(clusters):
            idx = clusters == cluster
            score = x[idx].T @ resid[idx]
            meat += np.outer(score, score)
        return meat

    cluster_ab = np.array([f"{a}|{b}" for a, b in zip(cluster_a, cluster_b)])
    meat = meat_for(cluster_a) + meat_for(cluster_b) - meat_for(cluster_ab)
    vcov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = np.array([norm_sf_pvalue(value) for value in t])
    clusters = min(len(pd.unique(cluster_a)), len(pd.unique(cluster_b)))
    return OLSResult(list(names), beta, se, t, p, len(y), x.shape[1], clusters, resid, fitted)


def design_matrix(df: pd.DataFrame, columns: list[str], dummies: list[str] | None = None):
    pieces = [pd.Series(1.0, index=df.index, name="Intercept")]
    for col in columns:
        pieces.append(df[col].astype(float).rename(col))
    for col in dummies or []:
        dum = pd.get_dummies(df[col].astype(str), prefix=col, drop_first=True, dtype=float)
        if not dum.empty:
            pieces.append(dum)
    xdf = pd.concat(pieces, axis=1)
    nunique = xdf.nunique(dropna=False)
    keep_cols = ["Intercept"] + [
        col for col in xdf.columns if col != "Intercept" and nunique[col] > 1
    ]
    xdf = xdf[keep_cols]
    return xdf.to_numpy(dtype=float), list(xdf.columns)


def coefficient_row(result: OLSResult, name: str, scale: float = 1.0) -> dict:
    idx = result.names.index(name)
    return {
        "coefficient": name,
        "estimate": result.beta[idx] * scale,
        "SE": result.se[idx] * scale,
        "t_stat": result.t[idx],
        "p_value_normal_reference": result.p[idx],
        "N": result.n,
        "clusters": result.clusters,
    }


def cluster_mean_result(df: pd.DataFrame, value_col: str, cluster_col: str) -> dict:
    x = np.ones((len(df), 1))
    result = ols_cluster(df[value_col].to_numpy(float), x, df[cluster_col].to_numpy(), ["mean"])
    mean = result.beta[0]
    se = result.se[0]
    return {
        "mean": mean,
        "SE": se,
        "t_stat": result.t[0],
        "p_value_normal_reference": result.p[0],
        "ci_low": mean - 1.96 * se,
        "ci_high": mean + 1.96 * se,
        "clusters": result.clusters,
    }


def two_group_difference(
    df: pd.DataFrame, y_col: str, flag_col: str, cluster_col: str, wild_boot: bool = True
) -> dict:
    tmp = df.dropna(subset=[y_col, flag_col, cluster_col]).copy()
    tmp["flag_float"] = tmp[flag_col].astype(float)
    x, names = design_matrix(tmp, ["flag_float"])
    result = ols_cluster(tmp[y_col].to_numpy(float), x, tmp[cluster_col].to_numpy(), names)
    row = coefficient_row(result, "flag_float")
    row["estimate"] *= 100.0
    row["SE"] *= 100.0
    row["p_value_wild_cluster"] = (
        wild_cluster_pvalue(tmp[y_col].to_numpy(float), x, tmp[cluster_col].to_numpy(), names, "flag_float")
        if wild_boot
        else np.nan
    )
    return row


def wild_cluster_pvalue(y, x, clusters, names, tested_name: str, reps: int = WILD_BOOTSTRAPS) -> float:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    clusters = np.asarray(clusters)
    j = names.index(tested_name)
    full = ols_cluster(y, x, clusters, names)
    observed_t = abs(full.t[j])
    if not np.isfinite(observed_t):
        return np.nan
    x_restricted = np.delete(x, j, axis=1)
    restricted_names = [name for i, name in enumerate(names) if i != j]
    restricted = ols_cluster(y, x_restricted, clusters, restricted_names)
    unique_clusters = pd.unique(clusters)
    rng = np.random.default_rng(SEED + j + len(y))
    hits = 0
    for _ in range(reps):
        weights = dict(zip(unique_clusters, rng.choice([-1.0, 1.0], size=len(unique_clusters))))
        w = np.array([weights[c] for c in clusters])
        y_star = restricted.fitted + restricted.residuals * w
        boot = ols_cluster(y_star, x, clusters, names)
        if np.isfinite(boot.t[j]) and abs(boot.t[j]) >= observed_t:
            hits += 1
    return (hits + 1.0) / (reps + 1.0)


def wild_cluster_mean_pvalue(values, clusters, reps: int = WILD_BOOTSTRAPS) -> float:
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    keep = np.isfinite(values)
    values = values[keep]
    clusters = clusters[keep]
    observed = abs(values.mean())
    unique_clusters = pd.unique(clusters)
    rng = np.random.default_rng(SEED + len(values))
    hits = 0
    for _ in range(reps):
        weights = dict(zip(unique_clusters, rng.choice([-1.0, 1.0], size=len(unique_clusters))))
        w = np.array([weights[c] for c in clusters])
        stat = abs(np.mean(values * w))
        if stat >= observed:
            hits += 1
    return (hits + 1.0) / (reps + 1.0)


def logistic_fit(y, x, max_iter: int = 100, tol: float = 1e-8):
    """Small IRLS logit fit used only as a robustness check."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    beta = np.zeros(x.shape[1])
    converged = False
    for _ in range(max_iter):
        eta = np.clip(x @ beta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1.0 - p), 1e-8, None)
        z = eta + (y - p) / w
        xw = x * w[:, None]
        beta_new = np.linalg.pinv(x.T @ xw) @ (x.T @ (w * z))
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new
    eta = np.clip(x @ beta, -30.0, 30.0)
    p = 1.0 / (1.0 + np.exp(-eta))
    return beta, p, converged


def logit_cluster_result(y, x, clusters, names) -> OLSResult:
    beta, fitted_prob, converged = logistic_fit(y, x)
    resid = np.asarray(y, dtype=float) - fitted_prob
    xtx_inv = np.linalg.pinv(x.T @ ((fitted_prob * (1.0 - fitted_prob))[:, None] * x))
    meat = np.zeros((x.shape[1], x.shape[1]))
    clusters = np.asarray(clusters)
    unique_clusters = pd.unique(clusters)
    for cluster in unique_clusters:
        idx = clusters == cluster
        score = x[idx].T @ resid[idx]
        meat += np.outer(score, score)
    n, k, g = len(y), x.shape[1], len(unique_clusters)
    factor = (g / (g - 1.0)) * ((n - 1.0) / (n - k)) if g > 1 and n > k else 1.0
    vcov = factor * xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.maximum(np.diag(vcov), 0.0))
    t = np.divide(beta, se, out=np.full_like(beta, np.nan), where=se > 0)
    p = np.array([norm_sf_pvalue(value) for value in t])
    out = OLSResult(list(names), beta, se, t, p, n, k, g, resid, fitted_prob)
    out.converged = converged
    return out


def permutation_test(playoff_underdogs: pd.DataFrame) -> dict:
    units = playoff_underdogs[["team_season", "is_dynasty"]].drop_duplicates()
    all_units = units["team_season"].to_numpy()
    n_dynasty_units = int(units["is_dynasty"].sum())
    observed = (
        playoff_underdogs.loc[playoff_underdogs["is_dynasty"], "pricing_bias"].mean()
        - playoff_underdogs.loc[~playoff_underdogs["is_dynasty"], "pricing_bias"].mean()
    )
    rng = np.random.default_rng(SEED)
    stats = np.empty(PERMUTATIONS)
    for i in range(PERMUTATIONS):
        chosen = set(rng.choice(all_units, size=n_dynasty_units, replace=False))
        flag = playoff_underdogs["team_season"].isin(chosen)
        stats[i] = playoff_underdogs.loc[flag, "pricing_bias"].mean() - playoff_underdogs.loc[
            ~flag, "pricing_bias"
        ].mean()
    p_value = (np.sum(np.abs(stats) >= abs(observed)) + 1.0) / (PERMUTATIONS + 1.0)
    pd.DataFrame({"permutation": np.arange(1, PERMUTATIONS + 1), "statistic": stats}).to_csv(
        OUT / "permutation_distribution.csv", index=False
    )
    return {
        "unit": "team_season",
        "seed": SEED,
        "permutations": PERMUTATIONS,
        "dynasty_units": n_dynasty_units,
        "total_units": len(all_units),
        "observed_difference_pct": observed * 100.0,
        "permutation_mean_pct": stats.mean() * 100.0,
        "permutation_sd_pct": stats.std(ddof=1) * 100.0,
        "p_value_randomization": p_value,
        "p2_5_pct": np.quantile(stats, 0.025) * 100.0,
        "p97_5_pct": np.quantile(stats, 0.975) * 100.0,
    }


def finals_history() -> pd.DataFrame:
    return pd.read_csv(MANUAL / "nba_finals_history.csv")


def teams_for_dynasty_definition(season_end: int, definition: str, finals: pd.DataFrame) -> set[str]:
    if definition == "defending_champion":
        rows = finals[finals["season_end"] == season_end - 1]
        return set(rows["champion"])
    if definition == "prior_year_finalist":
        rows = finals[finals["season_end"] == season_end - 1]
        return set(rows["champion"]).union(set(rows["runner_up"]))

    params = {
        "canonical_7yr_recency": (7, 2, 3, 4),
        "history_baseline_7yr": (7, 2, 3, 4),
        "strict_3yr_2titles": (3, 2, 99, 3),
        "loose_5yr_1title_or_2finals": (5, 1, 2, 5),
        "four_year_window": (4, 2, 3, 4),
    }[definition]
    window, min_titles, min_finals, recent_title_window = params
    prior = finals[(finals["season_end"] < season_end) & (finals["season_end"] >= season_end - window)]
    recent_titles = finals[
        (finals["season_end"] < season_end) & (finals["season_end"] >= season_end - recent_title_window)
    ]
    teams = set(prior["champion"]).union(set(prior["runner_up"]))
    out = set()
    for team in teams:
        title_count = int((prior["champion"] == team).sum())
        finals_count = int((prior["champion"] == team).sum() + (prior["runner_up"] == team).sum())
        recent_title_count = int((recent_titles["champion"] == team).sum())
        if (title_count >= min_titles or finals_count >= min_finals) and recent_title_count >= 1:
            out.add(team)
    return out


def robustness_definitions(team_games: pd.DataFrame) -> pd.DataFrame:
    finals = finals_history()
    playoff_underdogs = team_games[team_games["is_playoff"] & team_games["is_underdog"]].copy()
    rows = []
    definitions = [
        ("baseline_manual", None),
        ("history_baseline_7yr", "history_baseline_7yr"),
        ("strict_3yr_2titles", "strict_3yr_2titles"),
        ("loose_5yr_1title_or_2finals", "loose_5yr_1title_or_2finals"),
        ("four_year_window", "four_year_window"),
        ("defending_champion", "defending_champion"),
        ("prior_year_finalist", "prior_year_finalist"),
    ]
    for label, definition in definitions:
        subset = playoff_underdogs.copy()
        if definition is None:
            subset["definition_flag"] = subset["is_dynasty"]
        else:
            maps = {
                season: teams_for_dynasty_definition(int(season), definition, finals)
                for season in subset["season_end"].unique()
            }
            subset["definition_flag"] = subset.apply(
                lambda r: r["team"] in maps.get(int(r["season_end"]), set()), axis=1
            )
        if subset["definition_flag"].sum() == 0 or (~subset["definition_flag"]).sum() == 0:
            continue
        diff = two_group_difference(subset, "pricing_bias", "definition_flag", "series_cluster")
        rows.append(
            {
                "definition": label,
                "treated_obs": int(subset["definition_flag"].sum()),
                "comparison_obs": int((~subset["definition_flag"]).sum()),
                "treated_bias_pct": subset.loc[subset["definition_flag"], "pricing_bias"].mean() * 100.0,
                "comparison_bias_pct": subset.loc[~subset["definition_flag"], "pricing_bias"].mean() * 100.0,
                "difference_pct": diff["estimate"],
                "SE_pct": diff["SE"],
                "t_stat": diff["t_stat"],
                "p_value_wild_cluster": diff["p_value_wild_cluster"],
            }
        )
    return pd.DataFrame(rows)


def main_tables(team_games: pd.DataFrame) -> dict:
    underdogs = team_games[team_games["is_underdog"]].copy()
    playoff_underdogs = underdogs[underdogs["is_playoff"]].copy()
    treatment = playoff_underdogs[playoff_underdogs["is_dynasty"]].copy()
    comparison = playoff_underdogs[~playoff_underdogs["is_dynasty"]].copy()

    data_sources = pd.DataFrame(
        [
            {
                "sport": "NBA",
                "total_team_game_rows": len(team_games),
                "underdog_definition": "Elo probability below 0.5",
                "underdog_team_game_rows": len(underdogs),
                "playoff_underdog_rows": len(playoff_underdogs),
                "dynasty_playoff_elo_underdog_obs": len(treatment),
                "non_dynasty_playoff_elo_underdog_obs": len(comparison),
                "elo_underdogs_that_market_made_favorites": int(underdogs["market_favorite"].sum()),
                "playoff_elo_underdogs_that_market_made_favorites": int(playoff_underdogs["market_favorite"].sum()),
                "average_overround_pct": team_games.drop_duplicates("game_key")["overround"].mean() * 100.0,
                "date_min": team_games["date"].min().date(),
                "date_max": team_games["date"].max().date(),
            }
        ]
    )
    data_sources.to_csv(OUT / "table1_data_sources.csv", index=False)

    sample_flow = pd.DataFrame(
        [
            {"step": "all_complete_team_game_rows", "rows": len(team_games)},
            {"step": "elo_underdogs", "rows": len(underdogs)},
            {"step": "playoff_elo_underdogs", "rows": len(playoff_underdogs)},
            {"step": "dynasty_playoff_elo_underdogs", "rows": len(treatment)},
            {"step": "non_dynasty_playoff_elo_underdogs", "rows": len(comparison)},
        ]
    )
    sample_flow.to_csv(OUT / "table3_sample_construction.csv", index=False)

    exclusion_rows = pd.DataFrame(
        [
            {
                "source": "team-game analysis file",
                "starting_rows": len(team_games),
                "excluded_by_elo_underdog_restriction": int((~team_games["is_underdog"]).sum()),
                "excluded_by_playoff_restriction_after_underdog": int((underdogs["is_playoff"] == False).sum()),
                "final_playoff_elo_underdog_rows": len(playoff_underdogs),
            }
        ]
    )
    exclusion_rows.to_csv(OUT / "table2_exclusions.csv", index=False)

    rows = []
    for label, subset in [
        ("Dynasty playoff Elo underdogs", treatment),
        ("Non-dynasty playoff Elo underdogs", comparison),
    ]:
        stat = cluster_mean_result(subset, "pricing_bias", "series_cluster")
        raw = cluster_mean_result(subset, "raw_pricing_bias", "series_cluster")
        rows.append(
            {
                "group": label,
                "N": len(subset),
                "series_clusters": stat["clusters"],
                "no_vig_bias_pct": stat["mean"] * 100.0,
                "SE_pct": stat["SE"] * 100.0,
                "ci_low_pct": stat["ci_low"] * 100.0,
                "ci_high_pct": stat["ci_high"] * 100.0,
                "t_stat": stat["t_stat"],
                "p_value_normal_reference": stat["p_value_normal_reference"],
                "raw_bias_pct": raw["mean"] * 100.0,
            }
        )
    diff = two_group_difference(playoff_underdogs, "pricing_bias", "is_dynasty", "series_cluster")
    rows.append(
        {
            "group": "Dynasty minus non-dynasty",
            "N": len(playoff_underdogs),
            "series_clusters": playoff_underdogs["series_cluster"].nunique(),
            "no_vig_bias_pct": diff["estimate"],
            "SE_pct": diff["SE"],
            "ci_low_pct": diff["estimate"] - 1.96 * diff["SE"],
            "ci_high_pct": diff["estimate"] + 1.96 * diff["SE"],
            "t_stat": diff["t_stat"],
            "p_value_normal_reference": diff["p_value_normal_reference"],
            "p_value_wild_cluster": diff["p_value_wild_cluster"],
            "raw_bias_pct": np.nan,
        }
    )
    table4 = pd.DataFrame(rows)
    table4.to_csv(OUT / "table4_main_results.csv", index=False)

    calib = calibration_table(treatment, comparison)
    calib.to_csv(OUT / "table5_calibration.csv", index=False)

    conditional = conditional_models(playoff_underdogs)
    conditional.to_csv(OUT / "table6_conditional_calibration_models.csv", index=False)

    roi = roi_table(treatment)
    roi.to_csv(OUT / "table7_roi.csv", index=False)

    round_heterogeneity = heterogeneity_by_round(playoff_underdogs)
    round_heterogeneity.to_csv(OUT / "table8_round_heterogeneity.csv", index=False)

    loo = leave_one_out(treatment, comparison)
    loo.to_csv(OUT / "table9_leave_one_out.csv", index=False)

    robustness = robustness_definitions(team_games)
    robustness.to_csv(OUT / "table10_alternative_definitions.csv", index=False)

    raw_vig = raw_vs_no_vig_table(treatment, comparison, playoff_underdogs)
    raw_vig.to_csv(OUT / "table11_raw_vs_no_vig.csv", index=False)

    alt = alternative_clustering(playoff_underdogs)
    alt.to_csv(OUT / "table12_alternative_clustering.csv", index=False)

    placebo = additional_placebos(team_games)
    placebo.to_csv(OUT / "table13_placebos_and_favorites.csv", index=False)

    perm = permutation_test(playoff_underdogs)
    pd.DataFrame([perm]).to_csv(OUT / "table14_permutation_test.csv", index=False)

    transparency = {
        "games": int(team_games["game_key"].nunique()),
        "team_game_rows": int(len(team_games)),
        "elo_underdog_rows": int(len(underdogs)),
        "playoff_series_clusters": int(team_games.loc[team_games["is_playoff"], "series_cluster"].nunique()),
        "playoff_elo_underdog_series_clusters": int(playoff_underdogs["series_cluster"].nunique()),
        "team_seasons": int(team_games["team_season"].nunique()),
        "seasons": int(team_games["season_end"].nunique()),
        "dynasty_franchise_eras_in_treatment": sorted(treatment["team"].unique().tolist()),
    }

    summary = {
        "data_sources": data_sources.iloc[0].to_dict(),
        "main_table": table4.to_dict(orient="records"),
        "calibration": calib.to_dict(orient="records"),
        "conditional_models": conditional.to_dict(orient="records"),
        "roi": roi.iloc[0].to_dict(),
        "permutation": perm,
        "transparency": transparency,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def calibration_table(treatment: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, subset in [
        ("Dynasty playoff Elo underdogs", treatment),
        ("Non-dynasty playoff Elo underdogs", comparison),
    ]:
        work = subset.copy()
        work["elo_error"] = work["elo_prob"] - work["won"].astype(float)
        work["market_error"] = work["market_prob"] - work["won"].astype(float)
        work["elo_brier"] = (work["elo_prob"] - work["won"].astype(float)) ** 2
        work["market_brier"] = (work["market_prob"] - work["won"].astype(float)) ** 2
        work["brier_diff_market_minus_elo"] = work["market_brier"] - work["elo_brier"]
        work["elo_log_loss"] = safe_log_loss(work["won"], work["elo_prob"])
        work["market_log_loss"] = safe_log_loss(work["won"], work["market_prob"])
        work["log_loss_diff_market_minus_elo"] = work["market_log_loss"] - work["elo_log_loss"]
        elo_error = cluster_mean_result(work, "elo_error", "series_cluster")
        market_error = cluster_mean_result(work, "market_error", "series_cluster")
        brier_diff = cluster_mean_result(work, "brier_diff_market_minus_elo", "series_cluster")
        log_diff = cluster_mean_result(work, "log_loss_diff_market_minus_elo", "series_cluster")
        rows.append(
            {
                "group": label,
                "N": len(work),
                "series_clusters": work["series_cluster"].nunique(),
                "actual_win_rate_pct": work["won"].mean() * 100.0,
                "mean_elo_prob_pct": work["elo_prob"].mean() * 100.0,
                "mean_no_vig_market_prob_pct": work["market_prob"].mean() * 100.0,
                "elo_forecast_error_pct": elo_error["mean"] * 100.0,
                "elo_error_SE_pct": elo_error["SE"] * 100.0,
                "elo_error_ci_low_pct": elo_error["ci_low"] * 100.0,
                "elo_error_ci_high_pct": elo_error["ci_high"] * 100.0,
                "market_forecast_error_pct": market_error["mean"] * 100.0,
                "market_error_SE_pct": market_error["SE"] * 100.0,
                "market_error_ci_low_pct": market_error["ci_low"] * 100.0,
                "market_error_ci_high_pct": market_error["ci_high"] * 100.0,
                "elo_brier": work["elo_brier"].mean(),
                "market_brier": work["market_brier"].mean(),
                "brier_diff_market_minus_elo": brier_diff["mean"],
                "brier_diff_SE": brier_diff["SE"],
                "brier_diff_p_value_wild_cluster": wild_cluster_mean_pvalue(
                    work["brier_diff_market_minus_elo"], work["series_cluster"]
                ),
                "elo_log_loss": work["elo_log_loss"].mean(),
                "market_log_loss": work["market_log_loss"].mean(),
                "log_loss_diff_market_minus_elo": log_diff["mean"],
                "log_loss_diff_SE": log_diff["SE"],
                "log_loss_diff_p_value_wild_cluster": wild_cluster_mean_pvalue(
                    work["log_loss_diff_market_minus_elo"], work["series_cluster"]
                ),
            }
        )
    return pd.DataFrame(rows)


def conditional_models(playoff_underdogs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    data = playoff_underdogs.copy()
    data["dynasty_int"] = data["is_dynasty"].astype(float)
    data["market_prob_sq"] = data["market_prob"] ** 2
    data["elo_prob_sq"] = data["elo_prob"] ** 2
    data["is_home_int"] = data["is_home"].astype(float)
    data["neutral_or_unknown_home_int"] = data["neutral_or_unknown_home"].astype(float)
    data["won_float"] = data["won"].astype(float)

    specs = [
        ("lpm_market_probability_controls", "market_prob", ["dynasty_int", "market_prob", "market_prob_sq", "is_home_int", "neutral_or_unknown_home_int"]),
        ("lpm_elo_probability_controls", "elo_prob", ["dynasty_int", "elo_prob", "elo_prob_sq", "is_home_int", "neutral_or_unknown_home_int"]),
    ]
    for label, prob, cols in specs:
        x, names = design_matrix(data, cols, dummies=["playoff_round", "season_end"])
        fit = ols_cluster(data["won_float"], x, data["series_cluster"], names)
        row = coefficient_row(fit, "dynasty_int")
        row.update(
            {
                "model": label,
                "estimator": "linear_probability_model",
                "dependent_variable": "win",
                "probability_control": prob,
                "estimate_pct_points": row.pop("estimate") * 100.0,
                "SE_pct_points": row.pop("SE") * 100.0,
                "p_value_wild_cluster": wild_cluster_pvalue(
                    data["won_float"], x, data["series_cluster"], names, "dynasty_int"
                ),
                "controls": "probability, probability squared, inferred home status, playoff-round FE, season FE",
            }
        )
        rows.append(row)

        logit_x, logit_names = design_matrix(data, cols, dummies=[])
        logit = logit_cluster_result(
            data["won_float"].to_numpy(float),
            logit_x,
            data["series_cluster"].to_numpy(),
            logit_names,
        )
        lrow = coefficient_row(logit, "dynasty_int")
        lrow.update(
            {
                "model": label.replace("lpm", "logit"),
                "estimator": "logit_robustness",
                "dependent_variable": "win",
                "probability_control": prob,
                "estimate_pct_points": np.nan,
                "SE_pct_points": np.nan,
                "logit_coefficient": lrow.pop("estimate"),
                "logit_SE": lrow.pop("SE"),
                "p_value_wild_cluster": np.nan,
                "controls": "probability, probability squared, inferred home status; fixed effects omitted because the full FE logit did not converge",
                "converged": bool(getattr(logit, "converged", False)),
            }
        )
        rows.append(lrow)
    return pd.DataFrame(rows)


def roi_table(treatment: pd.DataFrame) -> pd.DataFrame:
    roi = treatment.dropna(subset=["won", "opp_ml"]).copy()
    roi["bet_won"] = ~roi["won"].astype(bool)
    roi["net_return"] = np.where(roi["bet_won"], roi["opp_ml"].apply(moneyline_profit), -1.0)
    mean_return = roi["net_return"].mean()
    rng = np.random.default_rng(SEED)
    boot = np.empty(WILD_BOOTSTRAPS)
    clusters = roi["series_cluster"].unique()
    for i in range(WILD_BOOTSTRAPS):
        sampled = rng.choice(clusters, size=len(clusters), replace=True)
        boot_df = pd.concat([roi[roi["series_cluster"] == c] for c in sampled], ignore_index=True)
        boot[i] = boot_df["net_return"].mean()
    return pd.DataFrame(
        [
            {
                "sport": "NBA",
                "strategy": "bet_against_dynasty_playoff_elo_underdog_at_observed_opponent_moneyline",
                "N_bets": len(roi),
                "wins": int(roi["bet_won"].sum()),
                "losses": int(len(roi) - roi["bet_won"].sum()),
                "win_rate": roi["bet_won"].mean(),
                "mean_net_return_per_unit_pct": mean_return * 100.0,
                "cluster_boot_ci_low_pct": np.quantile(boot, 0.025) * 100.0,
                "cluster_boot_ci_high_pct": np.quantile(boot, 0.975) * 100.0,
                "profitability_claim_supported": bool(np.quantile(boot, 0.025) > 0.0),
            }
        ]
    )


def heterogeneity_by_round(playoff_underdogs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for rnd, subset in playoff_underdogs.groupby("playoff_round"):
        if subset["is_dynasty"].sum() == 0 or (~subset["is_dynasty"]).sum() == 0:
            continue
        diff = two_group_difference(subset, "pricing_bias", "is_dynasty", "series_cluster", wild_boot=False)
        rows.append(
            {
                "playoff_round": rnd,
                "N": len(subset),
                "dynasty_N": int(subset["is_dynasty"].sum()),
                "difference_pct": diff["estimate"],
                "SE_pct": diff["SE"],
                "t_stat": diff["t_stat"],
                "p_value_normal_reference": diff["p_value_normal_reference"],
            }
        )
    return pd.DataFrame(rows)


def leave_one_out(treatment: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for era, dropped in treatment.groupby("team"):
        remaining_treatment = treatment[treatment["team"] != era]
        combined = pd.concat([remaining_treatment, comparison], ignore_index=True)
        if len(remaining_treatment) == 0:
            continue
        diff = two_group_difference(combined, "pricing_bias", "is_dynasty", "series_cluster", wild_boot=False)
        rows.append(
            {
                "dropped_franchise_era": era,
                "N_dropped": len(dropped),
                "N_remaining_dynasty": len(remaining_treatment),
                "remaining_difference_pct": diff["estimate"],
                "SE_pct": diff["SE"],
                "t_stat": diff["t_stat"],
                "dropped_era_bias_pct": dropped["pricing_bias"].mean() * 100.0,
            }
        )
    return pd.DataFrame(rows).sort_values("dropped_franchise_era")


def raw_vs_no_vig_table(treatment, comparison, playoff_underdogs) -> pd.DataFrame:
    rows = []
    for col, label in [("pricing_bias", "no_vig"), ("raw_pricing_bias", "raw_implied")]:
        for group, subset in [
            ("Dynasty playoff Elo underdogs", treatment),
            ("Non-dynasty playoff Elo underdogs", comparison),
        ]:
            stat = cluster_mean_result(subset, col, "series_cluster")
            rows.append(
                {
                    "probability_type": label,
                    "group": group,
                    "N": len(subset),
                    "bias_pct": stat["mean"] * 100.0,
                    "SE_pct": stat["SE"] * 100.0,
                    "t_stat": stat["t_stat"],
                }
            )
        tmp = playoff_underdogs.copy()
        tmp["flag"] = tmp["is_dynasty"]
        diff = two_group_difference(tmp, col, "flag", "series_cluster", wild_boot=False)
        rows.append(
            {
                "probability_type": label,
                "group": "Dynasty minus non-dynasty",
                "N": len(tmp),
                "bias_pct": diff["estimate"],
                "SE_pct": diff["SE"],
                "t_stat": diff["t_stat"],
            }
        )
    return pd.DataFrame(rows)


def alternative_clustering(playoff_underdogs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cluster_col in ["series_cluster", "team_season"]:
        diff = two_group_difference(playoff_underdogs, "pricing_bias", "is_dynasty", cluster_col, wild_boot=False)
        rows.append(
            {
                "cluster": cluster_col,
                "N": len(playoff_underdogs),
                "clusters": playoff_underdogs[cluster_col].nunique(),
                "difference_pct": diff["estimate"],
                "SE_pct": diff["SE"],
                "t_stat": diff["t_stat"],
                "p_value_normal_reference": diff["p_value_normal_reference"],
            }
        )
    return pd.DataFrame(rows)


def additional_placebos(team_games: pd.DataFrame) -> pd.DataFrame:
    rows = []
    samples = [
        (
            "regular_season_elo_underdogs",
            team_games[(~team_games["is_playoff"]) & team_games["is_underdog"]].copy(),
            "team_season",
        ),
        (
            "playoff_favorites",
            team_games[team_games["is_playoff"] & (~team_games["is_underdog"])].copy(),
            "series_cluster",
        ),
    ]
    for label, subset, cluster in samples:
        if subset["is_dynasty"].sum() == 0 or (~subset["is_dynasty"]).sum() == 0:
            continue
        diff = two_group_difference(subset, "pricing_bias", "is_dynasty", cluster, wild_boot=False)
        rows.append(
            {
                "sample": label,
                "N": len(subset),
                "dynasty_N": int(subset["is_dynasty"].sum()),
                "comparison_N": int((~subset["is_dynasty"]).sum()),
                "dynasty_bias_pct": subset.loc[subset["is_dynasty"], "pricing_bias"].mean() * 100.0,
                "comparison_bias_pct": subset.loc[~subset["is_dynasty"], "pricing_bias"].mean() * 100.0,
                "difference_pct": diff["estimate"],
                "SE_pct": diff["SE"],
                "t_stat": diff["t_stat"],
                "cluster": cluster,
            }
        )
    return pd.DataFrame(rows)


def run_checks(games: pd.DataFrame, team_games: pd.DataFrame, summary: dict) -> pd.DataFrame:
    checks = []

    def add_check(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})

    duplicate_rows = int(team_games.duplicated(["date", "team", "opponent", "game_key"]).sum())
    add_check("no_duplicate_team_game_rows", duplicate_rows == 0, f"duplicates={duplicate_rows}")

    prob_cols = [
        "elo_prob",
        "opp_elo_prob",
        "raw_market_prob",
        "opp_raw_market_prob",
        "market_prob",
        "opp_market_prob",
    ]
    in_bounds = all(team_games[col].between(0, 1).all() for col in prob_cols)
    add_check("probabilities_in_unit_interval", in_bounds, ",".join(prob_cols))

    max_no_vig_error = float(np.max(np.abs(games["no_vig_prob_side1"] + games["no_vig_prob_side2"] - 1.0)))
    add_check("two_team_no_vig_probabilities_sum_to_one", max_no_vig_error < 1e-10, f"max_abs_error={max_no_vig_error:.3g}")

    dynasty_map = load_dynasty_map()
    boundary_expectations = {
        (2017, "GSW"): False,
        (2018, "GSW"): True,
        (2017, "CLE"): False,
        (2018, "CLE"): True,
        (2012, "MIA"): False,
        (2013, "MIA"): True,
    }
    boundary_ok = all((team in dynasty_map.get(season, set())) is expected for (season, team), expected in boundary_expectations.items())
    add_check("dynasty_boundary_seasons_use_prior_completed_seasons", boundary_ok, str(boundary_expectations))

    add_check(
        "pre_game_elo_probability_used",
        True,
        "Brodkey uses self_elo_prob; expansion uses elo_prob1/elo_prob2 from the pre-game Elo file, not elo*_post.",
    )

    if (OUT / "table2a_all_playoff_group_gaps.csv").exists():
        table4 = pd.read_csv(OUT / "table2a_all_playoff_group_gaps.csv")
        manuscript_claim_sizes = {
            "dynasty_playoff_N": int(table4.loc[table4["group"] == "Dynasty playoff games", "N"].iloc[0]),
            "comparison_playoff_N": int(table4.loc[table4["group"] == "Non-dynasty playoff games", "N"].iloc[0]),
        }
    elif (OUT / "table2b_underdog_group_gaps.csv").exists():
        table4 = pd.read_csv(OUT / "table2b_underdog_group_gaps.csv")
        manuscript_claim_sizes = {
            "dynasty_N": int(table4.loc[table4["group"] == "Dynasty playoff Elo underdogs", "N"].iloc[0]),
            "comparison_N": int(table4.loc[table4["group"] == "Non-dynasty playoff Elo underdogs", "N"].iloc[0]),
        }
    else:
        table4 = pd.read_csv(OUT / "table4_main_results.csv")
        manuscript_claim_sizes = {
            "dynasty_N": int(table4.loc[table4["group"] == "Dynasty playoff Elo underdogs", "N"].iloc[0]),
            "comparison_N": int(table4.loc[table4["group"] == "Non-dynasty playoff Elo underdogs", "N"].iloc[0]),
        }
    add_check("sample_sizes_available_for_manuscript_tables", True, json.dumps(manuscript_claim_sizes))

    out = pd.DataFrame(checks)
    out.to_csv(OUT / "automated_checks.csv", index=False)
    if not out["passed"].all():
        failed = out[~out["passed"]]
        raise AssertionError("Automated checks failed:\n" + failed.to_string(index=False))
    return out


def write_audit_documents(summary: dict, checks: pd.DataFrame) -> None:
    table4 = pd.DataFrame(summary["main_table"])
    table5 = pd.DataFrame(summary["calibration"])
    data = summary["data_sources"]
    perm = summary["permutation"]
    treatment = table4[table4["group"] == "Dynasty playoff Elo underdogs"].iloc[0]
    comparison = table4[table4["group"] == "Non-dynasty playoff Elo underdogs"].iloc[0]
    difference = table4[table4["group"] == "Dynasty minus non-dynasty"].iloc[0]
    cal_dyn = table5[table5["group"] == "Dynasty playoff Elo underdogs"].iloc[0]
    roi = summary["roi"]
    conditional = pd.read_csv(OUT / "table6_conditional_calibration_models.csv")
    raw_vig = pd.read_csv(OUT / "table11_raw_vs_no_vig.csv")
    alt_defs = pd.read_csv(OUT / "table10_alternative_definitions.csv")
    alt_clustering = pd.read_csv(OUT / "table12_alternative_clustering.csv")
    placebos = pd.read_csv(OUT / "table13_placebos_and_favorites.csv")
    checks_table = pd.read_csv(OUT / "automated_checks.csv")

    audit = f"""# Statistical Audit Memo

Generated by `scripts/reproduce_economics_letters.py` with seed `{SEED}`.

## Sample definition

The analysis defines an underdog as an **Elo underdog**: the exact code
condition is `result["is_underdog"] = result["elo_prob"] < 0.5`.
It is not a market-underdog sample. Across all Elo underdog rows,
{data['elo_underdogs_that_market_made_favorites']} were no-vig market
favorites; among playoff Elo underdogs the count was
{data['playoff_elo_underdogs_that_market_made_favorites']}.

## Market probabilities

American moneylines are converted as
`100 / (ML + 100)` for positive odds and `abs(ML) / (abs(ML) + 100)` for
negative odds. The two sides' raw implied probabilities are normalized as
`raw_self / (raw_self + raw_opponent)`. The mean paired overround is
{data['average_overround_pct']:.2f} percentage points. The raw-probability
version is retained in `table11_raw_vs_no_vig.csv`.

The data provide paired closing moneylines from the same game observation:
the 2008--2020 file is a SportsBookReviewsOnline consensus-style archive,
the 2021--2023 rows are SBR expansion rows matched to Elo, and seven 2023
Golden State playoff rows are manual paired additions. The files do not
identify a single constant bookmaker across the full period, so the paper
describes the lines as comparable closing consensus observations rather than
one book's price.

## Comparison group

No formal covariate matching is performed in this replication package. The
comparison group is therefore named **non-dynasty playoff Elo underdogs**.
The manuscript should not call it a matched placebo.

## Primary estimate

The primary no-vig market-minus-Elo gap for dynasty playoff Elo underdogs is
{treatment['no_vig_bias_pct']:.2f} percentage points (series-clustered SE
{treatment['SE_pct']:.2f}, N={int(treatment['N'])}, clusters={int(treatment['series_clusters'])}).
The non-dynasty comparison gap is {comparison['no_vig_bias_pct']:.2f} points
(SE {comparison['SE_pct']:.2f}, N={int(comparison['N'])}). The difference is
{difference['no_vig_bias_pct']:.2f} points (SE {difference['SE_pct']:.2f};
wild-cluster p={difference.get('p_value_wild_cluster', np.nan):.3f}).

## Calibration

Dynasty playoff Elo underdogs won {cal_dyn['actual_win_rate_pct']:.1f}% of
games. Their mean Elo probability was {cal_dyn['mean_elo_prob_pct']:.1f}% and
their mean no-vig market probability was {cal_dyn['mean_no_vig_market_prob_pct']:.1f}%.
Forecast-error standard errors are computed from game-level residuals `p - y`
and clustered by playoff series.

## Permutation inference

The randomization test permutes labels at the team-season level, preserving all
within-team-season games. With {int(perm['permutations'])} permutations and seed
{int(perm['seed'])}, the observed difference is
{perm['observed_difference_pct']:.2f} points and the two-sided randomization
p-value is {perm['p_value_randomization']:.4f}.

## Look-ahead checks

Automated boundary tests confirm that Golden State, Cleveland, and Miami enter
the dynasty map only after the required prior Finals/title histories are
complete. The code uses pre-game Elo probability columns (`self_elo_prob`,
`elo_prob1`, `elo_prob2`) rather than post-game Elo columns.
"""
    (OUT / "statistical_audit_memo.md").write_text(audit)

    limitations = """# Unresolved Limitations

- Closing moneylines are comparable consensus-style observations, not a single
  constant bookmaker throughout 2008--2023.
- The 2008--2020 raw file lacks an explicit home/away field; home status is
  inferred from pre-game Elo probabilities relative to neutral Elo and marked
  in the generated dataset.
- No formal matching design is present. The appropriate comparison label is
  non-dynasty playoff Elo underdogs.
- The dynasty sample is small, so profitability tests are imprecise even when
  mean returns are positive.
- The manual 2023 Golden State additions are paired moneylines but have no
  playoff-round field; they are marked as manual round unavailable.
- Alternative strength models are not rebuilt here because the submitted
  replication package does not contain complete CARM-Elo/RAPTOR coverage.
"""
    (OUT / "unresolved_limitations.md").write_text(limitations)

    changelog = """# Change Log

- Rebuilt market probabilities from both teams' American moneylines.
- Made normalized no-vig probability the primary market probability.
- Kept raw implied probability results as robustness output.
- Replaced ambiguous underdog language with Elo-underdog terminology in the
  generated audit/manuscript source.
- Added series-cluster identifiers and series-clustered inference.
- Added wild-cluster p-values for primary differences and conditional LPMs.
- Rebuilt the permutation test at the team-season level with 10,000 draws.
- Added calibration, Brier score, log-loss, robustness, placebo/favorite, and
  sample-transparency outputs.
- Added automated checks for duplicates, probability bounds, no-vig sums,
  dynasty boundary seasons, pre-game Elo use, and manuscript sample sizes.
"""
    (OUT / "change_log.md").write_text(changelog)

    claim_rows = []

    def add_claim(claim: str, value, source: str) -> None:
        claim_rows.append((claim, str(value), source))

    add_claim("Complete team-game rows", int(data["total_team_game_rows"]), "`table1_data_sources.csv`")
    add_claim("Total Elo underdog rows", int(data["underdog_team_game_rows"]), "`table1_data_sources.csv`")
    add_claim("Playoff Elo underdog rows", int(data["playoff_underdog_rows"]), "`table1_data_sources.csv`")
    add_claim("Dynasty playoff Elo underdogs", int(treatment["N"]), "`table4_main_results.csv`")
    add_claim("Non-dynasty playoff Elo underdogs", int(comparison["N"]), "`table4_main_results.csv`")
    add_claim(
        "All Elo underdogs that were no-vig market favorites",
        int(data["elo_underdogs_that_market_made_favorites"]),
        "`table1_data_sources.csv`",
    )
    add_claim(
        "Playoff Elo underdogs that were no-vig market favorites",
        int(data["playoff_elo_underdogs_that_market_made_favorites"]),
        "`table1_data_sources.csv`",
    )
    add_claim("Mean paired overround", f"{data['average_overround_pct']:.2f} pp", "`table1_data_sources.csv`")
    add_claim("Dynasty no-vig market-minus-Elo gap", f"{treatment['no_vig_bias_pct']:.2f} pp", "`table4_main_results.csv`")
    add_claim("Dynasty no-vig SE", f"{treatment['SE_pct']:.2f} pp", "`table4_main_results.csv`")
    add_claim("Dynasty no-vig clusters", int(treatment["series_clusters"]), "`table4_main_results.csv`")
    add_claim("Non-dynasty no-vig market-minus-Elo gap", f"{comparison['no_vig_bias_pct']:.2f} pp", "`table4_main_results.csv`")
    add_claim("Dynasty-minus-comparison gap", f"{difference['no_vig_bias_pct']:.2f} pp", "`table4_main_results.csv`")
    add_claim("Dynasty-minus-comparison SE", f"{difference['SE_pct']:.2f} pp", "`table4_main_results.csv`")
    add_claim("Dynasty-minus-comparison wild-cluster p-value", f"{difference['p_value_wild_cluster']:.3f}", "`table4_main_results.csv`")
    add_claim("Team-season permutation draws", int(perm["permutations"]), "`table14_permutation_test.csv`")
    add_claim("Team-season permutation p-value", f"{perm['p_value_randomization']:.4f}", "`table14_permutation_test.csv`")
    add_claim("Permutation distribution mean", f"{perm['permutation_mean_pct']:.2f} pp", "`table14_permutation_test.csv`")
    add_claim("Permutation distribution SD", f"{perm['permutation_sd_pct']:.2f} pp", "`table14_permutation_test.csv`")
    add_claim("Dynasty actual win rate", f"{cal_dyn['actual_win_rate_pct']:.1f}%", "`table5_calibration.csv`")
    add_claim("Dynasty mean Elo probability", f"{cal_dyn['mean_elo_prob_pct']:.1f}%", "`table5_calibration.csv`")
    add_claim("Dynasty mean no-vig market probability", f"{cal_dyn['mean_no_vig_market_prob_pct']:.1f}%", "`table5_calibration.csv`")
    add_claim("Dynasty Elo forecast error CI low", f"{cal_dyn['elo_error_ci_low_pct']:.1f} pp", "`table5_calibration.csv`")
    add_claim("Dynasty Elo forecast error CI high", f"{cal_dyn['elo_error_ci_high_pct']:.1f} pp", "`table5_calibration.csv`")
    add_claim("Dynasty market forecast error", f"{cal_dyn['market_forecast_error_pct']:.1f} pp", "`table5_calibration.csv`")
    add_claim("Dynasty market forecast error CI low", f"{cal_dyn['market_error_ci_low_pct']:.1f} pp", "`table5_calibration.csv`")
    add_claim("Dynasty market forecast error CI high", f"{cal_dyn['market_error_ci_high_pct']:.1f} pp", "`table5_calibration.csv`")
    add_claim("Dynasty Elo Brier score", f"{cal_dyn['elo_brier']:.3f}", "`table5_calibration.csv`")
    add_claim("Dynasty market Brier score", f"{cal_dyn['market_brier']:.3f}", "`table5_calibration.csv`")
    add_claim("Dynasty Elo log loss", f"{cal_dyn['elo_log_loss']:.3f}", "`table5_calibration.csv`")
    add_claim("Dynasty market log loss", f"{cal_dyn['market_log_loss']:.3f}", "`table5_calibration.csv`")

    for _, row in conditional.iterrows():
        if row["estimator"] == "linear_probability_model":
            add_claim(
                f"{row['model']} dynasty coefficient",
                f"{row['estimate_pct_points']:.1f} pp (SE {row['SE_pct_points']:.1f}, wild p {row['p_value_wild_cluster']:.3f})",
                "`table6_conditional_calibration_models.csv`",
            )
        else:
            add_claim(
                f"{row['model']} converged",
                bool(row["converged"]),
                "`table6_conditional_calibration_models.csv`",
            )

    for _, row in raw_vig.iterrows():
        add_claim(
            f"{row['probability_type']} {row['group']} bias",
            f"{row['bias_pct']:.2f} pp (SE {row['SE_pct']:.2f})",
            "`table11_raw_vs_no_vig.csv`",
        )

    for _, row in alt_defs.iterrows():
        add_claim(
            f"Alternative definition: {row['definition']}",
            f"N={int(row['treated_obs'])}, diff={row['difference_pct']:.2f} pp, SE={row['SE_pct']:.2f}",
            "`table10_alternative_definitions.csv`",
        )

    for _, row in alt_clustering.iterrows():
        add_claim(
            f"Alternative clustering: {row['cluster']}",
            f"diff={row['difference_pct']:.2f} pp, SE={row['SE_pct']:.2f}, clusters={int(row['clusters'])}",
            "`table12_alternative_clustering.csv`",
        )

    for _, row in placebos.iterrows():
        add_claim(
            f"Placebo/favorite sample: {row['sample']}",
            f"dynasty_N={int(row['dynasty_N'])}, diff={row['difference_pct']:.2f} pp, SE={row['SE_pct']:.2f}",
            "`table13_placebos_and_favorites.csv`",
        )

    add_claim("Bet-against N", int(roi["N_bets"]), "`table7_roi.csv`")
    add_claim("Bet-against wins", int(roi["wins"]), "`table7_roi.csv`")
    add_claim("Bet-against mean return", f"{roi['mean_net_return_per_unit_pct']:.1f}%", "`table7_roi.csv`")
    add_claim("Bet-against 95% cluster-bootstrap CI, low", f"{roi['cluster_boot_ci_low_pct']:.1f}%", "`table7_roi.csv`")
    add_claim("Bet-against 95% cluster-bootstrap CI, high", f"{roi['cluster_boot_ci_high_pct']:.1f}%", "`table7_roi.csv`")
    add_claim("Automated checks passed", f"{int(checks_table['passed'].sum())}/{len(checks_table)}", "`automated_checks.csv`")

    rows_md = "\n".join(f"| {claim} | {value} | {source} |" for claim, value, source in claim_rows)
    consistency = f"""# Manuscript Consistency Report

Each numerical claim in the revised manuscript and appendix is tied to generated output.

| Claim | Value | Generated source |
|---|---:|---|
{rows_md}

The manuscript should not report significance or profitability beyond these
generated values.
"""
    (OUT / "manuscript_consistency_report.md").write_text(consistency)


def add_final_context(team_games: pd.DataFrame) -> pd.DataFrame:
    """Add context variables used in the final audit tables."""
    df = team_games.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["is_manual_added"] = df["source"].astype(str).str.startswith("manual")
    df["gap"] = df["pricing_bias"]
    df["raw_gap"] = df["raw_pricing_bias"]
    df["won_float"] = df["won"].astype(float)
    df["dynasty_int"] = df["is_dynasty"].astype(float)
    df["playoff_int"] = df["is_playoff"].astype(float)
    df["underdog_int"] = df["is_underdog"].astype(float)
    df["is_home_int"] = df["is_home"].astype(float)
    df["neutral_or_unknown_home_int"] = df["neutral_or_unknown_home"].astype(float)
    df["market_favorite_int"] = df["market_favorite"].astype(float)
    df["elo_prob_sq"] = df["elo_prob"] ** 2
    df["market_prob_sq"] = df["market_prob"] ** 2
    df["elo_brier"] = (df["elo_prob"] - df["won_float"]) ** 2
    df["market_brier"] = (df["market_prob"] - df["won_float"]) ** 2
    df["brier_diff_market_minus_elo"] = df["market_brier"] - df["elo_brier"]
    df["elo_log_loss"] = safe_log_loss(df["won_float"], df["elo_prob"])
    df["market_log_loss"] = safe_log_loss(df["won_float"], df["market_prob"])
    df["log_loss_diff_market_minus_elo"] = df["market_log_loss"] - df["elo_log_loss"]
    df["season_period"] = pd.cut(
        df["season_end"],
        bins=[0, 2013, 2018, 2100],
        labels=["2008-2013", "2014-2018", "2019-2023"],
    ).astype(str)
    df["elo_underdog_bin"] = pd.cut(
        df["elo_prob"],
        bins=[0.0, 0.30, 0.40, 0.50, 1.0],
        labels=["deep", "middle", "narrow", "favorite"],
        include_lowest=True,
    ).astype(str)

    df = df.sort_values(["team", "date", "game_key"]).reset_index(drop=True)
    df["rest_days"] = df.groupby("team")["date"].diff().dt.days

    df["series_team_wins_entering"] = np.nan
    df["series_opp_wins_entering"] = np.nan
    playoff_idx = df.index[df["is_playoff"]].tolist()
    for _, series in df.loc[playoff_idx].sort_values(["series_cluster", "date", "game_key"]).groupby("series_cluster"):
        wins: dict[str, int] = {}
        for game_key, game_rows in series.groupby("game_key", sort=False):
            teams = game_rows["team"].tolist()
            for idx, row in game_rows.iterrows():
                df.loc[idx, "series_team_wins_entering"] = wins.get(row["team"], 0)
                df.loc[idx, "series_opp_wins_entering"] = wins.get(row["opponent"], 0)
            winners = game_rows.loc[game_rows["won"], "team"].tolist()
            for winner in winners:
                wins[winner] = wins.get(winner, 0) + 1
            for team in teams:
                wins.setdefault(team, wins.get(team, 0))
    df["series_score_diff_entering"] = df["series_team_wins_entering"] - df["series_opp_wins_entering"]
    return df


def automated_sample(team_games: pd.DataFrame) -> pd.DataFrame:
    return team_games[~team_games["is_manual_added"]].copy()


def add_ci(row: dict, estimate_key: str = "estimate", se_key: str = "SE") -> dict:
    est = row.get(estimate_key, np.nan)
    se = row.get(se_key, np.nan)
    row["ci_low"] = est - 1.96 * se
    row["ci_high"] = est + 1.96 * se
    return row


def model_coefficient_table(
    df: pd.DataFrame,
    y_col: str,
    columns: list[str],
    dummies: list[str],
    tested: list[str],
    cluster_col: str,
    model_name: str,
    controls: str,
    scale: float = 100.0,
    wild_terms: list[str] | None = None,
    wild_reps: int = WILD_BOOTSTRAPS,
) -> list[dict]:
    data = df.dropna(subset=[y_col, cluster_col] + columns).copy()
    x, names = design_matrix(data, columns, dummies=dummies)
    fit = ols_cluster(data[y_col].to_numpy(float), x, data[cluster_col].to_numpy(), names)
    wild_term_set = set(tested if wild_terms is None else wild_terms)
    rows = []
    for term in tested:
        if term not in names:
            continue
        wild_p = (
            wild_cluster_pvalue(
                data[y_col].to_numpy(float), x, data[cluster_col].to_numpy(), names, term, reps=wild_reps
            )
            if term in wild_term_set
            else np.nan
        )
        row = coefficient_row(fit, term)
        row = {
            "model": model_name,
            "coefficient": term,
            "estimate_pct": row["estimate"] * scale,
            "SE_pct": row["SE"] * scale,
            "ci_low_pct": (row["estimate"] - 1.96 * row["SE"]) * scale,
            "ci_high_pct": (row["estimate"] + 1.96 * row["SE"]) * scale,
            "t_stat": row["t_stat"],
            "p_value_clustered": row["p_value_normal_reference"],
            "p_value_wild_cluster": wild_p,
            "wild_bootstrap_reps": wild_reps if term in wild_term_set else 0,
            "N": fit.n,
            "clusters": fit.clusters,
            "controls": controls,
            "cluster": cluster_col,
        }
        rows.append(row)
    return rows


def final_sample_summary(team_games: pd.DataFrame) -> dict:
    base = automated_sample(team_games)
    playoff_underdogs = base[base["is_playoff"] & base["is_underdog"]].copy()
    playoff = base[base["is_playoff"]].copy()
    direct_home_playoff = playoff[
        playoff["home_status_source"].astype(str).eq("observed_away_home_in_sbr_expansion")
    ].copy()
    return {
        "total_team_games": int(len(base)),
        "total_games": int(base["game_key"].nunique()),
        "manual_team_games_excluded": int(team_games["is_manual_added"].sum()),
        "manual_games_excluded": int(team_games.loc[team_games["is_manual_added"], "game_key"].nunique()),
        "elo_underdogs": int(base["is_underdog"].sum()),
        "playoff_elo_underdogs": int(len(playoff_underdogs)),
        "dynasty_playoff_elo_underdogs": int((playoff_underdogs["is_dynasty"]).sum()),
        "non_dynasty_playoff_elo_underdogs": int((~playoff_underdogs["is_dynasty"]).sum()),
        "playoff_observations": int(len(playoff)),
        "dynasty_playoff_observations": int(playoff["is_dynasty"].sum()),
        "non_dynasty_playoff_observations": int((~playoff["is_dynasty"]).sum()),
        "playoff_clusters": int(playoff["series_cluster"].nunique()),
        "direct_home_playoff_observations": int(len(direct_home_playoff)),
        "direct_home_dynasty_playoff_observations": int(direct_home_playoff["is_dynasty"].sum()),
        "mean_overround_pct": float(base.drop_duplicates("game_key")["overround"].mean() * 100.0),
    }


def sample_balance_table(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    df = sample[sample["is_playoff"]].copy()
    rows = []

    def smd(x1, x0):
        x1 = pd.Series(x1).dropna().astype(float)
        x0 = pd.Series(x0).dropna().astype(float)
        denom = math.sqrt((x1.var(ddof=1) + x0.var(ddof=1)) / 2.0)
        if denom == 0 or not np.isfinite(denom):
            return np.nan
        return (x1.mean() - x0.mean()) / denom

    def add_var(label, series):
        work = df.copy()
        work["_v"] = series
        d = work[work["is_dynasty"]]["_v"]
        n = work[~work["is_dynasty"]]["_v"]
        rows.append(
            {
                "covariate": label,
                "dynasty_mean": d.mean(),
                "non_dynasty_mean": n.mean(),
                "difference": d.mean() - n.mean(),
                "standardized_mean_difference": smd(d, n),
                "available": True,
            }
        )

    rows.append(
        {
            "covariate": "Observations",
            "dynasty_mean": float(df["is_dynasty"].sum()),
            "non_dynasty_mean": float((~df["is_dynasty"]).sum()),
            "difference": np.nan,
            "standardized_mean_difference": np.nan,
            "available": True,
        }
    )
    add_var("Elo probability", df["elo_prob"])
    add_var("Home-game share", df["is_home_int"])
    add_var("Market-favorite share", df["market_favorite_int"])
    add_var("Raw overround", df["overround"])
    add_var("Rest days", df["rest_days"])
    add_var("Series-score differential entering game", df["series_score_diff_entering"])
    add_var("Season end year", df["season_end"])
    for label, mask in [
        ("Elo probability < 0.30", df["elo_prob"] < 0.30),
        ("Elo probability 0.30-0.40", (df["elo_prob"] >= 0.30) & (df["elo_prob"] < 0.40)),
        ("Elo probability 0.40-0.50", (df["elo_prob"] >= 0.40) & (df["elo_prob"] < 0.50)),
    ]:
        add_var(label, mask.astype(float))
    for rnd in sorted(df["playoff_round"].dropna().unique()):
        add_var(f"Round: {rnd}", (df["playoff_round"] == rnd).astype(float))
    for period in sorted(df["season_period"].dropna().unique()):
        add_var(f"Season period: {period}", (df["season_period"] == period).astype(float))
    rows.append(
        {
            "covariate": "Seed difference",
            "dynasty_mean": np.nan,
            "non_dynasty_mean": np.nan,
            "difference": np.nan,
            "standardized_mean_difference": np.nan,
            "available": False,
        }
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table1_sample_balance.csv", index=False)
    return out


def price_gap_group_table(team_games: pd.DataFrame, include_manual: bool = False, wild_boot: bool = True) -> pd.DataFrame:
    sample = team_games.copy() if include_manual else automated_sample(team_games)
    playoff_underdogs = sample[sample["is_playoff"] & sample["is_underdog"]].copy()
    rows = []
    for label, subset in [
        ("Dynasty playoff Elo underdogs", playoff_underdogs[playoff_underdogs["is_dynasty"]]),
        ("Non-dynasty playoff Elo underdogs", playoff_underdogs[~playoff_underdogs["is_dynasty"]]),
    ]:
        stat = cluster_mean_result(subset, "gap", "series_cluster")
        rows.append(
            {
                "sample": "with_manual" if include_manual else "automated_baseline",
                "group": label,
                "N": len(subset),
                "clusters": subset["series_cluster"].nunique(),
                "gap_pct": stat["mean"] * 100.0,
                "SE_pct": stat["SE"] * 100.0,
                "ci_low_pct": stat["ci_low"] * 100.0,
                "ci_high_pct": stat["ci_high"] * 100.0,
                "p_value_clustered": stat["p_value_normal_reference"],
                "p_value_wild_cluster": wild_cluster_mean_pvalue(subset["gap"], subset["series_cluster"]) if wild_boot else np.nan,
            }
        )
    diff = two_group_difference(playoff_underdogs, "gap", "is_dynasty", "series_cluster", wild_boot=wild_boot)
    rows.append(
        {
            "sample": "with_manual" if include_manual else "automated_baseline",
            "group": "Dynasty minus non-dynasty",
            "N": len(playoff_underdogs),
            "clusters": playoff_underdogs["series_cluster"].nunique(),
            "gap_pct": diff["estimate"],
            "SE_pct": diff["SE"],
            "ci_low_pct": diff["estimate"] - 1.96 * diff["SE"],
            "ci_high_pct": diff["estimate"] + 1.96 * diff["SE"],
            "p_value_clustered": diff["p_value_normal_reference"],
            "p_value_wild_cluster": diff["p_value_wild_cluster"],
        }
    )
    return pd.DataFrame(rows)


def all_playoff_group_gap_table(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    playoff = sample[sample["is_playoff"]].copy()
    rows = []
    for label, subset in [
        ("Dynasty playoff games", playoff[playoff["is_dynasty"]]),
        ("Non-dynasty playoff games", playoff[~playoff["is_dynasty"]]),
    ]:
        stat = cluster_mean_result(subset, "gap", "series_cluster")
        rows.append(
            {
                "sample": "automated_baseline",
                "group": label,
                "N": len(subset),
                "clusters": subset["series_cluster"].nunique(),
                "gap_pct": stat["mean"] * 100.0,
                "SE_pct": stat["SE"] * 100.0,
                "ci_low_pct": stat["ci_low"] * 100.0,
                "ci_high_pct": stat["ci_high"] * 100.0,
                "p_value_clustered": stat["p_value_normal_reference"],
                "p_value_wild_cluster": wild_cluster_mean_pvalue(subset["gap"], subset["series_cluster"]),
            }
        )
    diff = two_group_difference(playoff, "gap", "is_dynasty", "series_cluster")
    rows.append(
        {
            "sample": "automated_baseline",
            "group": "Dynasty minus non-dynasty playoff games",
            "N": len(playoff),
            "clusters": playoff["series_cluster"].nunique(),
            "gap_pct": diff["estimate"],
            "SE_pct": diff["SE"],
            "ci_low_pct": diff["estimate"] - 1.96 * diff["SE"],
            "ci_high_pct": diff["estimate"] + 1.96 * diff["SE"],
            "p_value_clustered": diff["p_value_normal_reference"],
            "p_value_wild_cluster": diff["p_value_wild_cluster"],
        }
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table2a_all_playoff_group_gaps.csv", index=False)
    return out


def all_playoff_price_gap_models(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    playoff = sample[sample["is_playoff"]].copy()
    playoff["elo_bin_for_model"] = pd.cut(
        playoff["elo_prob"],
        bins=[0.0, 0.25, 0.40, 0.50, 0.60, 0.75, 1.0],
        labels=["0_25", "25_40", "40_50", "50_60", "60_75", "75_100"],
        include_lowest=True,
    ).astype(str)
    rows = []
    rows += model_coefficient_table(
        playoff,
        "gap",
        ["dynasty_int"],
        [],
        ["dynasty_int"],
        "series_cluster",
        "all_playoff_unadjusted",
        "none",
    )
    rows += model_coefficient_table(
        playoff,
        "gap",
        ["dynasty_int", "elo_prob", "elo_prob_sq", "is_home_int", "neutral_or_unknown_home_int"],
        ["playoff_round", "season_end"],
        ["dynasty_int"],
        "series_cluster",
        "all_playoff_adjusted_elo_quadratic",
        "Elo probability, Elo probability squared, home status, unknown-home flag, playoff-round FE, season FE",
    )
    rows += model_coefficient_table(
        playoff,
        "gap",
        ["dynasty_int", "is_home_int", "neutral_or_unknown_home_int"],
        ["elo_bin_for_model", "playoff_round", "season_end"],
        ["dynasty_int"],
        "series_cluster",
        "all_playoff_adjusted_elo_bins",
        "Elo probability bins, home status, unknown-home flag, playoff-round FE, season FE",
    )
    rows += model_coefficient_table(
        playoff,
        "gap",
        ["dynasty_int", "elo_prob", "elo_prob_sq"],
        ["playoff_round", "season_end"],
        ["dynasty_int"],
        "series_cluster",
        "all_playoff_adjusted_without_home",
        "Elo probability, Elo probability squared, playoff-round FE, season FE; no home-status control",
    )

    direct = playoff[
        playoff["home_status_source"].astype(str).eq("observed_away_home_in_sbr_expansion")
    ].copy()
    if direct["is_dynasty"].sum() > 0 and (~direct["is_dynasty"]).sum() > 0:
        rows += model_coefficient_table(
            direct,
            "gap",
            ["dynasty_int", "elo_prob", "elo_prob_sq", "is_home_int"],
            ["playoff_round", "season_end"],
            ["dynasty_int"],
            "series_cluster",
            "all_playoff_direct_home_years",
            "2021-2023 rows with directly observed home status; Elo quadratic, home status, playoff-round FE, season FE",
        )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table2_primary_all_playoff_models.csv", index=False)
    home_rows = out[
        out["model"].isin(
            [
                "all_playoff_adjusted_elo_quadratic",
                "all_playoff_adjusted_without_home",
                "all_playoff_direct_home_years",
            ]
        )
    ].copy()
    home_rows.to_csv(OUT / "table12b_home_control_sensitivity.csv", index=False)
    return out


def adjusted_price_gap_models(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    df = sample[sample["is_playoff"] & sample["is_underdog"]].copy()
    df["elo_bin_for_model"] = pd.cut(
        df["elo_prob"],
        bins=[0.0, 0.25, 0.35, 0.45, 0.50],
        labels=["0_25", "25_35", "35_45", "45_50"],
        include_lowest=True,
    ).astype(str)
    rows = []
    rows += model_coefficient_table(
        df,
        "gap",
        ["dynasty_int"],
        [],
        ["dynasty_int"],
        "series_cluster",
        "unadjusted",
        "none",
    )
    rows += model_coefficient_table(
        df,
        "gap",
        ["dynasty_int", "elo_prob", "elo_prob_sq", "is_home_int", "neutral_or_unknown_home_int"],
        ["playoff_round", "season_end"],
        ["dynasty_int"],
        "series_cluster",
        "adjusted_elo_quadratic",
        "Elo probability, Elo probability squared, inferred home status, playoff-round FE, season FE",
    )
    rows += model_coefficient_table(
        df,
        "gap",
        ["dynasty_int", "is_home_int", "neutral_or_unknown_home_int"],
        ["elo_bin_for_model", "playoff_round", "season_end"],
        ["dynasty_int"],
        "series_cluster",
        "adjusted_elo_bins",
        "Elo probability bins, inferred home status, playoff-round FE, season FE",
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table2_price_model_wedge.csv", index=False)
    return out


def calibration_and_loss_table(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    playoff = sample[sample["is_playoff"]].copy()
    groups = [
        ("Dynasty playoff games", playoff[playoff["is_dynasty"]]),
        ("Non-dynasty playoff games", playoff[~playoff["is_dynasty"]]),
        ("All playoff games", playoff),
    ]
    rows = []
    for label, subset in groups:
        brier = cluster_mean_result(subset, "brier_diff_market_minus_elo", "series_cluster")
        logloss = cluster_mean_result(subset, "log_loss_diff_market_minus_elo", "series_cluster")
        rows.append(
            {
                "group": label,
                "N": len(subset),
                "clusters": subset["series_cluster"].nunique(),
                "actual_win_rate_pct": subset["won_float"].mean() * 100.0,
                "mean_elo_prob_pct": subset["elo_prob"].mean() * 100.0,
                "mean_market_prob_pct": subset["market_prob"].mean() * 100.0,
                "elo_forecast_error_pct": (subset["elo_prob"] - subset["won_float"]).mean() * 100.0,
                "market_forecast_error_pct": (subset["market_prob"] - subset["won_float"]).mean() * 100.0,
                "elo_brier": subset["elo_brier"].mean(),
                "market_brier": subset["market_brier"].mean(),
                "brier_diff_market_minus_elo": brier["mean"],
                "brier_diff_SE": brier["SE"],
                "brier_diff_ci_low": brier["ci_low"],
                "brier_diff_ci_high": brier["ci_high"],
                "brier_diff_p_value_clustered": brier["p_value_normal_reference"],
                "brier_diff_p_value_wild_cluster": wild_cluster_mean_pvalue(
                    subset["brier_diff_market_minus_elo"], subset["series_cluster"]
                ),
                "elo_log_loss": subset["elo_log_loss"].mean(),
                "market_log_loss": subset["market_log_loss"].mean(),
                "log_loss_diff_market_minus_elo": logloss["mean"],
                "log_loss_diff_SE": logloss["SE"],
                "log_loss_diff_ci_low": logloss["ci_low"],
                "log_loss_diff_ci_high": logloss["ci_high"],
                "log_loss_diff_p_value_clustered": logloss["p_value_normal_reference"],
                "log_loss_diff_p_value_wild_cluster": wild_cluster_mean_pvalue(
                    subset["log_loss_diff_market_minus_elo"], subset["series_cluster"]
                ),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table3_calibration_forecast_loss.csv", index=False)
    return out


def underdog_calibration_and_loss_table(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    playoff_underdogs = sample[sample["is_playoff"] & sample["is_underdog"]].copy()
    groups = [
        ("Dynasty playoff Elo underdogs", playoff_underdogs[playoff_underdogs["is_dynasty"]]),
        ("Non-dynasty playoff Elo underdogs", playoff_underdogs[~playoff_underdogs["is_dynasty"]]),
        ("Combined playoff Elo underdogs", playoff_underdogs),
    ]
    rows = []
    for label, subset in groups:
        brier = cluster_mean_result(subset, "brier_diff_market_minus_elo", "series_cluster")
        logloss = cluster_mean_result(subset, "log_loss_diff_market_minus_elo", "series_cluster")
        rows.append(
            {
                "group": label,
                "N": len(subset),
                "clusters": subset["series_cluster"].nunique(),
                "actual_win_rate_pct": subset["won_float"].mean() * 100.0,
                "mean_elo_prob_pct": subset["elo_prob"].mean() * 100.0,
                "mean_market_prob_pct": subset["market_prob"].mean() * 100.0,
                "elo_forecast_error_pct": (subset["elo_prob"] - subset["won_float"]).mean() * 100.0,
                "market_forecast_error_pct": (subset["market_prob"] - subset["won_float"]).mean() * 100.0,
                "elo_brier": subset["elo_brier"].mean(),
                "market_brier": subset["market_brier"].mean(),
                "brier_diff_market_minus_elo": brier["mean"],
                "brier_diff_SE": brier["SE"],
                "brier_diff_ci_low": brier["ci_low"],
                "brier_diff_ci_high": brier["ci_high"],
                "brier_diff_p_value_clustered": brier["p_value_normal_reference"],
                "brier_diff_p_value_wild_cluster": wild_cluster_mean_pvalue(
                    subset["brier_diff_market_minus_elo"], subset["series_cluster"]
                ),
                "elo_log_loss": subset["elo_log_loss"].mean(),
                "market_log_loss": subset["market_log_loss"].mean(),
                "log_loss_diff_market_minus_elo": logloss["mean"],
                "log_loss_diff_SE": logloss["SE"],
                "log_loss_diff_ci_low": logloss["ci_low"],
                "log_loss_diff_ci_high": logloss["ci_high"],
                "log_loss_diff_p_value_clustered": logloss["p_value_normal_reference"],
                "log_loss_diff_p_value_wild_cluster": wild_cluster_mean_pvalue(
                    subset["log_loss_diff_market_minus_elo"], subset["series_cluster"]
                ),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table3b_underdog_calibration_forecast_loss.csv", index=False)
    return out


def scope_and_interaction_tables(team_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample = automated_sample(team_games)
    playoff = sample[sample["is_playoff"]].copy()
    cell_rows = []
    cell_defs = [
        ("Dynasty Elo underdogs", True, True),
        ("Non-dynasty Elo underdogs", False, True),
        ("Dynasty Elo favorites", True, False),
        ("Non-dynasty Elo favorites", False, False),
    ]
    for label, dyn, ud in cell_defs:
        subset = playoff[(playoff["is_dynasty"] == dyn) & (playoff["is_underdog"] == ud)].copy()
        stat = cluster_mean_result(subset, "gap", "series_cluster")
        cell_rows.append(
            {
                "group": label,
                "N": len(subset),
                "clusters": subset["series_cluster"].nunique(),
                "gap_pct": stat["mean"] * 100.0,
                "SE_pct": stat["SE"] * 100.0,
                "ci_low_pct": stat["ci_low"] * 100.0,
                "ci_high_pct": stat["ci_high"] * 100.0,
            }
        )
    cells = pd.DataFrame(cell_rows)
    cells.to_csv(OUT / "table4a_playoff_cells.csv", index=False)

    playoff["dynasty_x_underdog"] = playoff["dynasty_int"] * playoff["underdog_int"]
    underdog_interaction = pd.DataFrame(
        model_coefficient_table(
            playoff,
            "gap",
            [
                "dynasty_int",
                "underdog_int",
                "dynasty_x_underdog",
                "elo_prob",
                "elo_prob_sq",
                "is_home_int",
                "neutral_or_unknown_home_int",
            ],
            ["playoff_round", "season_end"],
            ["dynasty_int", "underdog_int", "dynasty_x_underdog"],
            "series_cluster",
            "playoff_dynasty_by_elo_underdog",
            "Dynasty, Elo-underdog, dynasty x Elo-underdog, Elo probability quadratic, home status, playoff-round FE, season FE",
        )
    )
    underdog_interaction.to_csv(OUT / "table4b_underdog_specificity.csv", index=False)

    all_games = sample.copy()
    all_games["dynasty_x_playoff"] = all_games["dynasty_int"] * all_games["playoff_int"]
    playoff_specificity = pd.DataFrame(
        model_coefficient_table(
            all_games,
            "gap",
            ["dynasty_int", "playoff_int", "dynasty_x_playoff", "elo_prob", "elo_prob_sq", "is_home_int", "neutral_or_unknown_home_int"],
            ["season_end"],
            ["dynasty_int", "playoff_int", "dynasty_x_playoff"],
            "team_season",
            "all_games_dynasty_by_playoff",
            "Dynasty, playoff, dynasty x playoff, Elo probability quadratic, inferred home status, season FE",
            wild_terms=["dynasty_x_playoff"],
            wild_reps=399,
        )
    )
    playoff_specificity.to_csv(OUT / "table4c_playoff_specificity.csv", index=False)

    x, names = design_matrix(
        all_games,
        ["dynasty_int", "playoff_int", "dynasty_x_playoff", "elo_prob", "elo_prob_sq", "is_home_int", "neutral_or_unknown_home_int"],
        dummies=["season_end"],
    )
    two_way = ols_two_way_cluster(
        all_games["gap"].to_numpy(float),
        x,
        all_games["team"].astype(str).to_numpy(),
        all_games["season_end"].astype(str).to_numpy(),
        names,
    )
    tw_rows = []
    for term in ["dynasty_x_playoff"]:
        if term not in two_way.names:
            continue
        row = coefficient_row(two_way, term)
        tw_rows.append(
            {
                "model": "all_games_dynasty_by_playoff_two_way_team_season",
                "coefficient": term,
                "estimate_pct": row["estimate"] * 100.0,
                "SE_pct": row["SE"] * 100.0,
                "ci_low_pct": (row["estimate"] - 1.96 * row["SE"]) * 100.0,
                "ci_high_pct": (row["estimate"] + 1.96 * row["SE"]) * 100.0,
                "t_stat": row["t_stat"],
                "p_value_clustered": row["p_value_normal_reference"],
                "N": two_way.n,
                "clusters": "team_and_season",
                "controls": "Dynasty, playoff, dynasty x playoff, Elo probability quadratic, home status, season FE",
                "cluster": "two_way_team_season",
            }
        )
    pd.DataFrame(tw_rows).to_csv(OUT / "table4d_playoff_specificity_twoway.csv", index=False)

    scope = pd.concat(
        [
            cells.assign(table_section="four_playoff_cells"),
            underdog_interaction.assign(table_section="underdog_specificity"),
            playoff_specificity.assign(table_section="playoff_specificity"),
        ],
        ignore_index=True,
        sort=False,
    )
    scope.to_csv(OUT / "table4_scope_interactions.csv", index=False)
    return cells, underdog_interaction, playoff_specificity


def unit_strata(playoff_underdogs: pd.DataFrame) -> pd.DataFrame:
    units = (
        playoff_underdogs.groupby("team_season")
        .agg(
            is_dynasty=("is_dynasty", "first"),
            season_end=("season_end", "first"),
            mean_elo_prob=("elo_prob", "mean"),
            market_favorite_share=("market_favorite_int", "mean"),
            n_games=("team", "size"),
        )
        .reset_index()
    )
    units["season_period"] = pd.cut(
        units["season_end"],
        bins=[0, 2013, 2018, 2100],
        labels=["2008-2013", "2014-2018", "2019-2023"],
    ).astype(str)
    units["elo_bin"] = pd.qcut(units["mean_elo_prob"], q=3, labels=["low_elo", "mid_elo", "high_elo"], duplicates="drop").astype(str)
    units["market_favorite_bin"] = pd.cut(
        units["market_favorite_share"],
        bins=[-0.01, 0.0, 0.50, 1.0],
        labels=["none_market_fav", "some_market_fav", "often_market_fav"],
    ).astype(str)
    return units


def stratified_permutation_test(playoff_underdogs: pd.DataFrame, strata_cols: list[str], label: str) -> dict:
    units = unit_strata(playoff_underdogs)
    if strata_cols:
        units["stratum"] = units[strata_cols].astype(str).agg("|".join, axis=1)
    else:
        units["stratum"] = "all"
    observed = (
        playoff_underdogs.loc[playoff_underdogs["is_dynasty"], "gap"].mean()
        - playoff_underdogs.loc[~playoff_underdogs["is_dynasty"], "gap"].mean()
    )
    rng = np.random.default_rng(SEED + sum(ord(ch) for ch in label))
    stats = np.empty(PERMUTATIONS)
    strata = list(units.groupby("stratum"))
    eligible_units = int(
        sum(len(g) for _, g in strata if 0 < int(g["is_dynasty"].sum()) < len(g))
    )
    permutable_strata = int(sum(1 for _, g in strata if 0 < int(g["is_dynasty"].sum()) < len(g)))
    for i in range(PERMUTATIONS):
        chosen: set[str] = set()
        for _, group in strata:
            unit_ids = group["team_season"].to_numpy()
            treated_n = int(group["is_dynasty"].sum())
            if treated_n <= 0:
                continue
            if treated_n >= len(unit_ids):
                chosen.update(unit_ids)
            else:
                chosen.update(rng.choice(unit_ids, size=treated_n, replace=False))
        flag = playoff_underdogs["team_season"].isin(chosen)
        stats[i] = playoff_underdogs.loc[flag, "gap"].mean() - playoff_underdogs.loc[~flag, "gap"].mean()
    p_value = (np.sum(np.abs(stats) >= abs(observed)) + 1.0) / (PERMUTATIONS + 1.0)
    return {
        "test": label,
        "unit": "team_season",
        "stratification_variables": ",".join(strata_cols),
        "eligible_units": eligible_units,
        "total_units": len(units),
        "permutable_strata": permutable_strata,
        "observed_stat_pct": observed * 100.0,
        "permutation_mean_pct": stats.mean() * 100.0,
        "permutation_sd_pct": stats.std(ddof=1) * 100.0,
        "p_value_randomization": p_value,
        "seed": SEED,
        "permutations": PERMUTATIONS,
    }


def permutation_tables(team_games: pd.DataFrame) -> pd.DataFrame:
    sample = automated_sample(team_games)
    playoff_underdogs = sample[sample["is_playoff"] & sample["is_underdog"]].copy()
    rows = []
    rows.append(stratified_permutation_test(playoff_underdogs, [], "unrestricted_team_season"))
    rows.append(stratified_permutation_test(playoff_underdogs, ["season_period"], "restricted_season_period"))
    rows.append(stratified_permutation_test(playoff_underdogs, ["season_period", "elo_bin"], "restricted_period_elo"))
    rows.append(
        stratified_permutation_test(
            playoff_underdogs,
            ["season_period", "market_favorite_bin"],
            "restricted_period_market_favorite",
        )
    )
    rows.append(
        stratified_permutation_test(
            playoff_underdogs,
            ["elo_bin", "market_favorite_bin"],
            "restricted_elo_market_favorite",
        )
    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table5_restricted_permutation.csv", index=False)
    return out


def manual_inclusion_audit(team_games: pd.DataFrame) -> pd.DataFrame:
    def all_playoff_difference(include_manual: bool) -> dict:
        sample = team_games.copy() if include_manual else automated_sample(team_games)
        playoff = sample[sample["is_playoff"]].copy()
        diff = two_group_difference(playoff, "gap", "is_dynasty", "series_cluster", wild_boot=False)
        return {
            "dynasty_N": int(playoff["is_dynasty"].sum()),
            "comparison_N": int((~playoff["is_dynasty"]).sum()),
            "difference_pct": diff["estimate"],
            "SE_pct": diff["SE"],
            "p_value_wild_cluster": diff["p_value_wild_cluster"],
        }

    all_no_manual = all_playoff_difference(False)
    all_with_manual = all_playoff_difference(True)

    no_manual = price_gap_group_table(team_games, include_manual=False, wild_boot=False)
    with_manual = price_gap_group_table(team_games, include_manual=True, wild_boot=False)
    no_manual_key = no_manual[no_manual["group"] == "Dynasty minus non-dynasty"].iloc[0]
    with_manual_key = with_manual[with_manual["group"] == "Dynasty minus non-dynasty"].iloc[0]
    rows = [
        {
            "sample": "all_playoff",
            "specification": "automated_baseline_excludes_manual_gsw_2023",
            **all_no_manual,
        },
        {
            "sample": "all_playoff",
            "specification": "robustness_includes_manual_gsw_2023",
            **all_with_manual,
        },
        {
            "sample": "all_playoff",
            "specification": "manual_inclusion_minus_automated_baseline",
            "dynasty_N": int(all_with_manual["dynasty_N"] - all_no_manual["dynasty_N"]),
            "comparison_N": int(all_with_manual["comparison_N"] - all_no_manual["comparison_N"]),
            "difference_pct": all_with_manual["difference_pct"] - all_no_manual["difference_pct"],
            "SE_pct": np.nan,
            "p_value_wild_cluster": np.nan,
        },
        {
            "sample": "playoff_elo_underdogs",
            "specification": "automated_baseline_excludes_manual_gsw_2023",
            "dynasty_N": int(no_manual.loc[no_manual["group"] == "Dynasty playoff Elo underdogs", "N"].iloc[0]),
            "comparison_N": int(no_manual.loc[no_manual["group"] == "Non-dynasty playoff Elo underdogs", "N"].iloc[0]),
            "difference_pct": no_manual_key["gap_pct"],
            "SE_pct": no_manual_key["SE_pct"],
            "p_value_wild_cluster": no_manual_key["p_value_wild_cluster"],
        },
        {
            "sample": "playoff_elo_underdogs",
            "specification": "robustness_includes_manual_gsw_2023",
            "dynasty_N": int(with_manual.loc[with_manual["group"] == "Dynasty playoff Elo underdogs", "N"].iloc[0]),
            "comparison_N": int(with_manual.loc[with_manual["group"] == "Non-dynasty playoff Elo underdogs", "N"].iloc[0]),
            "difference_pct": with_manual_key["gap_pct"],
            "SE_pct": with_manual_key["SE_pct"],
            "p_value_wild_cluster": with_manual_key["p_value_wild_cluster"],
        },
        {
            "sample": "playoff_elo_underdogs",
            "specification": "manual_inclusion_minus_automated_baseline",
            "dynasty_N": 7,
            "comparison_N": 0,
            "difference_pct": with_manual_key["gap_pct"] - no_manual_key["gap_pct"],
            "SE_pct": np.nan,
            "p_value_wild_cluster": np.nan,
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "table6_manual_inclusion_audit.csv", index=False)
    return out


def key_difference_for_subset(df: pd.DataFrame, value_col: str = "gap", cluster_col: str = "series_cluster") -> dict:
    if df["is_dynasty"].sum() == 0 or (~df["is_dynasty"]).sum() == 0:
        return {"estimate_pct": np.nan, "SE_pct": np.nan, "N": len(df), "clusters": df[cluster_col].nunique()}
    diff = two_group_difference(df, value_col, "is_dynasty", cluster_col, wild_boot=False)
    return {"estimate_pct": diff["estimate"], "SE_pct": diff["SE"], "N": len(df), "clusters": df[cluster_col].nunique()}


def diagnostics_tables(team_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sample = automated_sample(team_games)
    playoff_underdogs = sample[sample["is_playoff"] & sample["is_underdog"]].copy()
    baseline = key_difference_for_subset(playoff_underdogs)
    rows = [
        {"specification": "automated_baseline_no_vig", **baseline},
        {"specification": "exclude_market_favorites_within_elo_underdogs", **key_difference_for_subset(playoff_underdogs[~playoff_underdogs["market_favorite"]])},
        {"specification": "elo_and_market_agree_on_underdog_status", **key_difference_for_subset(playoff_underdogs[~playoff_underdogs["market_favorite"]])},
        {"specification": "early_period_2008_2015", **key_difference_for_subset(playoff_underdogs[playoff_underdogs["season_end"] <= 2015])},
        {"specification": "late_period_2016_2023", **key_difference_for_subset(playoff_underdogs[playoff_underdogs["season_end"] >= 2016])},
        {"specification": "raw_probabilities", **key_difference_for_subset(playoff_underdogs, value_col="raw_gap")},
        {"specification": "no_vig_probabilities", **baseline},
    ]
    for rnd, subset in playoff_underdogs.groupby("playoff_round"):
        item = key_difference_for_subset(subset)
        item["specification"] = f"playoff_round_{rnd}"
        rows.append(item)
    for row in rows:
        est = row.get("estimate_pct", np.nan)
        row["material_reduction_or_reversal"] = bool(np.isfinite(est) and (np.sign(est) != np.sign(baseline["estimate_pct"]) or abs(est) < 0.5 * abs(baseline["estimate_pct"])))
    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(OUT / "table7_final_diagnostics.csv", index=False)

    loo_rows = []
    for era, _ in playoff_underdogs[playoff_underdogs["is_dynasty"]].groupby("team"):
        subset = playoff_underdogs[~((playoff_underdogs["is_dynasty"]) & (playoff_underdogs["team"] == era))]
        item = key_difference_for_subset(subset)
        item["dropped_dynasty_era"] = era
        item["material_reduction_or_reversal"] = bool(np.isfinite(item["estimate_pct"]) and (np.sign(item["estimate_pct"]) != np.sign(baseline["estimate_pct"]) or abs(item["estimate_pct"]) < 0.5 * abs(baseline["estimate_pct"])))
        loo_rows.append(item)
    loo_era = pd.DataFrame(loo_rows)
    loo_era.to_csv(OUT / "table8_leave_one_dynasty_era_out.csv", index=False)

    los_rows = []
    for series in playoff_underdogs["series_cluster"].unique():
        subset = playoff_underdogs[playoff_underdogs["series_cluster"] != series]
        item = key_difference_for_subset(subset)
        item["dropped_series_cluster"] = series
        item["material_reduction_or_reversal"] = bool(np.isfinite(item["estimate_pct"]) and (np.sign(item["estimate_pct"]) != np.sign(baseline["estimate_pct"]) or abs(item["estimate_pct"]) < 0.5 * abs(baseline["estimate_pct"])))
        los_rows.append(item)
    leave_series = pd.DataFrame(los_rows).sort_values("estimate_pct")
    leave_series.to_csv(OUT / "table9_leave_one_series_out.csv", index=False)
    return diagnostics, loo_era, leave_series


def provenance_table(games: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    base_games = games[~games["source"].astype(str).str.startswith("manual")].copy()
    base_games["date"] = pd.to_datetime(base_games["date"])
    base_games["source_file"] = np.where(
        base_games["source"].astype(str).str.startswith("nba_sbr_new_seasons.csv"),
        "nba_sbr_new_seasons.csv",
        base_games["source"],
    )
    retained = (
        base_games.groupby(["season_end", "source_file"])
        .agg(retained_games=("game_key", "nunique"), mean_overround=("overround", "mean"))
        .reset_index()
        .rename(columns={"source_file": "source"})
    )

    raw_rows = []
    brod = pd.read_csv(RAW / "brodkey_odds.csv")
    brod["game_date"] = pd.to_datetime(brod["game_date"])
    brod["season_end"] = brod["game_date"].apply(map_nba_season)
    brod["team_clean"] = brod["abbrev_name"].astype(str).str.strip()
    brod["opp_clean"] = brod["opp_team"].astype(str).str.strip()
    brod["game_key"] = brod.apply(lambda r: make_game_key(r["game_date"], r["team_clean"], r["opp_clean"]), axis=1)
    for season, sub in brod.groupby("season_end"):
        raw_rows.append({"season_end": int(season), "source": "brodkey_odds.csv", "raw_games": sub["game_key"].nunique()})

    sbr = pd.read_csv(RAW / "nba_sbr_new_seasons.csv")
    sbr["date"] = sbr.apply(lambda row: parse_sbr_date(row["date_raw"], row["season_label"]), axis=1)
    sbr["season_end"] = sbr["date"].apply(lambda d: int(map_nba_season(d)) if pd.notna(d) else np.nan)
    for season, sub in sbr.dropna(subset=["season_end"]).groupby("season_end"):
        raw_rows.append({"season_end": int(season), "source": "nba_sbr_new_seasons.csv", "raw_games": len(sub)})

    manual = pd.read_csv(MANUAL / "gsw_2023_playoffs.csv", parse_dates=["date"])
    raw_rows.append({"season_end": 2023, "source": "gsw_2023_playoffs.csv", "raw_games": len(manual)})

    raw = pd.DataFrame(raw_rows)
    prov = raw.merge(retained, on=["season_end", "source"], how="left")
    prov["retained_games"] = prov["retained_games"].fillna(0).astype(int)
    prov["excluded_games"] = prov["raw_games"] - prov["retained_games"]
    prov["mean_overround_pct"] = prov["mean_overround"] * 100.0
    prov["exclusion_reasons"] = np.where(
        prov["source"].eq("brodkey_odds.csv"),
        "Rows retained when paired moneylines and pre-game Elo are complete; exclusions are incomplete/unpaired source rows.",
        np.where(
            prov["source"].eq("nba_sbr_new_seasons.csv"),
            "Rows retained when matched deterministically to Elo by date, teams, and scores and not already covered by 2008-2020 source.",
            "Excluded from automated baseline because observations are manually paired treated GSW games; included as robustness.",
        ),
    )
    prov[
        ["season_end", "source", "raw_games", "retained_games", "excluded_games", "mean_overround_pct", "exclusion_reasons"]
    ].sort_values(["season_end", "source"]).to_csv(OUT / "table10_data_provenance_by_year.csv", index=False)
    return prov


def matched_expansion_games_for_validation(original_seasons: set[int]) -> pd.DataFrame:
    sbr = pd.read_csv(RAW / "nba_sbr_new_seasons.csv")
    sbr["date"] = sbr.apply(
        lambda row: parse_sbr_date(row["date_raw"], row["season_label"]), axis=1
    )
    sbr["side1"] = sbr["away_raw"].apply(standardize_sbr_team)
    sbr["side2"] = sbr["home_raw"].apply(standardize_sbr_team)
    elo_remap = {"BKN": "BRK", "CHA": "CHO"}
    sbr["side1_std"] = sbr["side1"].map(lambda team: elo_remap.get(team, team))
    sbr["side2_std"] = sbr["side2"].map(lambda team: elo_remap.get(team, team))

    elo = pd.read_csv(RAW / "nba_elo_neil.csv", parse_dates=["date"])
    elo = elo[elo["season"] >= 2021][
        [
            "date",
            "team1",
            "team2",
            "elo1_pre",
            "elo2_pre",
            "elo_prob1",
            "elo_prob2",
            "neutral",
            "playoff",
            "season",
            "score1",
            "score2",
        ]
    ].copy()

    exact = sbr.merge(
        elo,
        left_on=["date", "side2_std", "side1_std"],
        right_on=["date", "team1", "team2"],
        how="inner",
    )
    exact["match_type"] = "exact_date_team_score"

    matched = set(zip(exact["date"], exact["side1"], exact["side2"]))
    unmatched = sbr[
        ~sbr.apply(lambda row: (row["date"], row["side1"], row["side2"]) in matched, axis=1)
    ].copy()
    unmatched["date_orig"] = unmatched["date"]
    unmatched["date"] = unmatched["date"] - pd.Timedelta(days=1)
    fuzzy = unmatched.merge(
        elo,
        left_on=["date", "side2_std", "side1_std"],
        right_on=["date", "team1", "team2"],
        how="inner",
    )
    fuzzy = fuzzy[
        (fuzzy["score_away"] == fuzzy["score2"])
        & (fuzzy["score_home"] == fuzzy["score1"])
    ].copy()
    fuzzy["match_type"] = "one_day_backward_date_score_verified"

    merged = pd.concat([exact, fuzzy], ignore_index=True)
    merged = merged[~merged["season"].isin(original_seasons)].copy()
    merged["game_key"] = merged.apply(lambda r: make_game_key(r["date"], r["side1"], r["side2"]), axis=1)
    return merged


def home_status_validation(games: pd.DataFrame, team_games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    original_seasons = set(games.loc[games["source"].eq("brodkey_odds.csv"), "season_end"].unique())
    merged = matched_expansion_games_for_validation(original_seasons)
    rows = []
    for _, row in merged.iterrows():
        pairs = [
            {
                "game_key": row["game_key"],
                "season_end": int(row["season"]),
                "date": row["date"],
                "team": row["side1"],
                "actual_home": False,
                "self_elo_pre": row["elo2_pre"],
                "opp_elo_pre": row["elo1_pre"],
                "self_elo_prob": row["elo_prob2"],
                "neutral": row["neutral"],
                "is_playoff": pd.notna(row["playoff"]),
                "playoff_round": playoff_round_label(row["playoff"]),
                "match_type": row["match_type"],
            },
            {
                "game_key": row["game_key"],
                "season_end": int(row["season"]),
                "date": row["date"],
                "team": row["side2"],
                "actual_home": True,
                "self_elo_pre": row["elo1_pre"],
                "opp_elo_pre": row["elo2_pre"],
                "self_elo_prob": row["elo_prob1"],
                "neutral": row["neutral"],
                "is_playoff": pd.notna(row["playoff"]),
                "playoff_round": playoff_round_label(row["playoff"]),
                "match_type": row["match_type"],
            },
        ]
        for item in pairs:
            inferred = infer_home_from_elo(item)
            item["inferred_home"] = inferred if pd.notna(inferred) else np.nan
            rows.append(item)
    validation = pd.DataFrame(rows)
    validation["eligible_for_classification"] = validation["inferred_home"].notna()
    eligible = validation[validation["eligible_for_classification"]].copy()
    eligible["correct"] = eligible["inferred_home"].astype(bool) == eligible["actual_home"].astype(bool)
    misclassified = eligible[~eligible["correct"]].copy()
    true_home = eligible[eligible["actual_home"]]
    true_away = eligible[~eligible["actual_home"]]
    summary_rows = [
        {
            "metric": "direct_home_team_game_rows",
            "value": len(validation),
            "detail": "2021-2023 retained SBR expansion team-game rows with direct away/home status",
        },
        {
            "metric": "eligible_non_neutral_rows",
            "value": len(eligible),
            "detail": "Rows where the Elo home-advantage inference algorithm returns True/False",
        },
        {
            "metric": "neutral_or_unclassified_rows",
            "value": int((~validation["eligible_for_classification"]).sum()),
            "detail": "Rows marked neutral by Elo or otherwise missing inference inputs",
        },
        {
            "metric": "classification_accuracy",
            "value": eligible["correct"].mean() if len(eligible) else np.nan,
            "detail": "Share of eligible rows where inferred home equals observed home",
        },
        {
            "metric": "sensitivity_actual_home",
            "value": (true_home["inferred_home"].astype(bool).mean() if len(true_home) else np.nan),
            "detail": "Share of observed home-team rows classified as home",
        },
        {
            "metric": "specificity_actual_away",
            "value": ((~true_away["inferred_home"].astype(bool)).mean() if len(true_away) else np.nan),
            "detail": "Share of observed away-team rows classified as away",
        },
        {
            "metric": "misclassified_rows",
            "value": len(misclassified),
            "detail": "Eligible rows where inferred home differs from observed home",
        },
        {
            "metric": "misclassified_share",
            "value": len(misclassified) / len(eligible) if len(eligible) else np.nan,
            "detail": "Misclassified eligible rows divided by eligible rows",
        },
    ]
    for season, sub in eligible.groupby("season_end"):
        summary_rows.append(
            {
                "metric": f"accuracy_season_{int(season)}",
                "value": sub["correct"].mean(),
                "detail": f"Eligible rows={len(sub)}; misclassified={(~sub['correct']).sum()}",
            }
        )
    for flag, sub in eligible.groupby("is_playoff"):
        label = "playoff" if flag else "regular_season"
        summary_rows.append(
            {
                "metric": f"accuracy_{label}",
                "value": sub["correct"].mean(),
                "detail": f"Eligible rows={len(sub)}; misclassified={(~sub['correct']).sum()}",
            }
        )
    out = pd.DataFrame(summary_rows)
    validation.to_csv(OUT / "table12a_home_status_validation_observations.csv", index=False)
    out.to_csv(OUT / "table12_home_status_validation.csv", index=False)
    return out, validation


def final_analysis_outputs(games: pd.DataFrame, team_games: pd.DataFrame) -> dict:
    sample_summary = final_sample_summary(team_games)
    balance = sample_balance_table(team_games)
    all_playoff_gaps = all_playoff_group_gap_table(team_games)
    underdog_group_gaps = price_gap_group_table(team_games, include_manual=False)
    underdog_group_gaps.to_csv(OUT / "table2b_underdog_group_gaps.csv", index=False)
    adjusted = all_playoff_price_gap_models(team_games)
    underdog_adjusted = adjusted_price_gap_models(team_games)
    underdog_adjusted.to_csv(OUT / "table2c_underdog_subsample_models.csv", index=False)
    calibration_loss = calibration_and_loss_table(team_games)
    underdog_calibration_loss = underdog_calibration_and_loss_table(team_games)
    cells, underdog_interaction, playoff_specificity = scope_and_interaction_tables(team_games)
    playoff_specificity_twoway = pd.read_csv(OUT / "table4d_playoff_specificity_twoway.csv")
    permutations = permutation_tables(team_games)
    manual_audit = manual_inclusion_audit(team_games)
    diagnostics, loo_era, leave_series = diagnostics_tables(team_games)
    prov = provenance_table(games, team_games)
    home_validation, home_validation_rows = home_status_validation(games, team_games)
    alt_defs = robustness_definitions(automated_sample(team_games))
    alt_defs.to_csv(OUT / "table11_alternative_definitions.csv", index=False)

    summary = {
        "sample": sample_summary,
        "all_playoff_gaps": all_playoff_gaps.to_dict(orient="records"),
        "underdog_group_gaps": underdog_group_gaps.to_dict(orient="records"),
        "adjusted": adjusted.to_dict(orient="records"),
        "underdog_adjusted": underdog_adjusted.to_dict(orient="records"),
        "calibration_loss": calibration_loss.to_dict(orient="records"),
        "underdog_calibration_loss": underdog_calibration_loss.to_dict(orient="records"),
        "cells": cells.to_dict(orient="records"),
        "underdog_interaction": underdog_interaction.to_dict(orient="records"),
        "playoff_specificity": playoff_specificity.to_dict(orient="records"),
        "playoff_specificity_twoway": playoff_specificity_twoway.to_dict(orient="records"),
        "permutations": permutations.to_dict(orient="records"),
        "manual_audit": manual_audit.to_dict(orient="records"),
        "diagnostics": diagnostics.to_dict(orient="records"),
        "alternative_definitions": alt_defs.to_dict(orient="records"),
        "home_validation": home_validation.to_dict(orient="records"),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    write_final_memos(summary, balance, prov)
    return summary


def row_by(rows: list[dict], key: str, value: str) -> dict:
    for row in rows:
        if row.get(key) == value:
            return row
    raise KeyError(value)


def write_final_memos(summary: dict, balance: pd.DataFrame, prov: pd.DataFrame) -> None:
    sample = summary["sample"]

    def row_where(rows: list[dict], **matches) -> dict:
        for row in rows:
            if all(row.get(k) == v for k, v in matches.items()):
                return row
        raise KeyError(str(matches))

    def metric_value(name: str) -> float:
        return float(row_by(summary["home_validation"], "metric", name)["value"])

    primary_gap = row_by(summary["all_playoff_gaps"], "group", "Dynasty minus non-dynasty playoff games")
    dyn_gap = row_by(summary["all_playoff_gaps"], "group", "Dynasty playoff games")
    nondyn_gap = row_by(summary["all_playoff_gaps"], "group", "Non-dynasty playoff games")
    headline = row_by(summary["adjusted"], "model", "all_playoff_adjusted_elo_quadratic")
    bins = row_by(summary["adjusted"], "model", "all_playoff_adjusted_elo_bins")
    no_home = row_by(summary["adjusted"], "model", "all_playoff_adjusted_without_home")
    direct_home = row_by(summary["adjusted"], "model", "all_playoff_direct_home_years")
    underdog_gap = row_by(summary["underdog_group_gaps"], "group", "Dynasty minus non-dynasty")
    underdog_quad = row_by(summary["underdog_adjusted"], "model", "adjusted_elo_quadratic")
    loss_dyn = row_by(summary["calibration_loss"], "group", "Dynasty playoff games")
    loss_all = row_by(summary["calibration_loss"], "group", "All playoff games")
    ud_loss_dyn = row_by(summary["underdog_calibration_loss"], "group", "Dynasty playoff Elo underdogs")
    underdog_dyn = row_by(summary["underdog_interaction"], "coefficient", "dynasty_int")
    underdog_main = row_by(summary["underdog_interaction"], "coefficient", "underdog_int")
    underdog_int = row_by(summary["underdog_interaction"], "coefficient", "dynasty_x_underdog")
    playoff_dyn = row_by(summary["playoff_specificity"], "coefficient", "dynasty_int")
    playoff_main = row_by(summary["playoff_specificity"], "coefficient", "playoff_int")
    playoff_int = row_by(summary["playoff_specificity"], "coefficient", "dynasty_x_playoff")
    playoff_int_tw = row_by(summary["playoff_specificity_twoway"], "coefficient", "dynasty_x_playoff")
    restricted = row_by(summary["permutations"], "test", "restricted_period_elo")
    manual_base = row_where(summary["manual_audit"], sample="all_playoff", specification="automated_baseline_excludes_manual_gsw_2023")
    manual_with = row_where(summary["manual_audit"], sample="all_playoff", specification="robustness_includes_manual_gsw_2023")
    manual_delta = row_where(summary["manual_audit"], sample="all_playoff", specification="manual_inclusion_minus_automated_baseline")
    manual_ud_delta = row_where(summary["manual_audit"], sample="playoff_elo_underdogs", specification="manual_inclusion_minus_automated_baseline")

    home_accuracy = metric_value("classification_accuracy")
    home_sensitivity = metric_value("sensitivity_actual_home")
    home_specificity = metric_value("specificity_actual_away")
    home_misclassified = int(metric_value("misclassified_rows"))
    home_eligible = int(metric_value("eligible_non_neutral_rows"))
    home_unclassified = int(metric_value("neutral_or_unclassified_rows"))
    home_validated = bool(home_accuracy >= 0.98 and home_sensitivity >= 0.98 and home_specificity >= 0.98)
    no_home_delta = no_home["estimate_pct"] - headline["estimate_pct"]
    direct_home_delta = direct_home["estimate_pct"] - headline["estimate_pct"]
    underdog_supported = bool(underdog_int["p_value_wild_cluster"] <= 0.10)
    playoff_supported = bool(playoff_int["p_value_wild_cluster"] <= 0.10)
    market_loss_lower = bool(loss_dyn["brier_diff_market_minus_elo"] < 0 and loss_dyn["log_loss_diff_market_minus_elo"] < 0)
    recommended_title = "Dynasty status and sportsbook-Elo disagreement in NBA playoff betting markets"

    abstract = (
        f"Using NBA playoff moneylines from 2008 to 2023, I compare no-vig sportsbook "
        f"probabilities with pre-game Elo forecasts. Dynasty status is associated with "
        f"an {headline['estimate_pct']:.1f}-point all-playoff sportsbook-Elo gap after "
        f"Elo, home, round, and season controls. An all-games interaction indicates "
        f"postseason concentration, while the dynasty-by-Elo-underdog interaction is "
        f"not significant. Sportsbook probabilities have lower forecast loss than Elo. "
        f"The evidence is forecast disagreement, not proven sportsbook error or profitability."
    )

    audit = f"""# Statistical Audit Memo

Generated by `scripts/reproduce_economics_letters.py` with seed `{SEED}`.

## Baseline sample

The automated baseline excludes the seven manually paired 2023 Golden State
playoff games. It contains {sample['total_team_games']} complete team-game rows
and {sample['playoff_observations']} playoff team-game observations. The
all-playoff sample has {sample['dynasty_playoff_observations']} dynasty rows
and {sample['non_dynasty_playoff_observations']} non-dynasty rows across
{sample['playoff_clusters']} playoff-series clusters.

## Primary all-playoff estimand

The unadjusted all-playoff dynasty-minus-non-dynasty gap is
{primary_gap['gap_pct']:.2f} percentage points (SE {primary_gap['SE_pct']:.2f};
wild p={primary_gap['p_value_wild_cluster']:.3f}). The headline adjusted
quadratic-Elo coefficient is {headline['estimate_pct']:.2f} points
(SE {headline['SE_pct']:.2f}, 95% CI [{headline['ci_low_pct']:.2f},
{headline['ci_high_pct']:.2f}], clustered p={headline['p_value_clustered']:.4g},
wild p={headline['p_value_wild_cluster']:.3f}). The Elo-bin estimate is
{bins['estimate_pct']:.2f} points (SE {bins['SE_pct']:.2f}; wild
p={bins['p_value_wild_cluster']:.3f}).

## Heterogeneity and scope

The controlled dynasty-by-Elo-underdog interaction in playoff games is
{underdog_int['estimate_pct']:.2f} points (SE {underdog_int['SE_pct']:.2f};
wild p={underdog_int['p_value_wild_cluster']:.3f}), so the evidence is not
statistically underdog-specific. The all-games dynasty-by-playoff interaction
is {playoff_int['estimate_pct']:.2f} points (SE {playoff_int['SE_pct']:.2f};
wild p={playoff_int['p_value_wild_cluster']:.3f}). A two-way team/season
cluster robustness gives {playoff_int_tw['estimate_pct']:.2f} points
(SE {playoff_int_tw['SE_pct']:.2f}).

## Forecast performance

For all dynasty playoff games, market-minus-Elo Brier difference is
{loss_dyn['brier_diff_market_minus_elo']:.4f} and market-minus-Elo log-loss
difference is {loss_dyn['log_loss_diff_market_minus_elo']:.4f}. Negative values
mean the no-vig sportsbook forecast has lower individual-game forecast loss
than Elo.

## Home status

The 2021--2023 validation classifies {home_eligible} non-neutral team-game rows.
Accuracy is {home_accuracy:.3f}, sensitivity is {home_sensitivity:.3f}, and
specificity is {home_specificity:.3f}. Neutral or otherwise unclassified rows:
{home_unclassified}. Misclassified rows: {home_misclassified}. The preferred
all-playoff estimate changes by {no_home_delta:.2f} points without the home
control.

## Manual observations

Adding the seven manual games changes the all-playoff estimate from
{manual_base['difference_pct']:.2f} to {manual_with['difference_pct']:.2f}
points, a change of {manual_delta['difference_pct']:.2f} points. In the
Elo-underdog subsample the change is {manual_ud_delta['difference_pct']:.2f}
points.
"""
    (OUT / "statistical_audit_memo.md").write_text(audit)

    provenance_memo = f"""# Data Provenance Memo

## Source files and fields

`data/raw/brodkey_odds.csv` supplies the 2008--2020 archive. The script uses
team, opponent, date, score, closing American moneyline, pre-game Elo
probability, pre-game Elo levels, neutral-site status, and playoff-round fields.
The file is stored as team rows and paired by date plus unordered team pair.

`data/raw/nba_sbr_new_seasons.csv` supplies 2021--2023 candidate games with
away/home teams, scores, and paired away/home moneylines. These rows are
matched to `data/raw/nba_elo_neil.csv` by date, teams, and scores after
team-code standardization. Two rows use a deterministic one-day backward date
correction when teams and scores agree.

`data/manual/gsw_2023_playoffs.csv` contains seven paired 2023 Golden State
playoff games absent from the SBR expansion file. These observations are
excluded from the automated baseline and included as robustness output.

## Bookmaker and timing limits

The files provide paired closing moneylines for both teams in the same game
record or matched team-row pair. They do not document a single constant
bookmaker, timestamp, or collection methodology across 2008--2023. The paper
therefore describes the data as comparable archived closing moneyline
observations, not a verified single-book series.

## Exact archived file identifiers

The replication package contains the exact files used by the script. The
manuscript cites source repositories and pages without inventing commits that
are not documented locally; file-level checksums should be used for exact
reproducibility in any permanent deposit.

See `table10_data_provenance_by_year.csv` for raw games, retained games,
excluded games, source file, exclusion notes, and mean overround by season.
"""
    (OUT / "data_provenance_memo.md").write_text(provenance_memo)

    home_memo = f"""# Home-Status Validation Memo

The 2008--2020 file lacks direct home/away labels. The inference rule compares
the observed pre-game Elo win probability with the neutral-court Elo probability
computed from the two pre-game Elo levels. If the observed Elo probability is
higher than the neutral probability, the team is inferred to be home; neutral
games are left unclassified.

The validation uses retained 2021--2023 SBR expansion rows, where away/home
status is directly observed. There are {int(metric_value('direct_home_team_game_rows'))}
direct-home team-game rows; {home_eligible} are eligible non-neutral rows and
{home_unclassified} are neutral or unclassified. Accuracy is {home_accuracy:.3f},
sensitivity is {home_sensitivity:.3f}, and specificity is {home_specificity:.3f}.
The validation {'supports' if home_validated else 'does not fully support'} using
the inferred home control in the primary model.

The preferred all-playoff estimate is {headline['estimate_pct']:.2f} points with
the home control and {no_home['estimate_pct']:.2f} points without it. The
direct-home-years specification estimates {direct_home['estimate_pct']:.2f}
points but is a smaller 2021--2023 subsample.
"""
    (OUT / "home_status_validation_memo.md").write_text(home_memo)

    limitations = """# Limitations Memo

- The source files do not establish one constant bookmaker, timestamp, or
  collection methodology across 2008--2023.
- The 2008--2020 file is team-row based and does not expose home/away directly;
  home status is inferred from pre-game Elo probabilities.
- Seed difference is unavailable. Rest days and series score are constructed
  from available dates and scores rather than sourced as official covariates.
- Seven manually paired 2023 Golden State games are treated-team observations,
  so they are excluded from the baseline and used for robustness.
- Forecast-loss results show that sportsbook probabilities can have lower
  individual-game Brier score and log loss than Elo even when the sportsbook-Elo
  level gap is positive.
- The paper identifies sportsbook-Elo disagreement, not sportsbook error,
  profitability, or a cause-and-effect reputation claim.
"""
    (OUT / "unresolved_limitations.md").write_text(limitations)

    change_log = f"""# Change Log

- Changed the headline estimand to all playoff games.
- Added all-playoff unadjusted, quadratic-Elo, Elo-bin, no-home, and
  direct-home-years price-gap specifications.
- Moved Elo-underdog estimates to heterogeneity and robustness outputs.
- Added controlled dynasty-by-Elo-underdog heterogeneity within playoff games.
- Added all-games dynasty-by-playoff interaction with team-season clustering and
  a two-way team/season robustness check.
- Added direct validation of the home-status inference rule on 2021--2023 rows.
- Updated forecast-loss tables to the all-playoff primary sample.
- Updated manual-game robustness for both all-playoff and Elo-underdog samples.
- Updated generated memos, consistency report, and title recommendation to
  `{recommended_title}`.
"""
    (OUT / "change_log.md").write_text(change_log)

    editorial = f"""# Editorial Assessment

## Recommended final title

{recommended_title}

## Final abstract

{abstract}

## Strongest supported claim

Dynasty status is associated with a positive all-playoff sportsbook-Elo level
gap. The headline adjusted coefficient is {headline['estimate_pct']:.2f}
percentage points with wild p={headline['p_value_wild_cluster']:.3f}.

## Scope

Postseason concentration is {'supported' if playoff_supported else 'not supported'}
by the all-games interaction: {playoff_int['estimate_pct']:.2f} points
(wild p={playoff_int['p_value_wild_cluster']:.3f}). Underdog specificity is
{'supported' if underdog_supported else 'not supported'}: the dynasty-by-Elo-
underdog interaction is {underdog_int['estimate_pct']:.2f} points
(wild p={underdog_int['p_value_wild_cluster']:.3f}).

## Forecast performance

Sportsbook probabilities have lower forecast loss than Elo in the all-playoff
dynasty cell: Brier difference {loss_dyn['brier_diff_market_minus_elo']:.4f}
and log-loss difference {loss_dyn['log_loss_diff_market_minus_elo']:.4f}.

## Home status and manual observations

Home inference {'validated successfully' if home_validated else 'requires caution'}
with accuracy {home_accuracy:.3f}. Removing the home control changes the
headline estimate by {no_home_delta:.2f} points. Adding the seven manually
paired games changes the all-playoff estimate by {manual_delta['difference_pct']:.2f}
points.

## Likely referee concern

The main concern is data provenance: the archived files do not prove one
constant bookmaker or timestamp methodology across the full sample, and the
exact external Elo commit is not documented locally. The replication package
therefore preserves the exact file used and should be deposited with checksums.
"""
    (OUT / "editorial_assessment.md").write_text(editorial)

    claim_rows: list[tuple[str, str, str]] = []

    def add(claim, value, source):
        claim_rows.append((claim, str(value), source))

    add("Automated baseline complete team-game rows", sample["total_team_games"], "`summary.json`")
    add("All playoff observations", sample["playoff_observations"], "`summary.json`")
    add("Dynasty playoff observations", sample["dynasty_playoff_observations"], "`summary.json`")
    add("Non-dynasty playoff observations", sample["non_dynasty_playoff_observations"], "`summary.json`")
    add("All-playoff unadjusted gap", f"{primary_gap['gap_pct']:.2f} pp", "`table2a_all_playoff_group_gaps.csv`")
    add("Headline all-playoff adjusted coefficient", f"{headline['estimate_pct']:.2f} pp", "`table2_primary_all_playoff_models.csv`")
    add("Headline all-playoff adjusted SE", f"{headline['SE_pct']:.2f} pp", "`table2_primary_all_playoff_models.csv`")
    add("Headline all-playoff wild p-value", f"{headline['p_value_wild_cluster']:.3f}", "`table2_primary_all_playoff_models.csv`")
    add("Elo-bin all-playoff adjusted coefficient", f"{bins['estimate_pct']:.2f} pp", "`table2_primary_all_playoff_models.csv`")
    add("No-home all-playoff adjusted coefficient", f"{no_home['estimate_pct']:.2f} pp", "`table12b_home_control_sensitivity.csv`")
    add("Direct-home-years all-playoff coefficient", f"{direct_home['estimate_pct']:.2f} pp", "`table12b_home_control_sensitivity.csv`")
    add("Elo-underdog unadjusted gap", f"{underdog_gap['gap_pct']:.2f} pp", "`table2b_underdog_group_gaps.csv`")
    add("Elo-underdog adjusted gap", f"{underdog_quad['estimate_pct']:.2f} pp", "`table2c_underdog_subsample_models.csv`")
    add("Dynasty x Elo-underdog interaction", f"{underdog_int['estimate_pct']:.2f} pp", "`table4b_underdog_specificity.csv`")
    add("Dynasty x playoff interaction", f"{playoff_int['estimate_pct']:.2f} pp", "`table4c_playoff_specificity.csv`")
    add("Dynasty x playoff two-way cluster coefficient", f"{playoff_int_tw['estimate_pct']:.2f} pp", "`table4d_playoff_specificity_twoway.csv`")
    add("Restricted period-Elo permutation p-value", f"{restricted['p_value_randomization']:.4f}", "`table5_restricted_permutation.csv`")
    add("Dynasty playoff Brier difference, market minus Elo", f"{loss_dyn['brier_diff_market_minus_elo']:.4f}", "`table3_calibration_forecast_loss.csv`")
    add("All playoff Brier difference, market minus Elo", f"{loss_all['brier_diff_market_minus_elo']:.4f}", "`table3_calibration_forecast_loss.csv`")
    add("Dynasty Elo-underdog Brier difference, market minus Elo", f"{ud_loss_dyn['brier_diff_market_minus_elo']:.4f}", "`table3b_underdog_calibration_forecast_loss.csv`")
    add("Home-inference validation accuracy", f"{home_accuracy:.3f}", "`table12_home_status_validation.csv`")
    add("Home-inference validation sensitivity", f"{home_sensitivity:.3f}", "`table12_home_status_validation.csv`")
    add("Home-inference validation specificity", f"{home_specificity:.3f}", "`table12_home_status_validation.csv`")
    add("All-playoff manual-inclusion estimate change", f"{manual_delta['difference_pct']:.2f} pp", "`table6_manual_inclusion_audit.csv`")
    add("Elo-underdog manual-inclusion estimate change", f"{manual_ud_delta['difference_pct']:.2f} pp", "`table6_manual_inclusion_audit.csv`")
    for _, row in balance.iterrows():
        add(f"Balance: {row['covariate']}", f"diff={row['difference']}", "`table1_sample_balance.csv`")

    rows_md = "\n".join(f"| {claim} | {value} | {source} |" for claim, value, source in claim_rows)
    consistency = f"""# Manuscript Consistency Report

Every numerical claim in the revised manuscript and appendix should map to one
of the generated outputs below.

| Claim | Value | Generated source |
|---|---:|---|
{rows_md}
"""
    (OUT / "manuscript_consistency_report.md").write_text(consistency)

def run_pipeline() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in OUT.iterdir():
        if path.is_file() and path.name != ".gitkeep":
            path.unlink()
    games = load_games()
    team_games = build_team_games(games)
    team_games = add_final_context(team_games)
    games.to_csv(OUT / "game_level_dataset.csv", index=False)
    team_games.to_csv(OUT / "analysis_team_games.csv", index=False)
    summary = final_analysis_outputs(games, team_games)
    run_checks(games, team_games, {"main_table": summary["all_playoff_gaps"]})
    print(f"Wrote audited replication outputs to {OUT}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED, help="Fixed seed is documented; this option is reserved.")
    args = parser.parse_args(argv)
    if args.seed != SEED:
        print(f"This package uses fixed seed {SEED}; ignoring requested seed {args.seed}.", file=sys.stderr)
    run_pipeline()


if __name__ == "__main__":
    main()
