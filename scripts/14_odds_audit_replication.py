#!/usr/bin/env python3
"""Audit odds fields and run the defensible 2018-19 Westgate replication."""

from __future__ import annotations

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
SOURCE = ROOT / "data" / "external" / "westgate_sbr" / "nba_odds_2018.csv"

TEAM_MAP = {
    "Atlanta": "ATL", "Boston": "BOS", "Brooklyn": "BKN", "Charlotte": "CHA",
    "Chicago": "CHI", "Cleveland": "CLE", "Dallas": "DAL", "Denver": "DEN",
    "Detroit": "DET", "GoldenState": "GSW", "Golden State": "GSW", "Houston": "HOU",
    "Indiana": "IND", "LAClippers": "LAC", "LA Clippers": "LAC", "LALakers": "LAL",
    "LA Lakers": "LAL", "Memphis": "MEM", "Miami": "MIA", "Milwaukee": "MIL",
    "Minnesota": "MIN", "NewOrleans": "NOP", "New Orleans": "NOP", "NewYork": "NYK",
    "OklahomaCity": "OKC", "Oklahoma City": "OKC", "Orlando": "ORL",
    "Philadelphia": "PHI", "Phoenix": "PHX", "Portland": "POR", "Sacramento": "SAC",
    "SanAntonio": "SAS", "San Antonio": "SAS", "Toronto": "TOR", "Utah": "UTA",
    "Washington": "WSH",
}


def parse_ml(value):
    try: return float(value)
    except (TypeError, ValueError):
        return 100.0 if str(value).strip().lower() in {"pk", "pick", "even"} else np.nan


def implied(ml):
    ml = parse_ml(ml)
    if ml > 0: return 100 / (ml + 100)
    if ml < 0: return abs(ml) / (abs(ml) + 100)
    return .5


def parse_date(value):
    text = str(int(float(value))).zfill(4)
    month, day = int(text[:2]), int(text[2:])
    year = 2018 if month >= 8 else 2019
    return pd.Timestamp(year, month, day)


def direct_team_rows():
    raw = pd.read_csv(SOURCE)
    raw["Rot_num"] = pd.to_numeric(raw.Rot, errors="coerce")
    raw["pair_id"] = ((raw.Rot_num - 1) // 2).astype("Int64")
    records, exclusions = [], []
    for (date_raw, pair_id), group in raw.groupby(["Date", "pair_id"], dropna=False):
        venue_codes = set(group.VH.astype(str))
        if len(group) != 2 or venue_codes not in [{"V", "H"}, {"N"}]:
            exclusions.append({"Date": date_raw, "pair_id": pair_id, "rows": len(group), "reason": "not an intact visitor/home pair"})
            continue
        if venue_codes == {"V", "H"}:
            visitor = group[group.VH == "V"].iloc[0]; home = group[group.VH == "H"].iloc[0]
            visitor_home, home_home = False, True
        else:
            visitor, home = group.iloc[0], group.iloc[1]
            visitor_home = home_home = np.nan
        away, home_team = TEAM_MAP.get(str(visitor.Team).strip()), TEAM_MAP.get(str(home.Team).strip())
        if not away or not home_team:
            exclusions.append({"Date": date_raw, "pair_id": pair_id, "rows": len(group), "reason": "unmapped team name"})
            continue
        ml_away, ml_home = parse_ml(visitor.ML), parse_ml(home.ML)
        if not np.isfinite(ml_away) or not np.isfinite(ml_home):
            exclusions.append({"Date": date_raw, "pair_id": pair_id, "rows": len(group), "reason": "missing moneyline"})
            continue
        p_away, p_home = implied(ml_away), implied(ml_home); total = p_away + p_home
        date = parse_date(date_raw)
        records += [
            {"date": date, "franchise": away, "opponent_franchise": home_team, "direct_ml": ml_away, "direct_opp_ml": ml_home, "direct_market_prob": p_away/total, "direct_overround": total-1, "direct_home": visitor_home},
            {"date": date, "franchise": home_team, "opponent_franchise": away, "direct_ml": ml_home, "direct_opp_ml": ml_away, "direct_market_prob": p_home/total, "direct_overround": total-1, "direct_home": home_home},
        ]
    pd.DataFrame(exclusions).to_csv(OUT / "westgate_pairing_exclusions.csv", index=False)
    return pd.DataFrame(records), raw


def main():
    data = pd.read_csv(OUT / "canonical_analysis_team_games.csv", parse_dates=["date"])
    direct, raw = direct_team_rows()
    sample = data.merge(direct, on=["date", "franchise", "opponent_franchise"], how="inner", validate="one_to_one")
    sample["direct_gap_pct"] = 100 * (sample.direct_market_prob - sample.elo_prob)
    sample["dynasty"] = sample.dynasty_canonical.astype(float)
    sample["playoff"] = sample.is_playoff.astype(float)
    sample["dynasty_x_playoff"] = sample.dynasty * sample.playoff
    sample["prominence"] = sample.recent_success_index.astype(float)
    sample["prominence_x_playoff"] = sample.prominence * sample.playoff
    sample["home"] = sample.is_home.astype(float)
    sample["unknown_home"] = sample.neutral_or_unknown_home.astype(float)
    sample["elo_prob_sq"] = sample.elo_prob ** 2
    sample.to_csv(OUT / "westgate_2018_19_analysis_dataset.csv", index=False)

    rows = []
    playoff = sample[sample.is_playoff]
    specs = [
        ("all_playoff_binary", playoff, ["dynasty", "elo_prob", "elo_prob_sq", "home", "unknown_home"], ["playoff_round"], "dynasty", "series_cluster"),
        ("all_playoff_prominence", playoff, ["prominence", "elo_prob", "elo_prob_sq", "home", "unknown_home"], ["playoff_round"], "prominence", "series_cluster"),
        ("franchise_fe_binary_interaction", sample, ["playoff", "dynasty_x_playoff", "elo_prob", "elo_prob_sq", "home", "unknown_home"], ["franchise"], "dynasty_x_playoff", "franchise"),
        ("franchise_fe_prominence_interaction", sample, ["playoff", "prominence_x_playoff", "elo_prob", "elo_prob_sq", "home", "unknown_home"], ["franchise"], "prominence_x_playoff", "franchise"),
    ]
    for model, frame, numeric, categorical, coefficient, cluster in specs:
        x, names = design_matrix(frame, numeric, categorical)
        result = fit_ols(frame.direct_gap_pct, x, names, frame[cluster])
        row = coefficient_record(result, coefficient, model=model, cluster=cluster, odds_source="Westgate 2018-19 via SBR archive")
        row["p_value_wild_cluster"] = wild_cluster_pvalue(
            result, frame[cluster], coefficient, WILD_BOOTSTRAPS,
            seed_offset=sum(map(ord, model)),
        )
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "westgate_2018_19_replication_models.csv", index=False)

    ml_difference = np.abs(sample.direct_ml - sample.ml)
    probability_difference = np.abs(sample.direct_market_prob - sample.market_prob)
    coverage = pd.DataFrame([{
        "source": "Westgate 2018-19 via SportsBookReviewsOnline archive",
        "season_end": 2019, "raw_rows": len(raw), "intact_paired_games": int(len(direct)/2),
        "matched_team_game_rows": len(sample), "matched_games": sample.game_key.nunique(),
        "playoff_team_game_rows": int(sample.is_playoff.sum()),
        "dynasty_playoff_rows": int((sample.is_playoff & sample.dynasty_canonical).sum()),
        "mean_overround": sample.direct_overround.mean(),
        "max_abs_ml_difference_vs_brodkey": ml_difference.max(),
        "max_abs_no_vig_probability_difference_vs_brodkey": probability_difference.max(),
        "bookmaker_definition": "Westgate attribution documented for 2018-19 by Walsh and Joshi (2024)",
        "both_sides_same_file_pair": True, "opening_moneyline_available": False,
        "closing_moneyline_available": True, "timestamp_available": False,
    }])
    coverage.to_csv(OUT / "westgate_2018_19_coverage.csv", index=False)

    source_audit = pd.DataFrame([
        {"file_or_source": "brodkey_odds.csv", "years": "2009-2020", "moneyline_field": "ML", "opening_or_closing": "closing", "bookmaker": "not identified consistently", "both_sides_paired": True, "timestamp": False, "consensus_or_single_book": "source archive methodology not documented", "usable_for_open_close": False},
        {"file_or_source": "nba_sbr_new_seasons.csv", "years": "2021-2023 partial", "moneyline_field": "ml_away, ml_home", "opening_or_closing": "closing", "bookmaker": "not identified", "both_sides_paired": True, "timestamp": False, "consensus_or_single_book": "not documented", "usable_for_open_close": False},
        {"file_or_source": "gsw_2023_playoffs.csv", "years": "2023", "moneyline_field": "gsw_ml, opponent_ml", "opening_or_closing": "closing/manual pair", "bookmaker": "not identified", "both_sides_paired": True, "timestamp": False, "consensus_or_single_book": "not documented", "usable_for_open_close": False},
        {"file_or_source": "nba_odds_2018.csv", "years": "2018-19", "moneyline_field": "ML", "opening_or_closing": "closing", "bookmaker": "Westgate (published secondary documentation)", "both_sides_paired": True, "timestamp": False, "consensus_or_single_book": "single book for this season", "usable_for_open_close": False},
    ])
    source_audit.to_csv(OUT / "odds_source_field_audit.csv", index=False)

    candidates = pd.DataFrame([
        {"provider": "Local SBR 2018-19 archive / Westgate", "url": "preserved local file; original SBR URL unavailable", "years": "2018-19", "variables": "closing moneyline, spread, total, scores", "bookmaker_coverage": "Westgate for 2018-19 per published documentation", "opening_closing_definition": "ML is closing only; Open/Close are totals/spreads", "access_cost": "none", "license_terms": "not documented in local archive", "actual_files_inspected": True, "usable": True, "concern": "one season; not independent of Brodkey source"},
        {"provider": "Princeton Historical Sports Odds Database", "url": "https://dss.princeton.edu/catalog/resource6741", "years": "NBA 2006-2023", "variables": "NBA spreads and totals, not NBA moneylines", "bookmaker_coverage": "purchased OddsWarehouse data", "opening_closing_definition": "opening/closing spread and total", "access_cost": "institutional/restricted", "license_terms": "institutional access", "actual_files_inspected": False, "usable": False, "concern": "does not list NBA moneylines"},
        {"provider": "The Odds API", "url": "https://the-odds-api.com/sports-odds-data/nba-odds.html", "years": "mid-2020 onward", "variables": "multi-book historical moneyline/spread/total", "bookmaker_coverage": "named bookmakers", "opening_closing_definition": "historical snapshots/closing product", "access_cost": "paid historical plan", "license_terms": "commercial API terms", "actual_files_inspected": False, "usable": False, "concern": "paid access not purchased"},
        {"provider": "BettingIsCool Pinnacle API", "url": "https://api.bettingiscool.com/", "years": "2021 onward", "variables": "Pinnacle opening/closing and full history", "bookmaker_coverage": "Pinnacle", "opening_closing_definition": "documented opening/closing", "access_cost": "commercial", "license_terms": "commercial API terms", "actual_files_inspected": False, "usable": False, "concern": "paid access not purchased"},
        {"provider": "Scottfree NBA historical odds", "url": "https://shop.scottfreellc.com/shop/p/nba-historical-odds-data", "years": "not fully specified on public page", "variables": "closing moneyline; openings where available", "bookmaker_coverage": "not established from public page", "opening_closing_definition": "product description only", "access_cost": "$89 listed", "license_terms": "commercial purchase", "actual_files_inspected": False, "usable": False, "concern": "paid; provenance/bookmaker detail not verified"},
    ])
    candidates.to_csv(OUT / "external_odds_source_evaluation.csv", index=False)

    memo = """# Odds Source and Acquisition Memo

The current files contain paired closing moneylines but no timestamps and no
consistent bookmaker identifier across 2009-2023. The `Open` and `Close` columns
in the raw annual SBR files are totals and point spreads: within each visitor/
home pair one row carries a game total near 200 while the other carries a spread
near zero. They are not opening and closing moneylines. Public betting shares,
ticket counts, money percentages, and line-movement fields are absent.

The 2018-19 raw archive is usable as a narrowly defined Westgate closing-line
replication because published secondary documentation identifies that season's
SBR moneylines as Westgate prices. It is not an independent second source: its
prices match the Brodkey construction and it covers one season. A franchise-FE
main effect is not identified in a single season; only within-franchise
playoff interactions are estimated, with 30 franchise clusters and an explicit
small-cluster warning.

No free, inspectable, named-book historical moneyline source with meaningful
2009-2023 overlap was found. The credible alternatives identified in the source
evaluation table require paid or institutional access, and no purchase or
restricted-access claim was made. Consequently opening-to-closing moneyline and
public-betting-share mechanisms remain untested.
"""
    (OUT / "odds_source_and_acquisition_memo.md").write_text(memo)
    print("Wrote odds audit and Westgate replication")


if __name__ == "__main__":
    main()
