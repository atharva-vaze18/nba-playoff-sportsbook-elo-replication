#!/usr/bin/env python3
"""Run automated integrity checks for the phase-1 identification extension."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from identification_utils import OUT


def main() -> None:
    checks = []

    def add(name, passed, detail):
        checks.append({"check": name, "passed": bool(passed), "detail": str(detail)})

    baseline = json.loads((OUT / "baseline_reproduction_check.json").read_text())
    add("baseline_values_unchanged", baseline["all_baseline_values_unchanged"], "all recorded baseline fields")

    data = pd.read_csv(OUT / "analysis_dataset_with_transitions.csv")
    add("automated_sample_only", len(data) == 36104 and not data["is_manual_added"].astype(bool).any(), f"N={len(data)}")
    add(
        "unique_team_game_rows",
        not data.duplicated(["date", "team", "opponent", "game_key"]).any(),
        "team-date-opponent key",
    )

    classification = pd.read_csv(OUT / "franchise_season_dynasty_classification.csv")
    mechanical = classification[classification["definition"] == "mechanical_4yr_2titles_or_3finals"]
    prior_only = (
        (mechanical["lookback_end"] < mechanical["season_end"])
        & (mechanical["lookback_start"] == mechanical["season_end"] - 4)
    ).all()
    add("prior_season_information_only", prior_only, "Y-4 through Y-1")

    transitions = pd.read_csv(OUT / "dynasty_transition_boundary_tests.csv")
    add("transition_boundaries", transitions["passed"].all(), f"{transitions['passed'].sum()}/{len(transitions)}")

    fixed_effects = pd.read_csv(OUT / "franchise_fe_models.csv")
    fe_columns = ["estimate_pct", "SE_pct", "ci_low_pct", "ci_high_pct", "p_value_cluster_t", "p_value_wild_cluster"]
    add("fe_outputs_finite", np.isfinite(fixed_effects[fe_columns].to_numpy(float)).all(), f"rows={len(fixed_effects)}")
    add(
        "fe_expected_sample_cluster_counts",
        (fixed_effects["N"].eq(36104) & fixed_effects["cluster_count_1"].eq(444)).all(),
        "N=36104, G=444",
    )

    event = pd.read_csv(OUT / "event_study_coefficients.csv")
    event_columns = ["estimate_pct", "SE_pct", "ci_low_pct", "ci_high_pct"]
    add("event_outputs_finite", np.isfinite(event[event_columns].to_numpy(float)).all(), f"rows={len(event)}")

    placebo_data = pd.read_csv(OUT / "future_dynasty_placebo_analysis_dataset.csv")
    post_rows = int((placebo_data["ever_active"].astype(bool) & (placebo_data["event_time_active"] >= 0)).sum())
    add("placebo_excludes_post_qualification", post_rows == 0, f"post rows={post_rows}")

    placebos = pd.read_csv(OUT / "future_dynasty_placebo_models.csv")
    cumulative = placebos[placebos["specification"] == "cumulative_prequalification_horizon"]
    placebo_columns = ["estimate_pct", "SE_pct", "p_value_wild_cluster", "p_value_wild_holm"]
    add(
        "placebo_wild_outputs_finite",
        np.isfinite(cumulative[placebo_columns].to_numpy(float)).all(),
        f"rows={len(cumulative)}",
    )

    figures_ok = (OUT / "figure_event_study.png").stat().st_size > 0 and (OUT / "figure_event_study.pdf").stat().st_size > 0
    add("figure_files_nonempty", figures_ok, "PNG and PDF")

    output = pd.DataFrame(checks)
    output.to_csv(OUT / "phase1_automated_checks.csv", index=False)
    print(output.to_string(index=False))
    if not output["passed"].all():
        raise AssertionError("Phase-1 automated checks failed")


if __name__ == "__main__":
    main()
