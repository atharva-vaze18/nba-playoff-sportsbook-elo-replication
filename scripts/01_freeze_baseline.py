#!/usr/bin/env python3
"""Create an immutable snapshot of the pre-extension manuscript and outputs."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

from identification_utils import BASELINE_OUT, ROOT, sha256, write_json


FREEZE = ROOT / "frozen_baseline"


def baseline_numbers() -> dict:
    primary = pd.read_csv(BASELINE_OUT / "table2_primary_all_playoff_models.csv")
    headline = primary[primary["model"] == "all_playoff_adjusted_elo_quadratic"].iloc[0]
    interaction = pd.read_csv(BASELINE_OUT / "table4c_playoff_specificity.csv")
    interaction = interaction[interaction["coefficient"] == "dynasty_x_playoff"].iloc[0]
    underdog = pd.read_csv(BASELINE_OUT / "table4b_underdog_specificity.csv")
    underdog = underdog[underdog["coefficient"] == "dynasty_x_underdog"].iloc[0]
    losses = pd.read_csv(BASELINE_OUT / "table3_calibration_forecast_loss.csv")
    return {
        "headline_all_playoff_dynasty_coefficient_pct": float(headline["estimate_pct"]),
        "headline_SE_pct": float(headline["SE_pct"]),
        "headline_wild_p": float(headline["p_value_wild_cluster"]),
        "headline_N": int(headline["N"]),
        "headline_clusters": int(headline["clusters"]),
        "dynasty_x_playoff_pct": float(interaction["estimate_pct"]),
        "dynasty_x_playoff_wild_p": float(interaction["p_value_wild_cluster"]),
        "dynasty_x_underdog_pct": float(underdog["estimate_pct"]),
        "dynasty_x_underdog_wild_p": float(underdog["p_value_wild_cluster"]),
        "forecast_loss_rows": losses.to_dict(orient="records"),
    }


def collect_manifest(root: Path) -> list[dict]:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rows.append(
            {
                "relative_path": str(path.relative_to(root)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return rows


def freeze() -> None:
    if FREEZE.exists():
        raise FileExistsError(f"Baseline freeze already exists and will not be overwritten: {FREEZE}")
    (FREEZE / "outputs_generated").mkdir(parents=True)
    for source in sorted(BASELINE_OUT.iterdir()):
        if source.is_file():
            shutil.copy2(source, FREEZE / "outputs_generated" / source.name)
    (FREEZE / "source").mkdir()
    shutil.copy2(ROOT / "scripts" / "reproduce_economics_letters.py", FREEZE / "source")
    for name in ["EconomicsLetters.tex", "EconomicsLetters.docx", "EconomicsLetters.pdf"]:
        shutil.copy2(ROOT / "manuscript" / name, FREEZE / "source")
    for name in ["dynasty_map.csv", "nba_finals_history.csv"]:
        shutil.copy2(ROOT / "data" / "manual" / name, FREEZE / "source")
    write_json(FREEZE / "baseline_numbers.json", baseline_numbers())
    manifest = collect_manifest(FREEZE)
    pd.DataFrame(manifest).to_csv(FREEZE / "sha256_manifest.csv", index=False)
    readme = """# Frozen Baseline

This directory is the pre-extension snapshot created before the within-franchise
analysis. It preserves the complete generated output directory, the baseline
analysis script, the submitted manuscript files, and the two dynasty-history
inputs. `baseline_numbers.json` records the manuscript's principal numerical
claims. `sha256_manifest.csv` records file hashes.

The extension scripts write only to `outputs/identification_extension/` and do
not use this directory as a mutable output location.
"""
    (FREEZE / "README.md").write_text(readme)


def verify() -> None:
    if not FREEZE.exists():
        raise FileNotFoundError("Create the baseline freeze first")
    frozen = json.loads((FREEZE / "baseline_numbers.json").read_text())
    current = baseline_numbers()
    checks = {key: current[key] == frozen[key] for key in frozen}
    output = {
        "all_baseline_values_unchanged": all(checks.values()),
        "checks": checks,
        "frozen": frozen,
        "current": current,
    }
    target = ROOT / "outputs" / "identification_extension" / "baseline_reproduction_check.json"
    write_json(target, output)
    if not output["all_baseline_values_unchanged"]:
        raise AssertionError(f"Baseline reproduction mismatch; see {target}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-current", action="store_true")
    args = parser.parse_args()
    verify() if args.verify_current else freeze()


if __name__ == "__main__":
    main()
