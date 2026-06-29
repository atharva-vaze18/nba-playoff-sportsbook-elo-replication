# Applied Economics Letters Replication Package

This package reproduces the final manuscript:

`Recent franchise success and sportsbook–model disagreement in NBA playoff betting markets`

## Evidence status

The pre-extension manuscript, code, outputs, and hashes are immutable under
`frozen_baseline/`. After the canonical rule correction, the complete baseline
rerun reproduces every frozen numerical value exactly; see
`outputs/identification_extension/baseline_reproduction_check.json`.

The canonical package immediately before the paired-game dependence correction
is preserved under `frozen_pre_dependence_revision_20260627/`. Its manifest
hashes the analysis dataset, scripts, manuscript, and reported tables. Corrected
clustering changes no coefficient estimate; it changes only covariance estimates.

The canonical rule for season S is:

```text
(at least 2 titles in the prior 7 completed seasons
 OR at least 3 Finals in the prior 7 completed seasons)
AND at least 1 title in the prior 4 completed seasons
```

The published, independently reconstructed, and canonical classification maps
are identical. The eight previously flagged cells came from a superseded
four-year-only interim helper.

## Main folders

- `data/raw/`: preserved baseline odds and Elo files.
- `data/manual/`: Finals history and the preserved published map.
- `data/external/fivethirtyeight/`: inspected official forecast archive and CC BY 4.0 license.
- `data/external/westgate_sbr/`: inspected 2018-19 SBR file and provenance note.
- `frozen_baseline/`: immutable original outputs, manuscript, code, and hashes.
- `outputs/generated/`: exact original baseline reproduction.
- `outputs/final_audit/`: canonical datasets, models, source audits, ledgers, figures, and editorial memo.
- `manuscript/`: final main paper and online appendix in TEX, DOCX, and PDF.

## Final scripts

- `download_public_sources.py`: downloads the exact public Brodkey, Paine, and FiveThirtyEight files and verifies their SHA-256 checksums.
- `08_reconcile_classification.py`: independent rule reconstruction, eight-cell audit, and map comparison.
- `09_build_canonical_dataset.py`: canonical team-game dataset and predetermined prominence measures.
- `10_full_map_rerun.py`: published/strict/canonical full rerun and calibration.
- `11_canonical_event_placebo.py`: event study, holdouts, figure, and future-dynasty placebos.
- `12_prominence_models.py`: binary/continuous comparisons, two-way clustering, holdouts, and cross-validation.
- `13_benchmark_analysis.py`: official FiveThirtyEight matching and frozen rolling benchmark.
- `14_odds_audit_replication.py`: odds-field audit, source evaluation, and Westgate-attributed fixed-book slice.
- `15_player_adjusted_benchmarks.py`: archived CARMELO- and RAPTOR-linked benchmark sensitivities.
- `16_build_final_reports.py`: testing ledger, claim-to-code report, change log, and editorial memo.
- `17_build_submission_materials.py`: synchronized appendix, highlights, title page, blinded manuscript, and cover letter.
- `18_dependence_correction.py`: paired-game audit, game and two-way clustering, and deterministic one-row-per-game models.
- `19_build_dependence_reports.py`: corrected testing ledger, claim map, baseline comparison, change log, and editorial memo.
- `20_common_benchmark_verification.py`: exact benchmark overlap, matching audit, common-sample models, stacked coefficient-difference tests, decomposition, and placebo-inference verification.
- `21_build_external_verification_report.py`: standalone external-verification report, final change log, and claim-to-code ledger.

Scripts `02` through `07` are retained only as an audit trail of the superseded
four-year-only interim analysis. They are not inputs to the final manuscript.

## Run order

Install `requirements.txt`, then run from this folder:

```bash
python scripts/download_public_sources.py
python scripts/reproduce_economics_letters.py
python scripts/01_freeze_baseline.py --verify-current
python scripts/08_reconcile_classification.py
python scripts/09_build_canonical_dataset.py
python scripts/10_full_map_rerun.py
MPLBACKEND=Agg python scripts/11_canonical_event_placebo.py
python scripts/12_prominence_models.py
python scripts/13_benchmark_analysis.py
python scripts/14_odds_audit_replication.py
python scripts/15_player_adjusted_benchmarks.py
python scripts/16_build_final_reports.py
python scripts/17_build_submission_materials.py
python scripts/18_dependence_correction.py
python scripts/19_build_dependence_reports.py
python scripts/20_common_benchmark_verification.py
python scripts/21_build_external_verification_report.py
python -m unittest discover -s scripts/tests -v
```

Fixed seeds are used for bootstrap and permutation routines. The rolling-model
prespecification was saved before estimating its dynasty/prominence gaps.

## Central outputs

- `classification_reconciliation_memo.md`
- `canonical_analysis_team_games.csv`
- `classification_sensitivity_models.csv`
- `canonical_event_study_coefficients.csv`
- `canonical_future_dynasty_placebos.csv`
- `prominence_model_coefficients.csv`
- `benchmark_consistency_table.csv`
- `player_adjusted_benchmark_models.csv`
- `odds_source_and_acquisition_memo.md`
- `westgate_2018_19_replication_models.csv`
- `testing_ledger.csv`
- `claim_to_code_consistency_report.md`
- `final_editorial_memo.md`
- `dependence_audit_memo.md`
- `dependence_cluster_comparison.csv`
- `two_way_team_season_game_results.csv`
- `game_clustered_results.csv`
- `one_row_per_game_analysis_dataset.csv`
- `one_row_per_game_model_results.csv`
- `dependence_statistical_decision_memo.md`
- `outputs/frozen_benchmark_results.csv`
- `outputs/frozen_benchmark_results.json`
- `outputs/common_benchmark_sample.csv`
- `outputs/common_benchmark_match_audit.csv`
- `outputs/common_benchmark_exclusions.csv`
- `outputs/common_benchmark_regressions.csv`
- `outputs/common_benchmark_pairwise_tests.csv`
- `outputs/benchmark_period_decomposition.csv`
- `outputs/future_qualification_placebo_inference.csv`
- `outputs/final_external_verification_report.md`

## Interpretation boundary

The package supports structured forecast disagreement associated with recent
franchise prominence. The sign is stable across forecast families. Exact
common-sample estimates converge relative to the full-period range, showing that
calendar coverage explains much of the apparent variation; one of three paired
benchmark contrasts is borderline under wild-cluster inference. The evidence
does not establish sportsbook error, a causal reputation effect, bettor
sentiment, market inefficiency, or a profitable betting strategy.

Panel models use analytic two-way team-season/game clustered covariance as the
preferred dependence correction. One-way team-season and game clustering and
their wild bootstraps are sensitivities; the package does not claim a valid
multiway wild bootstrap. The continuous recent-success index was developed
during the extension and is labeled exploratory.
