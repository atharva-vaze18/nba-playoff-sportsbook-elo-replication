# Frozen Baseline

This directory is the pre-extension snapshot created before the within-franchise
analysis. It preserves the complete generated output directory, the baseline
analysis script, the submitted manuscript files, and the two dynasty-history
inputs. `baseline_numbers.json` records the manuscript's principal numerical
claims. `sha256_manifest.csv` records file hashes.

The extension scripts write only to `outputs/identification_extension/` and do
not use this directory as a mutable output location.
