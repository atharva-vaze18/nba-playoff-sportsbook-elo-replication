# NBA Playoff Sportsbook-Elo Replication

Replication materials for:

> Atharva Vaze, "Recent franchise success and sportsbook-model disagreement in
> NBA playoff betting markets."

This repository is the consolidated public location for the Applied Economics
Letters submission. It contains the final manuscript, analysis code, derived
analysis datasets, statistical outputs, audit records, author-created data, and
the CC BY 4.0 FiveThirtyEight forecast files.

## Data access

The exact public source files can be downloaded and checksum-verified with:

```bash
python scripts/download_public_sources.py
```

See [DATA_SOURCES.md](DATA_SOURCES.md) for source URLs, expected filenames,
SHA-256 checksums, licenses, and the access status of every raw input. Raw files
without clear redistribution permission are not copied into this public
repository.

Two archived inputs have no verified public download location: the 2021-2023
SBR expansion file and the inspected 2018-19 SBR/Westgate file. Exact copies are
preserved in the supplementary replication package submitted with the article.
All derived datasets and saved model outputs remain available here.

## Reproduction

After installing `requirements.txt` and obtaining the restricted archived
inputs described in `DATA_SOURCES.md`, follow the run order in
[PACKAGE_README.md](PACKAGE_README.md). Fixed seeds are used for bootstrap and
permutation procedures.

The principal result is descriptive. The repository does not claim sportsbook
error, causality, bettor sentiment, market inefficiency, or profitability.

## Release

The submission release is tagged `ael-submission-2026-06-28`.

