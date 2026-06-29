# Data Sources and Access

This registry separates source attribution from redistribution permission.
Checksums identify the exact files used in the article.

## Public source files

| Repository | Local file | SHA-256 | License/access |
|---|---|---|---|
| [David Brodkey, `nba_betting`](https://github.com/davidbrodkey/nba_betting) | `data/raw/brodkey_odds.csv` | `e346249509868c47b141cc6b305b31f58dc3ce3fb18fcb10363cea0adb83b547` | Publicly downloadable; no repository license was identified, so the raw file is fetched from its original location rather than redistributed here. |
| [Neil Paine, `NBA-elo`](https://github.com/Neil-Paine-1/NBA-elo) | `data/raw/nba_elo_neil.csv` | `be12a0ffcf49820ec967bfc4e838d477728a345753e4ebcc8e1b455cc98d8bff` | MIT license in the source repository. |
| [FiveThirtyEight, `checking-our-work-data`](https://github.com/fivethirtyeight/checking-our-work-data) | `data/external/fivethirtyeight/checking_our_work_nba_games.csv` | `fb99d5a4870ae761684313b36433926f9f53b0e0d272b922c73aa287da20ab20` | CC BY 4.0; source commit `f6d5b2e1d6da2889345d381c41431f9a4ee208dd`. |
| [FiveThirtyEight, `checking-our-work-data`](https://github.com/fivethirtyeight/checking-our-work-data) | `data/external/fivethirtyeight/checking_our_work_nba_playoffs.csv` | `bdc30fdc749c86156cd349951610ec168ad3db5978965bf32fd909a93b413663` | CC BY 4.0; source commit `f6d5b2e1d6da2889345d381c41431f9a4ee208dd`. |

Run `python scripts/download_public_sources.py` to fetch the exact files and
verify every checksum. Existing valid files are left unchanged.

## Archived inputs without verified public locations

| Local file in the journal supplement | SHA-256 | Status |
|---|---|---|
| `data/raw/nba_sbr_new_seasons.csv` | `d35cbe99540dbfb7e1a242a0bb095cf3cf92308f2d80ffc3476a136315e76a65` | Supplies 2021-2023 candidate games. No verified public source URL, stable bookmaker identity, or redistribution license is documented. |
| `data/external/westgate_sbr/nba_odds_2018.csv` | `00068bc29e0b35c38dc071c50ae9cdf041b476b8ff1878eb3d1cba9d356ae378` | Inspected 2018-19 SBR file used for the narrow Westgate-attribution check. No redistribution license is documented. |

These two files are omitted from the public repository and preserved in the
supplementary package submitted to the journal. The manuscript does not claim
that they form a consistent named-book or timestamped odds series.

## Author-created files

The following files were constructed for this project and are included:

- `data/manual/date_corrections.csv`
- `data/manual/dynasty_map.csv`
- `data/manual/gsw_2023_playoffs.csv`
- `data/manual/nba_finals_history.csv`

Derived analysis datasets, model outputs, provenance audits, and machine-readable
tables are stored under `outputs/`.

