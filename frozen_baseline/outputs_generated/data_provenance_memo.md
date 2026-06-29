# Data Provenance Memo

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
