# Benchmark Provenance Memo

The official FiveThirtyEight checking-our-work archive was downloaded from the
project's GitHub repository and preserved with its CC BY 4.0 license. Its NBA
file contains real-time, pre-event game probabilities for 2016-2022. The source
article states that included forecasts were published in advance and are not
backtests. The CSV does not identify a stable model version or whether a given
season's game probability includes player availability, so it is labeled an
**archived FiveThirtyEight composite game forecast**, not a pure Elo or RAPTOR
series.

It matched 17,070 of 17,070 eligible team-game rows
(100.0%) with zero outcome disagreements. The standalone
`nba_elo.csv` URL documented by FiveThirtyEight was unavailable during this
audit; the package therefore does not claim a new independent copy of that file.

The rolling logistic model follows the frozen prespecification in
`rolling_benchmark_prespecification.md`. It matched every canonical analysis row
and never uses sportsbook prices, dynasty/prominence status, Elo probabilities,
or future outcomes.
