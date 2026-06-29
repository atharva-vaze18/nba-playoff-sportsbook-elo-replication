# Dynasty Transition Construction Memo

The prespecified mechanical rule classifies a franchise in season Y when, in
completed seasons Y-4 through Y-1, it won at least 2 championships or
appeared in at least 3 Finals. The current season and future seasons
are never used. The study-era classification starts in 2008,
matching the scope of the repository's dynasty generator.

The current published analysis instead reads `data/manual/dynasty_map.csv`.
That map does not exactly reproduce the stated trailing-four-season rule. The
extension therefore uses the mechanical classification as its primary treatment
and reports the published map as a labeled sensitivity; it does not alter the
frozen published baseline.

All 12 programmed transition-boundary tests passed. The merged
extension dataset contains 36,104 automated team-game observations;
the fourteen rows arising from the seven manual 2023 games remain excluded.
