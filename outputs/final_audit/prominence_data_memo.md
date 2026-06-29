# Predetermined Prominence Data Memo

All prominence measures use seasons completed before the season being priced.
Championship and Finals counts come from `nba_finals_history.csv`. Regular-season
win percentages, playoff appearances, and prior playoff depth come from the
preserved `nba_elo_neil.csv`; no current-season outcomes enter a season-level
measure. Franchise aliases preserve relocation continuity for New Jersey/
Brooklyn, Seattle/Oklahoma City, Vancouver/Memphis, and the original Charlotte/
New Orleans franchise.

The primary continuous index is the equally weighted mean of standardized
seven-year championships, seven-year Finals appearances, rolling three-season
regular-season win percentage, prior-season playoff depth, and consecutive
playoff appearances, standardized again across franchise-season units. Its
components and weights were fixed before estimating gap regressions. It is a
descriptive prominence index, not a structural latent-variable estimate.

Conference Finals appearances and playoff-series wins were not added because
the preserved source does not provide a clean, uniform series identifier across
the full historical window. No superstar measure is constructed in this step.
