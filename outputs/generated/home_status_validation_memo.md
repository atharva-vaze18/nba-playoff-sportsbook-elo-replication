# Home-Status Validation Memo

The 2008--2020 file lacks direct home/away labels. The inference rule compares
the observed pre-game Elo win probability with the neutral-court Elo probability
computed from the two pre-game Elo levels. If the observed Elo probability is
higher than the neutral probability, the team is inferred to be home; neutral
games are left unclassified.

The validation uses retained 2021--2023 SBR expansion rows, where away/home
status is directly observed. There are 5450
direct-home team-game rows; 5448 are eligible non-neutral rows and
2 are neutral or unclassified. Accuracy is 1.000,
sensitivity is 1.000, and specificity is 1.000.
The validation supports using
the inferred home control in the primary model.

The preferred all-playoff estimate is 8.65 points with
the home control and 8.90 points without it. The
direct-home-years specification estimates 12.12
points but is a smaller 2021--2023 subsample.
