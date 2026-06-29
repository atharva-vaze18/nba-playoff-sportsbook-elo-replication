# Final External Claim-to-Code Consistency Report

| claim | script | output | manuscript_location |
| --- | --- | --- | --- |
| Exact common sample has 17,070 team rows and 8,535 games | 20_common_benchmark_verification.py | common_benchmark_sample.csv; common_benchmark_match_audit.csv | Main results; Appendix benchmark section |
| Common playoff sample has 1,082 rows, 541 games, and 99 series | 20_common_benchmark_verification.py | common_benchmark_regressions.csv | Main Table 2 |
| Common-sample coefficients are 13.76, 13.13, and 8.25 points | 20_common_benchmark_verification.py | common_benchmark_regressions.csv | Abstract; Main Table 2; conclusion |
| Paine-minus-538 difference is 0.63 points; wild p = .739 | 20_common_benchmark_verification.py | common_benchmark_pairwise_tests.csv | Main results; Appendix Table A5 |
| Paine-minus-rolling difference is 5.51 points; wild p = .049 | 20_common_benchmark_verification.py | common_benchmark_pairwise_tests.csv | Main results; Appendix Table A5 |
| 538-minus-rolling difference is 4.88 points; wild p = .131 | 20_common_benchmark_verification.py | common_benchmark_pairwise_tests.csv | Main results; Appendix Table A5 |
| Much of the original range reflects calendar coverage | 20_common_benchmark_verification.py | benchmark_period_decomposition.csv | Abstract; Main results; conclusion |
| Three-year future gap is 4.07 points; two-way p = .009; Holm wild p = .060 | 20_common_benchmark_verification.py | future_qualification_placebo_inference.csv | Main Table 1; timing text |
| Sportsbook forecast loss is below each common-sample model | 20_common_benchmark_verification.py | common_benchmark_regressions.csv | Main Table 2; results |

Every numerical claim above is generated from the exact common-sample pipeline.
