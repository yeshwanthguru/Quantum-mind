# Re-analysis of the Zeno judgements

Produced by `python benchmarks/zeno_reanalysis_benchmark.py`. Real data: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0). Exploratory; see `PLAN.md` for the plan and its amendments. Published numbers and formulas are from the accepted manuscript (https://openaccess.city.ac.uk/id/eprint/13724/).

d = with discount. Lower AIC and log loss are better.

## The published tests at the published parameters (real data)

Published Bayes factors: 3.4e5 and 3.2e3 for the schedules, 8.2e9 and 1.3e9 after each of 12 judgements. Published parameters are rounded.

| exp. | test | prediction | squared error | Bayes factor against eq. 4 |
|---|---|---|---|---|
| 1 | schedules | eq. 3 (published) | 0.0021 | 5e+05 |
| 1 | schedules | full collapse + misreport, all terms | 0.0020 | 5.7e+05 |
| 1 | schedules | square-root POVM, exact (eq. S5) | 0.0159 | 1.1e+03 |
| 1 | schedules | eq. 4 (Bayesian) | 0.1631 | 1 |
| 1 | after each of 12 | eq. 3 (published) | 0.0074 | 1.2e+10 |
| 1 | after each of 12 | full collapse + misreport, all terms | 0.0074 | 1.2e+10 |
| 1 | after each of 12 | square-root POVM, exact (eq. S5) | 0.0118 | 7e+08 |
| 1 | after each of 12 | eq. 4 (Bayesian) | 0.3502 | 1 |
| 2 | schedules | eq. 3 (published) | 0.0025 | 3.5e+03 |
| 2 | schedules | full collapse + misreport, all terms | 0.0026 | 3.4e+03 |
| 2 | schedules | square-root POVM, exact (eq. S5) | 0.0067 | 1.9e+02 |
| 2 | schedules | eq. 4 (Bayesian) | 0.0385 | 1 |
| 2 | after each of 12 | eq. 3 (published) | 0.0061 | 1.9e+09 |
| 2 | after each of 12 | full collapse + misreport, all terms | 0.0062 | 1.9e+09 |
| 2 | after each of 12 | square-root POVM, exact (eq. S5) | 0.0037 | 3.8e+10 |
| 2 | after each of 12 | eq. 4 (Bayesian) | 0.2170 | 1 |

## The original protocol: fit first judgements, predict survival (real data)

Published: exp. 1 alpha 0.091, beta 0.010, eps 0.030, R2 0.996, Bayes factor 3.4e5; exp. 2 alpha 0.114, beta 0.0285, eps 0.011, R2 0.99, Bayes factor 3.2e3. Ratings, exponent 2 and exp. 1 without the point at three pieces, as published.

| exp. | discount exponent | weights | alpha | beta | eps | R2 of the fit | SSE survival, quantum | SSE survival, Bayesian | Bayes factor |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | ratings | 0.0981 | 0.013 | 0.026 | 0.999 | 0.0067 | 0.1366 | 8.3e+03 |
| 1 | 2 | equal | 0.0899 | 0.010 | 0.025 | 0.999 | 0.0070 | 0.1343 | 7.2e+03 |
| 1 | 1 | ratings | 0.1191 | 0.129 | 0.022 | 0.998 | 0.0100 | 0.1230 | 1.8e+03 |
| 1 | 1 | equal | 0.1053 | 0.106 | 0.022 | 0.998 | 0.0056 | 0.1232 | 1e+04 |
| 2 | 2 | ratings | 0.1178 | 0.031 | 0.009 | 0.998 | 0.0041 | 0.0361 | 6.8e+02 |
| 2 | 2 | equal | 0.1070 | 0.028 | 0.008 | 0.998 | 0.0181 | 0.0353 | 7.3 |
| 2 | 1 | ratings | 0.1612 | 0.262 | 0.000 | 0.991 | 0.0090 | 0.0298 | 37 |
| 2 | 1 | equal | 0.1422 | 0.238 | 0.000 | 0.991 | 0.0129 | 0.0297 | 12 |

Every model in the same protocol, by likelihood: parameters from first judgements only, then the answers that follow, up to the first switch. No parameter is fitted to the later answers.

| exp. | model | parameters | log-lik, first judgements | log-lik, later answers (predicted) | SSE of survival | J=1 | J=2 | J=3 | J=4 | J=6 | J=12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | observed |  |  |  |  | 0.520 | 0.577 | 0.603 | 0.643 | 0.662 | 0.578 |
| 1 | Reset chain | 4 | -171.53 | -316.47 | 0.0289 | 0.523 | 0.433 | 0.585 | 0.660 | 0.665 | 0.492 |
| 1 | Markov switching | 3 | -173.46 | -313.85 | 0.0216 | 0.561 | 0.560 | 0.560 | 0.560 | 0.560 | 0.560 |
| 1 | Bayesian switch | 3 | -172.00 | -349.26 | 0.2065 | 0.517 | 0.487 | 0.462 | 0.441 | 0.404 | 0.311 |
| 1 | Qubit, collapse + misreport | 3 | -172.00 | -312.37 | 0.0052 | 0.517 | 0.536 | 0.591 | 0.619 | 0.627 | 0.539 |
| 1 | Qubit, square-root POVM | 3 | -172.00 | -318.72 | 0.0408 | 0.517 | 0.469 | 0.516 | 0.548 | 0.572 | 0.512 |
| 1 | Reset chain, no discount | 3 | -172.41 | -312.33 | 0.0065 | 0.506 | 0.580 | 0.607 | 0.615 | 0.607 | 0.528 |
| 1 | Markov switching, no discount | 2 | -173.45 | -313.81 | 0.0212 | 0.560 | 0.560 | 0.560 | 0.560 | 0.560 | 0.560 |
| 2 | observed |  |  |  |  | 0.656 | 0.517 | 0.557 | 0.621 | 0.654 | 0.699 |
| 2 | Reset chain | 4 | -205.61 | -363.87 | 0.0018 | 0.654 | 0.512 | 0.542 | 0.585 | 0.647 | 0.683 |
| 2 | Markov switching | 3 | -206.40 | -367.92 | 0.0279 | 0.647 | 0.596 | 0.587 | 0.583 | 0.581 | 0.581 |
| 2 | Bayesian switch | 3 | -205.61 | -410.28 | 0.0508 | 0.654 | 0.638 | 0.626 | 0.615 | 0.593 | 0.533 |
| 2 | Qubit, collapse + misreport | 3 | -205.61 | -363.86 | 0.0018 | 0.654 | 0.510 | 0.542 | 0.586 | 0.647 | 0.682 |
| 2 | Qubit, square-root POVM | 3 | -205.61 | -369.08 | 0.0247 | 0.654 | 0.460 | 0.479 | 0.523 | 0.594 | 0.651 |
| 2 | Reset chain, no discount | 3 | -206.75 | -367.69 | 0.0290 | 0.623 | 0.613 | 0.607 | 0.603 | 0.597 | 0.587 |
| 2 | Markov switching, no discount | 2 | -206.81 | -366.58 | 0.0233 | 0.613 | 0.613 | 0.613 | 0.613 | 0.613 | 0.613 |

## Whole sequences, with and without differences between people (real data)

| model | options | k | exp. 1 log-lik | exp. 2 log-lik | exp. 1 AIC | exp. 2 AIC | summed AIC | summed BIC |
|---|---|---|---|---|---|---|---|---|
| Reset chain | plain | 3 | -541.80 | -618.93 | 1089.6 | 1243.9 | 2333.5 | 2358.3 |
| Reset chain | misreport | 4 | -538.66 | -618.45 | 1085.3 | 1244.9 | 2330.2 | 2363.4 |
| Reset chain | pooled, sensitivity | 5 | -538.66 | -618.45 | 1087.3 | 1246.9 | 2334.2 | 2375.7 |
| Reset chain | pooled, both | 6 | -537.36 | -618.45 | 1086.7 | 1248.9 | 2335.6 | 2385.4 |
| Reset chain | plain (d) | 4 | -541.81 | -615.95 | 1091.6 | 1239.9 | 2331.5 | 2364.7 |
| Reset chain | misreport (d) | 5 | -538.67 | -615.27 | 1087.3 | 1240.5 | 2327.9 | 2369.4 |
| Reset chain | pooled, sensitivity (d) | 6 | -538.67 | -615.27 | 1089.3 | 1242.5 | 2331.9 | 2381.7 |
| Reset chain | pooled, both (d) | 7 | -537.38 | -615.27 | 1088.8 | 1244.5 | 2333.3 | 2391.4 |
| Markov switching | plain | 2 | -549.78 | -622.67 | 1103.6 | 1249.3 | 2352.9 | 2369.5 |
| Markov switching | misreport | 3 | -543.84 | -621.44 | 1093.7 | 1248.9 | 2342.6 | 2367.4 |
| Markov switching | pooled, sensitivity | 4 | -543.83 | -621.44 | 1095.7 | 1250.9 | 2346.5 | 2379.7 |
| Markov switching | pooled, both | 5 | -540.76 | -621.44 | 1091.5 | 1252.9 | 2344.4 | 2385.9 |
| Markov switching | plain (d) | 3 | -549.82 | -622.68 | 1105.6 | 1251.4 | 2357.0 | 2381.9 |
| Markov switching | misreport (d) | 4 | -543.88 | -621.45 | 1095.8 | 1250.9 | 2346.6 | 2379.8 |
| Markov switching | pooled, sensitivity (d) | 5 | -543.87 | -621.45 | 1097.7 | 1252.9 | 2350.6 | 2392.1 |
| Markov switching | pooled, both (d) | 6 | -540.80 | -621.45 | 1093.6 | 1254.9 | 2348.5 | 2398.3 |
| Bayesian switch | misreport | 2 | -576.22 | -675.41 | 1156.4 | 1354.8 | 2511.3 | 2527.8 |
| Bayesian switch | pooled, sensitivity | 3 | -554.13 | -646.47 | 1114.3 | 1298.9 | 2413.2 | 2438.1 |
| Bayesian switch | pooled, both | 4 | -546.11 | -636.51 | 1100.2 | 1281.0 | 2381.3 | 2414.4 |
| Bayesian switch | misreport (d) | 3 | -565.32 | -658.10 | 1136.6 | 1322.2 | 2458.9 | 2483.7 |
| Bayesian switch | pooled, sensitivity (d) | 4 | -554.22 | -646.55 | 1116.4 | 1301.1 | 2417.5 | 2450.7 |
| Bayesian switch | pooled, both (d) | 5 | -546.21 | -636.60 | 1102.4 | 1283.2 | 2385.6 | 2427.1 |
| Qubit, collapse + misreport | misreport | 2 | -589.88 | -677.21 | 1183.8 | 1358.4 | 2542.2 | 2558.8 |
| Qubit, collapse + misreport | pooled, sensitivity | 3 | -584.89 | -671.25 | 1175.8 | 1348.5 | 2524.3 | 2549.2 |
| Qubit, collapse + misreport | pooled, both | 4 | -582.71 | -671.25 | 1173.4 | 1350.5 | 2523.9 | 2557.1 |
| Qubit, collapse + misreport | misreport (d) | 3 | -567.09 | -631.12 | 1140.2 | 1268.2 | 2408.4 | 2433.3 |
| Qubit, collapse + misreport | pooled, sensitivity (d) | 4 | -567.09 | -631.12 | 1142.2 | 1270.2 | 2412.4 | 2445.6 |
| Qubit, collapse + misreport | pooled, both (d) | 5 | -563.25 | -631.12 | 1136.5 | 1272.2 | 2408.7 | 2450.2 |
| Qubit, square-root POVM | misreport | 2 | -566.61 | -657.12 | 1137.2 | 1318.2 | 2455.5 | 2472.1 |
| Qubit, square-root POVM | pooled, sensitivity | 3 | -566.61 | -653.15 | 1139.2 | 1312.3 | 2451.5 | 2476.4 |
| Qubit, square-root POVM | pooled, both | 4 | -566.10 | -653.15 | 1140.2 | 1314.3 | 2454.5 | 2487.7 |
| Qubit, square-root POVM | misreport (d) | 3 | -554.41 | -625.01 | 1114.8 | 1256.0 | 2370.8 | 2395.7 |
| Qubit, square-root POVM | pooled, sensitivity (d) | 4 | -554.41 | -625.01 | 1116.8 | 1258.0 | 2374.8 | 2408.0 |
| Qubit, square-root POVM | pooled, both (d) | 5 | -552.76 | -625.01 | 1115.5 | 1260.0 | 2375.5 | 2417.0 |

Variants tried on whole sequences: 16 of the two chains, 12 of the qubits, 6 of the Bayesian switch. The conclusion does not come from picking: the worst chain has summed AIC 2357.0, the best qubit 2370.8.

## Like for like (real data)

All models with discount and misreport, nobody pooled. Outcomes after "whole sequence" contain only what the published formula covers or less. Shape 2 is the small-angle form of a projective qubit, with the same three parameters.

| outcome | model | k | exp. 1 log-lik | exp. 2 log-lik | exp. 1 AIC | exp. 2 AIC | summed AIC | behind the best |
|---|---|---|---|---|---|---|---|---|
| whole sequence | Reset chain | 5 | -538.67 | -615.27 | 1087.3 | 1240.5 | 2327.9 | 0.0 |
| whole sequence | Reset chain, no returns, shape 2 | 3 | -557.37 | -641.48 | 1120.7 | 1289.0 | 2409.7 | 81.8 |
| whole sequence | Reset chain, shape 2 | 4 | -549.61 | -617.50 | 1107.2 | 1243.0 | 2350.2 | 22.3 |
| whole sequence | Markov switching | 4 | -543.88 | -621.45 | 1095.8 | 1250.9 | 2346.6 | 18.8 |
| whole sequence | Qubit, collapse + misreport | 3 | -567.09 | -631.12 | 1140.2 | 1268.2 | 2408.4 | 80.5 |
| whole sequence | Qubit, square-root POVM | 3 | -554.41 | -625.01 | 1114.8 | 1256.0 | 2370.8 | 43.0 |
| first switch | Reset chain | 5 | -483.24 | -569.01 | 976.5 | 1148.0 | 2124.5 | 7.9 |
| first switch | Reset chain, no returns | 4 | -483.29 | -569.01 | 974.6 | 1146.0 | 2120.6 | 4.0 |
| first switch | Reset chain, no returns, shape 2 | 3 | -483.29 | -569.02 | 972.6 | 1144.0 | 2116.6 | 0.0 |
| first switch | Reset chain, shape 2 | 4 | -483.25 | -569.02 | 974.5 | 1146.0 | 2120.5 | 3.9 |
| first switch | Markov switching | 4 | -485.63 | -573.33 | 979.3 | 1154.7 | 2133.9 | 17.3 |
| first switch | Markov switching, no returns | 3 | -485.63 | -573.33 | 977.3 | 1152.7 | 2129.9 | 13.3 |
| first switch | Qubit, collapse + misreport | 3 | -483.30 | -569.00 | 972.6 | 1144.0 | 2116.6 | 0.0 |
| first switch | Qubit, square-root POVM | 3 | -484.23 | -569.75 | 974.5 | 1145.5 | 2120.0 | 3.4 |
| survival | Reset chain | 5 | -284.02 | -340.05 | 578.0 | 690.1 | 1268.1 | 8.0 |
| survival | Reset chain, no returns | 4 | -284.02 | -340.05 | 576.0 | 688.1 | 1264.1 | 4.0 |
| survival | Reset chain, no returns, shape 2 | 3 | -284.03 | -340.05 | 574.1 | 686.1 | 1260.2 | 0.1 |
| survival | Reset chain, shape 2 | 4 | -284.03 | -340.05 | 576.1 | 688.1 | 1264.2 | 4.1 |
| survival | Markov switching | 4 | -285.95 | -343.98 | 579.9 | 696.0 | 1275.9 | 15.8 |
| survival | Markov switching, no returns | 3 | -285.95 | -343.98 | 577.9 | 694.0 | 1271.9 | 11.8 |
| survival | Qubit, collapse + misreport | 3 | -284.04 | -340.04 | 574.1 | 686.1 | 1260.2 | 0.1 |
| survival | Qubit, square-root POVM | 3 | -284.01 | -340.04 | 574.0 | 686.1 | 1260.1 | 0.0 |
| last answer | Reset chain | 5 | -280.14 | -332.15 | 570.3 | 674.3 | 1244.6 | 7.9 |
| last answer | Reset chain, no returns, shape 2 | 3 | -280.15 | -332.20 | 566.3 | 670.4 | 1236.7 | 0.0 |
| last answer | Reset chain, shape 2 | 4 | -280.15 | -332.20 | 568.3 | 672.4 | 1240.7 | 4.0 |
| last answer | Markov switching | 4 | -282.93 | -338.36 | 573.9 | 684.7 | 1258.6 | 21.9 |
| last answer | Qubit, collapse + misreport | 3 | -280.15 | -332.38 | 566.3 | 670.8 | 1237.1 | 0.4 |
| last answer | Qubit, square-root POVM | 3 | -280.34 | -332.23 | 566.7 | 670.5 | 1237.1 | 0.4 |

## Strength of slowing (real data)

Likelihood-ratio tests in the reset chain, 16 fits, p uncorrected. Shape 1: questions do not slow the switch. Shape 2: about the slowing of a projective qubit.

| outcome | exp. | discount | misreport | fitted shape | p, shape 1 | p, shape 2 |
|---|---|---|---|---|---|---|
| whole sequence | 1 | no | no | 1.11 | 0.25 | 1.4e-18 |
| whole sequence | 1 | no | yes | 1.17 | 0.094 | 3.7e-15 |
| whole sequence | 1 | yes | no | 1.11 | 0.24 | 8.8e-08 |
| whole sequence | 1 | yes | yes | 1.17 | 0.091 | 2.9e-06 |
| whole sequence | 2 | no | no | 1.13 | 0.16 | 1.5e-20 |
| whole sequence | 2 | no | yes | 1.15 | 0.12 | 7.5e-19 |
| whole sequence | 2 | yes | no | 1.49 | 0.0049 | 0.018 |
| whole sequence | 2 | yes | yes | 1.53 | 0.003 | 0.034 |
| first switch | 1 | no | no | 1.14 | 0.15 | 6e-17 |
| first switch | 1 | no | yes | 1.46 | 0.039 | 0.044 |
| first switch | 1 | yes | no | 1.15 | 0.14 | 5e-07 |
| first switch | 1 | yes | yes | 1.93 | 0.029 | 0.92 |
| first switch | 2 | no | no | 1.13 | 0.16 | 1.3e-20 |
| first switch | 2 | no | yes | 1.13 | 0.16 | 3.8e-07 |
| first switch | 2 | yes | no | 1.49 | 0.0054 | 0.017 |
| first switch | 2 | yes | yes | 2.11 | 0.0034 | 0.88 |

## Uncertainty of the AIC lead (real data)

Better qubit minus chain; positive favours the chain. People resampled within conditions 100 times, both models refitted.

| outcome | exp. | chain | observed | 95% interval | share of resamples with the chain ahead |
|---|---|---|---|---|---|
| whole sequence | 1 | Reset chain | 27.5 | 11.1 to 54.9 | 100% |
| whole sequence | 1 | Markov switching | 19.1 | -2.6 to 50.2 | 95% |
| whole sequence | 2 | Reset chain | 15.5 | -0.6 to 39.0 | 96% |
| whole sequence | 2 | Markov switching | 5.1 | -17.7 to 32.1 | 65% |
| first switch | 1 | Reset chain | -3.9 | -7.2 to -0.7 | 1% |
| first switch | 1 | Markov switching | -6.7 | -18.9 to -1.4 | 0% |
| first switch | 2 | Reset chain | -4.0 | -6.4 to 1.1 | 7% |
| first switch | 2 | Markov switching | -10.7 | -26.0 to -2.5 | 0% |

## Held-out prediction (real data)

Log loss of a person's whole sequence. All models with discount.

| model | new people, exp. 1 | exp. 2 | all | new experiment, exp. 1 | exp. 2 | all |
|---|---|---|---|---|---|---|
| Reset chain, misreport | 1.2828 | 1.2078 | 1.2416 | 1.2850 | 1.2010 | 1.2389 |
| Reset chain, pooled, both | 1.2821 | 1.2078 | 1.2413 | 1.2850 | 1.2020 | 1.2395 |
| Markov switching, misreport | 1.2934 | 1.2186 | 1.2523 | 1.2872 | 1.2079 | 1.2437 |
| Markov switching, pooled, both | 1.2827 | 1.2186 | 1.2475 | 1.2872 | 1.2097 | 1.2447 |
| Bayesian switch, pooled, both | 1.3031 | 1.2586 | 1.2787 | 1.2898 | 1.2351 | 1.2598 |
| Qubit, collapse + misreport, misreport | 1.3450 | 1.2350 | 1.2846 | 1.3458 | 1.2312 | 1.2829 |
| Qubit, collapse + misreport, pooled, both | 1.3393 | 1.2350 | 1.2820 | 1.3458 | 1.2334 | 1.2841 |
| Qubit, square-root POVM, misreport | 1.3129 | 1.2175 | 1.2606 | 1.3165 | 1.2205 | 1.2638 |
| Qubit, square-root POVM, pooled, both | 1.3161 | 1.2175 | 1.2620 | 1.3165 | 1.2201 | 1.2636 |

| sample | comparison | difference (SE) | p | Holm p |
|---|---|---|---|---|
| new people | Qubit, square-root POVM, pooled, both - Reset chain, pooled, both | +0.0207 (0.0089) | 0.0191 | 0.2101 |
| new people | Qubit, square-root POVM, pooled, both - Markov switching, pooled, both | +0.0145 (0.0111) | 0.1947 | 1.0000 |
| new people | Qubit, collapse + misreport, pooled, both - Reset chain, pooled, both | +0.0407 (0.0084) | 0.0001 | 0.0014 |
| new people | Reset chain, pooled, both - Markov switching, pooled, both | -0.0062 (0.0045) | 0.1774 | 1.0000 |
| new people | Reset chain, pooled, both - Reset chain, misreport | -0.0003 (0.0017) | 0.8736 | 1.0000 |
| new people | Qubit, square-root POVM, pooled, both - Qubit, square-root POVM, misreport | +0.0014 (0.0010) | 0.1408 | 1.0000 |
| new people | Qubit, square-root POVM, pooled, both - Bayesian switch, pooled, both | -0.0167 (0.0163) | 0.3348 | 1.0000 |
| new experiment | Qubit, square-root POVM, pooled, both - Reset chain, pooled, both | +0.0241 (0.0085) | 0.0039 | 0.0468 |
| new experiment | Qubit, square-root POVM, pooled, both - Markov switching, pooled, both | +0.0189 (0.0104) | 0.0691 | 0.6909 |
| new experiment | Qubit, collapse + misreport, pooled, both - Reset chain, pooled, both | +0.0447 (0.0081) | 0.0001 | 0.0014 |
| new experiment | Reset chain, pooled, both - Markov switching, pooled, both | -0.0052 (0.0045) | 0.2445 | 1.0000 |
| new experiment | Reset chain, pooled, both - Reset chain, misreport | +0.0005 (0.0009) | 0.5551 | 1.0000 |
| new experiment | Qubit, square-root POVM, pooled, both - Qubit, square-root POVM, misreport | -0.0002 (0.0012) | 0.8854 | 1.0000 |
| new experiment | Qubit, square-root POVM, pooled, both - Bayesian switch, pooled, both | +0.0038 (0.0136) | 0.7800 | 1.0000 |

### The next answer, which is what a robot would act on

4184 answers of new people. Control: predict the last stated answer again.

| model | log loss | accuracy at 0.5 | decisions unlike the pooled reset chain | mean gap in probability |
|---|---|---|---|---|
| Reset chain, misreport | 0.2789 | 0.9054 | 0.00% | 0.001 |
| Reset chain, pooled, both | 0.2789 | 0.9054 | 0.00% | 0.000 |
| Markov switching, misreport | 0.2813 | 0.9049 | 0.05% | 0.014 |
| Markov switching, pooled, both | 0.2803 | 0.9054 | 0.00% | 0.014 |
| Bayesian switch, pooled, both | 0.2873 | 0.9044 | 0.19% | 0.018 |
| Qubit, collapse + misreport, misreport | 0.2886 | 0.9054 | 0.00% | 0.023 |
| Qubit, collapse + misreport, pooled, both | 0.2880 | 0.9056 | 0.02% | 0.023 |
| Qubit, square-root POVM, misreport | 0.2832 | 0.9030 | 0.29% | 0.019 |
| Qubit, square-root POVM, pooled, both | 0.2835 | 0.9037 | 0.22% | 0.019 |
| repeat the last answer | - | 0.9054 | - | - |

## Robustness (real data)

Summed AIC minus the best of the four models in the row; 0 is the winner. The margin is the better qubit minus the better chain: positive favours the chains.

| outcome | assumptions | Reset chain | Markov switching | Qubit, collapse + misreport | Qubit, square-root POVM | margin | ahead |
|---|---|---|---|---|---|---|---|
| whole sequence | weights ratings, misreport on, everyone | 0.0 | 18.8 | 80.5 | 43.0 | +43.0 | chain (clear) |
| whole sequence | weights ratings, misreport on, comprehension failures out | 0.0 | 17.3 | 78.2 | 41.2 | +41.2 | chain (clear) |
| whole sequence | weights ratings, misreport off, everyone | 0.0 | 25.5 | 96.3 | 96.3 | +96.3 | chain (clear) |
| whole sequence | weights ratings, misreport off, comprehension failures out | 0.0 | 23.8 | 94.3 | 94.3 | +94.3 | chain (clear) |
| whole sequence | weights equal, misreport on, everyone | 0.0 | 18.0 | 72.4 | 33.4 | +33.4 | chain (clear) |
| whole sequence | weights equal, misreport on, comprehension failures out | 0.0 | 16.6 | 70.5 | 32.4 | +32.4 | chain (clear) |
| whole sequence | weights equal, misreport off, everyone | 0.0 | 24.7 | 88.3 | 88.3 | +88.3 | chain (clear) |
| whole sequence | weights equal, misreport off, comprehension failures out | 0.0 | 23.1 | 86.6 | 86.6 | +86.6 | chain (clear) |
| whole sequence | weights fitted, misreport on, everyone | 0.0 | 17.4 | 78.2 | 39.7 | +39.7 | chain (clear) |
| whole sequence | weights fitted, misreport on, comprehension failures out | 0.0 | 15.9 | 76.2 | 38.6 | +38.6 | chain (clear) |
| whole sequence | weights fitted, misreport off, everyone | 0.0 | 23.6 | 95.4 | 95.4 | +95.4 | chain (clear) |
| whole sequence | weights fitted, misreport off, comprehension failures out | 0.0 | 21.9 | 93.3 | 93.3 | +93.3 | chain (clear) |
| whole sequence | no discount | 0.0 | 12.3 | 212.0 | 125.2 | +125.2 | chain (clear) |
| whole sequence | discount not squared | 0.0 | 18.3 | 58.6 | 32.3 | +32.3 | chain (clear) |
| whole sequence | without the 1-judgement group | 0.0 | 16.0 | 59.8 | 34.8 | +34.8 | chain (clear) |
| whole sequence | without the 2-judgement group | 0.0 | 12.2 | 54.2 | 33.7 | +33.7 | chain (clear) |
| whole sequence | without the 3-judgement group | 0.0 | 17.0 | 64.3 | 38.9 | +38.9 | chain (clear) |
| whole sequence | without the 4-judgement group | 0.0 | 17.3 | 68.1 | 41.6 | +41.6 | chain (clear) |
| whole sequence | without the 6-judgement group | 0.0 | 17.4 | 76.1 | 37.5 | +37.5 | chain (clear) |
| whole sequence | without the 12-judgement group | 0.0 | 7.0 | 49.5 | 12.8 | +12.8 | chain (clear) |
| first switch | weights ratings, misreport on, everyone | 7.9 | 17.3 | 0.0 | 3.4 | -7.9 | **qubit** (leaning) |
| first switch | weights ratings, misreport on, comprehension failures out | 7.9 | 16.0 | 0.0 | 3.3 | -7.9 | **qubit** (leaning) |
| first switch | weights ratings, misreport off, everyone | 0.0 | 5.9 | 24.4 | 24.4 | +24.4 | chain (clear) |
| first switch | weights ratings, misreport off, comprehension failures out | 0.0 | 4.4 | 24.9 | 24.9 | +24.9 | chain (clear) |
| first switch | weights equal, misreport on, everyone | 8.7 | 17.6 | 0.7 | 0.0 | -8.7 | **qubit** (leaning) |
| first switch | weights equal, misreport on, comprehension failures out | 8.6 | 16.3 | 0.6 | 0.0 | -8.6 | **qubit** (leaning) |
| first switch | weights equal, misreport off, everyone | 0.0 | 4.7 | 23.8 | 23.8 | +23.8 | chain (clear) |
| first switch | weights equal, misreport off, comprehension failures out | 0.0 | 3.2 | 24.3 | 24.3 | +24.3 | chain (clear) |
| first switch | weights fitted, misreport on, everyone | 7.6 | 15.4 | 0.0 | 3.6 | -7.6 | **qubit** (leaning) |
| first switch | weights fitted, misreport on, comprehension failures out | 7.6 | 13.9 | 0.0 | 3.6 | -7.6 | **qubit** (leaning) |
| first switch | weights fitted, misreport off, everyone | 0.0 | 4.9 | 25.7 | 25.7 | +25.7 | chain (clear) |
| first switch | weights fitted, misreport off, comprehension failures out | 0.0 | 3.4 | 26.3 | 26.3 | +26.3 | chain (clear) |
| first switch | no discount | 0.0 | 2.2 | 29.4 | 17.3 | +17.3 | chain (clear) |
| first switch | chains without returns | 4.0 | 13.3 | 0.0 | 3.4 | -4.0 | **qubit** (leaning) |
| first switch | discount not squared | 7.3 | 16.7 | 0.0 | 3.2 | -7.3 | **qubit** (leaning) |
| first switch | without the 1-judgement group | 7.9 | 14.2 | 0.0 | 3.4 | -7.9 | **qubit** (leaning) |
| first switch | without the 2-judgement group | 7.8 | 13.1 | 0.0 | 0.4 | -7.8 | **qubit** (leaning) |
| first switch | without the 3-judgement group | 8.0 | 15.8 | 0.0 | 2.3 | -8.0 | **qubit** (leaning) |
| first switch | without the 4-judgement group | 7.6 | 15.2 | 0.0 | 4.5 | -7.6 | **qubit** (leaning) |
| first switch | without the 6-judgement group | 7.7 | 15.0 | 0.0 | 3.0 | -7.7 | **qubit** (leaning) |
| first switch | without the 12-judgement group | 7.0 | 14.5 | 0.0 | 2.6 | -7.0 | **qubit** (leaning) |
| survival | weights ratings, misreport on, everyone | 8.0 | 15.8 | 0.1 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights ratings, misreport on, comprehension failures out | 8.0 | 14.5 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights ratings, misreport off, everyone | 0.0 | 4.5 | 25.8 | 25.8 | +25.8 | chain (clear) |
| survival | weights ratings, misreport off, comprehension failures out | 0.0 | 3.0 | 26.5 | 26.5 | +26.5 | chain (clear) |
| survival | weights equal, misreport on, everyone | 8.0 | 15.7 | 0.1 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights equal, misreport on, comprehension failures out | 8.0 | 14.6 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights equal, misreport off, everyone | 0.0 | 4.4 | 23.3 | 23.3 | +23.3 | chain (clear) |
| survival | weights equal, misreport off, comprehension failures out | 0.0 | 2.9 | 24.0 | 24.0 | +24.0 | chain (clear) |
| survival | weights fitted, misreport on, everyone | 8.0 | 15.6 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights fitted, misreport on, comprehension failures out | 8.0 | 14.4 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights fitted, misreport off, everyone | 0.0 | 4.7 | 5.6 | 5.6 | +5.6 | chain (leaning) |
| survival | weights fitted, misreport off, comprehension failures out | 0.0 | 3.1 | 5.3 | 5.3 | +5.3 | chain (leaning) |
| survival | no discount | 0.0 | 1.0 | 28.6 | 13.6 | +13.6 | chain (clear) |
| survival | chains without returns | 4.0 | 11.8 | 0.1 | 0.0 | -4.0 | **qubit** (leaning) |
| survival | discount not squared | 7.4 | 15.1 | 0.1 | 0.0 | -7.4 | **qubit** (leaning) |
| last answer | weights ratings, misreport on, everyone | 7.5 | 21.5 | 0.0 | 0.1 | -7.5 | **qubit** (leaning) |
| last answer | weights ratings, misreport on, comprehension failures out | 7.6 | 19.9 | 0.0 | 0.3 | -7.6 | **qubit** (leaning) |
| last answer | weights ratings, misreport off, everyone | 1.6 | 15.3 | 0.0 | 0.0 | -1.6 | tie |
| last answer | weights ratings, misreport off, comprehension failures out | 1.3 | 13.2 | 0.0 | 0.0 | -1.3 | tie |
| last answer | weights equal, misreport on, everyone | 7.6 | 21.5 | 0.3 | 0.0 | -7.6 | **qubit** (leaning) |
| last answer | weights equal, misreport on, comprehension failures out | 7.4 | 19.7 | 0.0 | 0.0 | -7.4 | **qubit** (leaning) |
| last answer | weights equal, misreport off, everyone | 2.1 | 15.7 | 0.0 | 0.0 | -2.1 | **qubit** (leaning) |
| last answer | weights equal, misreport off, comprehension failures out | 1.8 | 13.8 | 0.0 | 0.0 | -1.8 | tie |
| last answer | weights fitted, misreport on, everyone | 7.9 | 22.0 | 0.0 | 0.4 | -7.9 | **qubit** (leaning) |
| last answer | weights fitted, misreport on, comprehension failures out | 7.9 | 20.2 | 0.0 | 0.5 | -7.9 | **qubit** (leaning) |
| last answer | weights fitted, misreport off, everyone | 3.9 | 17.8 | 0.0 | 0.0 | -3.9 | **qubit** (leaning) |
| last answer | weights fitted, misreport off, comprehension failures out | 3.7 | 15.8 | 0.0 | 0.0 | -3.7 | **qubit** (leaning) |
| last answer | no discount | 4.8 | 15.1 | 19.5 | 0.0 | -4.8 | **qubit** (leaning) |
| last answer | chains without returns | 3.6 | 17.7 | 0.0 | 0.1 | -3.6 | **qubit** (leaning) |
| last answer | discount not squared | 6.9 | 21.1 | 0.9 | 0.0 | -6.9 | **qubit** (leaning) |

Log loss per person on the group that was left out:

| outcome | left out | Reset chain | Markov switching | Qubit, collapse + misreport | Qubit, square-root POVM |
|---|---|---|---|---|---|
| whole sequence | without the 1-judgement group | 0.7286 | 0.6802 | 0.8579 | 0.7981 |
| whole sequence | without the 2-judgement group | 1.0346 | 1.0587 | 1.1228 | 1.0661 |
| whole sequence | without the 3-judgement group | 1.2081 | 1.2147 | 1.2626 | 1.2214 |
| whole sequence | without the 4-judgement group | 1.2070 | 1.2117 | 1.2473 | 1.2101 |
| whole sequence | without the 6-judgement group | 1.4233 | 1.4285 | 1.4374 | 1.4479 |
| whole sequence | without the 12-judgement group | 2.1297 | 2.1286 | 2.1626 | 2.1288 |
| first switch | without the 1-judgement group | 0.6821 | 0.6777 | 0.6714 | 0.6685 |
| first switch | without the 2-judgement group | 1.0085 | 1.0199 | 1.0035 | 1.0127 |
| first switch | without the 3-judgement group | 1.1507 | 1.1560 | 1.1505 | 1.1539 |
| first switch | without the 4-judgement group | 1.1831 | 1.1880 | 1.1812 | 1.1778 |
| first switch | without the 6-judgement group | 1.2625 | 1.2692 | 1.2601 | 1.2612 |
| first switch | without the 12-judgement group | 1.5964 | 1.5493 | 1.5386 | 1.5671 |

## Recovery (simulated)

30 simulated repeats of experiment 2 per row. Winner: lowest AIC among reset chain and square-root qubit, each with and without pooling. Spread 0 is the control in which pooling should not win.

| truth | true spread and response sd | right class | winners |
|---|---|---|---|
| Reset chain | 0.0 | 30 of 30 | Reset chain, misreport: 27; Reset chain, pooled, both: 3 |
| Reset chain | 0.5 | 30 of 30 | Reset chain, misreport: 22; Reset chain, pooled, both: 8 |
| Qubit, square-root POVM | 0.0 | 30 of 30 | Qubit, square-root POVM, misreport: 30 |
| Qubit, square-root POVM | 0.5 | 30 of 30 | Qubit, square-root POVM, pooled, both: 30 |

| truth | true sd | parameter | true | median estimate | 5% to 95% |
|---|---|---|---|---|---|
| Reset chain | 0.0 | rate | 1.071 | 1.074 | 0.769 to 1.628 |
| Reset chain | 0.0 | shape | 1.533 | 1.574 | 1.347 to 2.074 |
| Reset chain | 0.0 | back | 0.031 | 0.022 | 0.001 to 0.048 |
| Reset chain | 0.0 | beta | 0.019 | 0.018 | 0.006 to 0.056 |
| Reset chain | 0.0 | spread | 0.000 | 0.001 | 0.001 to 0.513 |
| Reset chain | 0.0 | response_sd | 0.000 | 0.293 | 0.004 to 3.132 |
| Reset chain | 0.5 | rate | 1.071 | 1.205 | 0.806 to 1.692 |
| Reset chain | 0.5 | shape | 1.533 | 1.592 | 1.277 to 2.074 |
| Reset chain | 0.5 | back | 0.031 | 0.016 | 0.000 to 0.044 |
| Reset chain | 0.5 | beta | 0.019 | 0.021 | 0.009 to 0.051 |
| Reset chain | 0.5 | spread | 0.500 | 0.437 | 0.001 to 0.761 |
| Reset chain | 0.5 | response_sd | 0.500 | 0.296 | 0.003 to 5.000 |
| Qubit, square-root POVM | 0.0 | theta | 1.275 | 1.270 | 1.153 to 1.364 |
| Qubit, square-root POVM | 0.0 | eps | 0.010 | 0.011 | 0.006 to 0.014 |
| Qubit, square-root POVM | 0.0 | beta | 0.025 | 0.025 | 0.018 to 0.035 |
| Qubit, square-root POVM | 0.0 | spread | 0.000 | 0.001 | 0.001 to 0.158 |
| Qubit, square-root POVM | 0.0 | response_sd | 0.000 | 0.002 | 0.001 to 0.773 |
| Qubit, square-root POVM | 0.5 | theta | 1.275 | 1.304 | 1.070 to 1.436 |
| Qubit, square-root POVM | 0.5 | eps | 0.010 | 0.010 | 0.004 to 0.015 |
| Qubit, square-root POVM | 0.5 | beta | 0.025 | 0.026 | 0.014 to 0.039 |
| Qubit, square-root POVM | 0.5 | spread | 0.500 | 0.490 | 0.397 to 0.597 |
| Qubit, square-root POVM | 0.5 | response_sd | 0.500 | 0.007 | 0.001 to 1.235 |
