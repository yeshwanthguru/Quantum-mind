# Re-analysis of the Zeno judgements

Produced by `python benchmarks/zeno_reanalysis_benchmark.py`. Real data: Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0). Exploratory; see `PLAN.md` for the plan and its amendments. Published numbers and formulas are from excerpts, not from the full text.

d = with discount. Lower AIC and log loss are better.

## The original protocol: fit first judgements, predict survival (real data)

Published values, **from excerpts** (search results; the article could not be opened): exp. 1 alpha 0.091, beta 0.10, R2 0.996, Bayes factor 3.4e5; exp. 2 alpha 0.114, beta 0.285, R2 0.99, Bayes factor 3.2e3. Exp. 1 is fitted without the point at three pieces.

| exp. | discount exponent | weights | alpha | beta | eps | R2 of the fit | SSE survival, quantum | SSE survival, Bayesian | Bayes factor |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 | ratings | 0.0217 | 0.015 | 0.027 | 0.999 | 0.0217 | 0.1236 | 1.8e+02 |
| 1 | 2 | equal | 0.0182 | 0.010 | 0.025 | 0.999 | 0.0070 | 0.1194 | 5.1e+03 |
| 1 | 1 | ratings | 0.0272 | 0.151 | 0.023 | 0.999 | 0.0384 | 0.1124 | 25 |
| 1 | 1 | equal | 0.0213 | 0.106 | 0.022 | 0.998 | 0.0056 | 0.1102 | 7.5e+03 |
| 2 | 2 | ratings | 0.0275 | 0.034 | 0.010 | 0.997 | 0.0172 | 0.0381 | 11 |
| 2 | 2 | equal | 0.0226 | 0.028 | 0.008 | 0.998 | 0.0181 | 0.0358 | 7.7 |
| 2 | 1 | ratings | 0.0388 | 0.285 | 0.002 | 0.988 | 0.0617 | 0.0302 | 0.12 |
| 2 | 1 | equal | 0.0300 | 0.238 | 0.000 | 0.991 | 0.0129 | 0.0297 | 12 |

Every model in the same protocol, by likelihood: parameters from first judgements only, then the answers that follow, up to the first switch. No parameter is fitted to the later answers.

| exp. | model | parameters | log-lik, first judgements | log-lik, later answers (predicted) | SSE of survival | J=1 | J=2 | J=3 | J=4 | J=6 | J=12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | observed |  |  |  |  | 0.520 | 0.577 | 0.603 | 0.643 | 0.662 | 0.578 |
| 1 | Reset chain | 4 | -171.49 | -334.82 | 0.1148 | 0.523 | 0.278 | 0.485 | 0.593 | 0.645 | 0.485 |
| 1 | Markov switching | 3 | -173.35 | -316.95 | 0.0336 | 0.547 | 0.544 | 0.542 | 0.541 | 0.538 | 0.530 |
| 1 | Bayesian switch | 3 | -172.06 | -353.31 | 0.2150 | 0.516 | 0.486 | 0.460 | 0.437 | 0.399 | 0.305 |
| 1 | Qubit, collapse + misreport | 3 | -172.06 | -316.63 | 0.0227 | 0.516 | 0.491 | 0.550 | 0.579 | 0.595 | 0.516 |
| 1 | Qubit, square-root POVM | 3 | -172.06 | -327.72 | 0.0906 | 0.516 | 0.419 | 0.466 | 0.499 | 0.531 | 0.485 |
| 1 | Reset chain, no discount | 3 | -172.58 | -315.12 | 0.0186 | 0.505 | 0.560 | 0.580 | 0.584 | 0.574 | 0.498 |
| 1 | Markov switching, no discount | 2 | -173.33 | -316.91 | 0.0333 | 0.546 | 0.544 | 0.543 | 0.541 | 0.538 | 0.530 |
| 2 | observed |  |  |  |  | 0.656 | 0.517 | 0.557 | 0.621 | 0.654 | 0.699 |
| 2 | Reset chain | 4 | -205.64 | -371.20 | 0.0289 | 0.653 | 0.449 | 0.481 | 0.522 | 0.590 | 0.631 |
| 2 | Markov switching | 3 | -206.26 | -371.47 | 0.0444 | 0.647 | 0.567 | 0.553 | 0.548 | 0.544 | 0.543 |
| 2 | Bayesian switch | 3 | -205.64 | -411.88 | 0.0578 | 0.653 | 0.635 | 0.620 | 0.607 | 0.582 | 0.513 |
| 2 | Qubit, collapse + misreport | 3 | -205.64 | -371.32 | 0.0292 | 0.653 | 0.446 | 0.482 | 0.523 | 0.589 | 0.631 |
| 2 | Qubit, square-root POVM | 3 | -205.64 | -385.08 | 0.0974 | 0.653 | 0.389 | 0.408 | 0.447 | 0.522 | 0.591 |
| 2 | Reset chain, no discount | 3 | -206.84 | -371.31 | 0.0487 | 0.623 | 0.598 | 0.583 | 0.573 | 0.557 | 0.530 |
| 2 | Markov switching, no discount | 2 | -207.15 | -369.10 | 0.0372 | 0.603 | 0.598 | 0.593 | 0.589 | 0.581 | 0.557 |

## Whole sequences, with and without differences between people (real data)

| model | options | k | exp. 1 log-lik | exp. 2 log-lik | exp. 1 AIC | exp. 2 AIC | summed AIC | summed BIC |
|---|---|---|---|---|---|---|---|---|
| Reset chain | plain | 3 | -543.30 | -619.79 | 1092.6 | 1245.6 | 2338.2 | 2363.1 |
| Reset chain | misreport | 4 | -540.09 | -619.43 | 1088.2 | 1246.9 | 2335.0 | 2368.2 |
| Reset chain | pooled, sensitivity | 5 | -540.09 | -619.43 | 1090.2 | 1248.9 | 2339.0 | 2380.5 |
| Reset chain | pooled, both | 6 | -538.77 | -619.43 | 1089.5 | 1250.9 | 2340.4 | 2390.2 |
| Reset chain | plain (d) | 4 | -543.32 | -617.59 | 1094.6 | 1243.2 | 2337.8 | 2371.0 |
| Reset chain | misreport (d) | 5 | -540.10 | -617.11 | 1090.2 | 1244.2 | 2334.4 | 2375.9 |
| Reset chain | pooled, sensitivity (d) | 6 | -540.10 | -617.11 | 1092.2 | 1246.2 | 2338.4 | 2388.2 |
| Reset chain | pooled, both (d) | 7 | -538.79 | -617.11 | 1091.6 | 1248.2 | 2339.8 | 2397.9 |
| Markov switching | plain | 2 | -550.54 | -623.08 | 1105.1 | 1250.2 | 2355.2 | 2371.8 |
| Markov switching | misreport | 3 | -544.59 | -622.03 | 1095.2 | 1250.1 | 2345.2 | 2370.1 |
| Markov switching | pooled, sensitivity | 4 | -544.40 | -622.03 | 1096.8 | 1252.1 | 2348.9 | 2382.0 |
| Markov switching | pooled, both | 5 | -541.38 | -622.03 | 1092.8 | 1254.1 | 2346.8 | 2388.3 |
| Markov switching | plain (d) | 3 | -550.58 | -623.08 | 1107.2 | 1252.2 | 2359.3 | 2384.2 |
| Markov switching | misreport (d) | 4 | -544.63 | -622.03 | 1097.3 | 1252.1 | 2349.3 | 2382.5 |
| Markov switching | pooled, sensitivity (d) | 5 | -544.44 | -622.03 | 1098.9 | 1254.1 | 2352.9 | 2394.4 |
| Markov switching | pooled, both (d) | 6 | -541.42 | -622.03 | 1094.8 | 1256.1 | 2350.9 | 2400.7 |
| Bayesian switch | misreport | 2 | -583.76 | -685.05 | 1171.5 | 1374.1 | 2545.6 | 2562.2 |
| Bayesian switch | pooled, sensitivity | 3 | -555.58 | -647.61 | 1117.2 | 1301.2 | 2418.4 | 2443.3 |
| Bayesian switch | pooled, both | 4 | -547.60 | -637.63 | 1103.2 | 1283.3 | 2386.5 | 2419.6 |
| Bayesian switch | misreport (d) | 3 | -569.64 | -662.44 | 1145.3 | 1330.9 | 2476.2 | 2501.0 |
| Bayesian switch | pooled, sensitivity (d) | 4 | -555.67 | -647.69 | 1119.3 | 1303.4 | 2422.7 | 2455.9 |
| Bayesian switch | pooled, both (d) | 5 | -547.69 | -637.72 | 1105.4 | 1285.4 | 2390.8 | 2432.3 |
| Qubit, collapse + misreport | misreport | 2 | -594.62 | -682.15 | 1193.2 | 1368.3 | 2561.5 | 2578.1 |
| Qubit, collapse + misreport | pooled, sensitivity | 3 | -589.72 | -676.55 | 1185.4 | 1359.1 | 2544.5 | 2569.4 |
| Qubit, collapse + misreport | pooled, both | 4 | -587.54 | -676.55 | 1183.1 | 1361.1 | 2544.2 | 2577.4 |
| Qubit, collapse + misreport | misreport (d) | 3 | -572.71 | -637.65 | 1151.4 | 1281.3 | 2432.7 | 2457.6 |
| Qubit, collapse + misreport | pooled, sensitivity (d) | 4 | -572.71 | -637.65 | 1153.4 | 1283.3 | 2436.7 | 2469.9 |
| Qubit, collapse + misreport | pooled, both (d) | 5 | -568.75 | -637.65 | 1147.5 | 1285.3 | 2432.8 | 2474.3 |
| Qubit, square-root POVM | misreport | 2 | -570.34 | -661.77 | 1144.7 | 1327.5 | 2472.2 | 2488.8 |
| Qubit, square-root POVM | pooled, sensitivity | 3 | -570.34 | -657.91 | 1146.7 | 1321.8 | 2468.5 | 2493.4 |
| Qubit, square-root POVM | pooled, both | 4 | -570.00 | -657.91 | 1148.0 | 1323.8 | 2471.8 | 2505.0 |
| Qubit, square-root POVM | misreport (d) | 3 | -558.67 | -631.08 | 1123.3 | 1268.2 | 2391.5 | 2416.4 |
| Qubit, square-root POVM | pooled, sensitivity (d) | 4 | -558.67 | -631.08 | 1125.3 | 1270.2 | 2395.5 | 2428.7 |
| Qubit, square-root POVM | pooled, both (d) | 5 | -557.22 | -631.07 | 1124.4 | 1272.1 | 2396.6 | 2438.1 |

Variants tried on whole sequences: 16 of the two chains, 12 of the qubits, 6 of the Bayesian switch. The conclusion does not come from picking: the worst chain has summed AIC 2359.3, the best qubit 2391.5.

## Like for like (real data)

All models with discount and misreport, nobody pooled. Outcomes after "whole sequence" contain only what the published formula covers or less. Shape 2 is the small-angle form of a projective qubit, with the same three parameters.

| outcome | model | k | exp. 1 log-lik | exp. 2 log-lik | exp. 1 AIC | exp. 2 AIC | summed AIC | behind the best |
|---|---|---|---|---|---|---|---|---|
| whole sequence | Reset chain | 5 | -540.10 | -617.11 | 1090.2 | 1244.2 | 2334.4 | 0.0 |
| whole sequence | Markov switching | 4 | -544.63 | -622.03 | 1097.3 | 1252.1 | 2349.3 | 14.9 |
| whole sequence | Qubit, collapse + misreport | 3 | -572.71 | -637.65 | 1151.4 | 1281.3 | 2432.7 | 98.3 |
| whole sequence | Qubit, square-root POVM | 3 | -558.67 | -631.08 | 1123.3 | 1268.2 | 2391.5 | 57.1 |
| first switch | Reset chain | 5 | -484.71 | -570.86 | 979.4 | 1151.7 | 2131.1 | 7.0 |
| first switch | Reset chain, no returns | 4 | -484.71 | -570.86 | 977.4 | 1149.7 | 2127.1 | 3.0 |
| first switch | Reset chain, no returns, shape 2 | 3 | -484.95 | -571.09 | 975.9 | 1148.2 | 2124.1 | 0.0 |
| first switch | Markov switching | 4 | -486.82 | -573.86 | 981.6 | 1155.7 | 2137.4 | 13.3 |
| first switch | Markov switching, no returns | 3 | -486.82 | -573.86 | 979.6 | 1153.7 | 2133.4 | 9.3 |
| first switch | Qubit, collapse + misreport | 3 | -485.04 | -571.21 | 976.1 | 1148.4 | 2124.5 | 0.4 |
| first switch | Qubit, square-root POVM | 3 | -486.03 | -572.59 | 978.1 | 1151.2 | 2129.3 | 5.2 |
| survival | Reset chain | 5 | -284.03 | -340.03 | 578.1 | 690.1 | 1268.1 | 8.0 |
| survival | Reset chain, no returns | 4 | -284.03 | -340.03 | 576.1 | 688.1 | 1264.1 | 4.0 |
| survival | Reset chain, no returns, shape 2 | 3 | -284.05 | -340.03 | 574.1 | 686.1 | 1260.2 | 0.1 |
| survival | Markov switching | 4 | -285.95 | -344.04 | 579.9 | 696.1 | 1276.0 | 15.9 |
| survival | Markov switching, no returns | 3 | -285.95 | -343.97 | 577.9 | 693.9 | 1271.8 | 11.7 |
| survival | Qubit, collapse + misreport | 3 | -284.06 | -340.04 | 574.1 | 686.1 | 1260.2 | 0.1 |
| survival | Qubit, square-root POVM | 3 | -284.02 | -340.03 | 574.0 | 686.1 | 1260.1 | 0.0 |
| last answer | Reset chain | 5 | -280.13 | -332.10 | 570.3 | 674.2 | 1244.5 | 7.7 |
| last answer | Markov switching | 4 | -282.93 | -338.35 | 573.9 | 684.7 | 1258.6 | 21.8 |
| last answer | Qubit, collapse + misreport | 3 | -280.15 | -332.21 | 566.3 | 670.4 | 1236.7 | 0.0 |
| last answer | Qubit, square-root POVM | 3 | -280.35 | -332.21 | 566.7 | 670.4 | 1237.1 | 0.4 |

## Strength of slowing (real data)

Likelihood-ratio tests in the reset chain, 16 fits, p uncorrected. Shape 1: questions do not slow the switch. Shape 2: about the slowing of a projective qubit.

| outcome | exp. | discount | misreport | fitted shape | p, shape 1 | p, shape 2 |
|---|---|---|---|---|---|---|
| whole sequence | 1 | no | no | 1.09 | 0.37 | 8.8e-20 |
| whole sequence | 1 | no | yes | 1.15 | 0.15 | 3.2e-16 |
| whole sequence | 1 | yes | no | 1.09 | 0.36 | 2.5e-09 |
| whole sequence | 1 | yes | yes | 1.15 | 0.15 | 1.5e-07 |
| whole sequence | 2 | no | no | 1.11 | 0.23 | 1.2e-21 |
| whole sequence | 2 | no | yes | 1.12 | 0.18 | 4.7e-20 |
| whole sequence | 2 | yes | no | 1.39 | 0.016 | 0.0012 |
| whole sequence | 2 | yes | yes | 1.42 | 0.011 | 0.0025 |
| first switch | 1 | no | no | 1.12 | 0.23 | 4.4e-18 |
| first switch | 1 | no | yes | 1.48 | 0.042 | 0.043 |
| first switch | 1 | yes | no | 1.12 | 0.23 | 1.8e-08 |
| first switch | 1 | yes | yes | 1.57 | 0.04 | 0.48 |
| first switch | 2 | no | no | 1.11 | 0.24 | 9.7e-22 |
| first switch | 2 | no | yes | 1.11 | 0.24 | 4.1e-07 |
| first switch | 2 | yes | no | 1.38 | 0.017 | 0.0011 |
| first switch | 2 | yes | yes | 1.65 | 0.014 | 0.49 |

## Uncertainty of the AIC lead (real data)

Better qubit minus chain; positive favours the chain. People resampled within conditions 100 times, both models refitted.

| outcome | exp. | chain | observed | 95% interval | share of resamples with the chain ahead |
|---|---|---|---|---|---|
| whole sequence | 1 | Reset chain | 33.1 | 15.0 to 65.2 | 100% |
| whole sequence | 1 | Markov switching | 26.1 | 2.7 to 59.4 | 98% |
| whole sequence | 2 | Reset chain | 23.9 | 5.7 to 52.1 | 100% |
| whole sequence | 2 | Markov switching | 16.1 | -8.7 to 45.7 | 88% |
| first switch | 1 | Reset chain | -3.3 | -6.3 to 0.5 | 4% |
| first switch | 1 | Markov switching | -5.6 | -18.9 to 0.7 | 5% |
| first switch | 2 | Reset chain | -3.3 | -6.0 to 1.2 | 7% |
| first switch | 2 | Markov switching | -7.3 | -22.4 to 0.7 | 5% |

## Held-out prediction (real data)

Log loss of a person's whole sequence. All models with discount.

| model | new people, exp. 1 | exp. 2 | all | new experiment, exp. 1 | exp. 2 | all |
|---|---|---|---|---|---|---|
| Reset chain, misreport | 1.2862 | 1.2106 | 1.2447 | 1.2876 | 1.2031 | 1.2412 |
| Reset chain, pooled, both | 1.2858 | 1.2106 | 1.2445 | 1.2876 | 1.2040 | 1.2417 |
| Markov switching, misreport | 1.2951 | 1.2193 | 1.2535 | 1.2891 | 1.2090 | 1.2451 |
| Markov switching, pooled, both | 1.2842 | 1.2193 | 1.2486 | 1.2891 | 1.2108 | 1.2461 |
| Bayesian switch, pooled, both | 1.3067 | 1.2583 | 1.2801 | 1.2934 | 1.2372 | 1.2625 |
| Qubit, collapse + misreport, misreport | 1.3582 | 1.2474 | 1.2974 | 1.3596 | 1.2440 | 1.2961 |
| Qubit, collapse + misreport, pooled, both | 1.3523 | 1.2474 | 1.2947 | 1.3596 | 1.2464 | 1.2975 |
| Qubit, square-root POVM, misreport | 1.3228 | 1.2299 | 1.2718 | 1.3266 | 1.2317 | 1.2745 |
| Qubit, square-root POVM, pooled, both | 1.3262 | 1.2394 | 1.2785 | 1.3248 | 1.2312 | 1.2734 |

| sample | comparison | difference (SE) | p | Holm p |
|---|---|---|---|---|
| new people | Qubit, square-root POVM, pooled, both - Reset chain, pooled, both | +0.0340 (0.0094) | 0.0001 | 0.0014 |
| new people | Qubit, square-root POVM, pooled, both - Markov switching, pooled, both | +0.0299 (0.0113) | 0.0069 | 0.0690 |
| new people | Qubit, collapse + misreport, pooled, both - Reset chain, pooled, both | +0.0502 (0.0095) | 0.0001 | 0.0014 |
| new people | Reset chain, pooled, both - Markov switching, pooled, both | -0.0041 (0.0042) | 0.3392 | 1.0000 |
| new people | Reset chain, pooled, both - Reset chain, misreport | -0.0002 (0.0018) | 0.9186 | 1.0000 |
| new people | Qubit, square-root POVM, pooled, both - Qubit, square-root POVM, misreport | +0.0067 (0.0039) | 0.0543 | 0.4344 |
| new people | Qubit, square-root POVM, pooled, both - Bayesian switch, pooled, both | -0.0016 (0.0162) | 0.9257 | 1.0000 |
| new experiment | Qubit, square-root POVM, pooled, both - Reset chain, pooled, both | +0.0317 (0.0092) | 0.0004 | 0.0044 |
| new experiment | Qubit, square-root POVM, pooled, both - Markov switching, pooled, both | +0.0273 (0.0111) | 0.0132 | 0.1188 |
| new experiment | Qubit, collapse + misreport, pooled, both - Reset chain, pooled, both | +0.0557 (0.0093) | 0.0001 | 0.0014 |
| new experiment | Reset chain, pooled, both - Markov switching, pooled, both | -0.0044 (0.0041) | 0.2871 | 1.0000 |
| new experiment | Reset chain, pooled, both - Reset chain, misreport | +0.0005 (0.0009) | 0.5802 | 1.0000 |
| new experiment | Qubit, square-root POVM, pooled, both - Qubit, square-root POVM, misreport | -0.0011 (0.0016) | 0.5055 | 1.0000 |
| new experiment | Qubit, square-root POVM, pooled, both - Bayesian switch, pooled, both | +0.0109 (0.0141) | 0.4466 | 1.0000 |

### The next answer, which is what a robot would act on

4184 answers of new people. Control: predict the last stated answer again.

| model | log loss | accuracy at 0.5 | decisions unlike the pooled reset chain | mean gap in probability |
|---|---|---|---|---|
| Reset chain, misreport | 0.2796 | 0.9054 | 0.00% | 0.001 |
| Reset chain, pooled, both | 0.2796 | 0.9054 | 0.00% | 0.000 |
| Markov switching, misreport | 0.2816 | 0.9049 | 0.05% | 0.012 |
| Markov switching, pooled, both | 0.2805 | 0.9054 | 0.00% | 0.012 |
| Bayesian switch, pooled, both | 0.2876 | 0.9042 | 0.17% | 0.017 |
| Qubit, collapse + misreport, misreport | 0.2915 | 0.9054 | 0.00% | 0.027 |
| Qubit, collapse + misreport, pooled, both | 0.2909 | 0.9054 | 0.05% | 0.027 |
| Qubit, square-root POVM, misreport | 0.2857 | 0.9018 | 0.41% | 0.022 |
| Qubit, square-root POVM, pooled, both | 0.2872 | 0.9030 | 0.29% | 0.022 |
| repeat the last answer | - | 0.9054 | - | - |

## Robustness (real data)

Summed AIC minus the best of the four models in the row; 0 is the winner. The margin is the better qubit minus the better chain: positive favours the chains.

| outcome | assumptions | Reset chain | Markov switching | Qubit, collapse + misreport | Qubit, square-root POVM | margin | ahead |
|---|---|---|---|---|---|---|---|
| whole sequence | weights ratings, misreport on, everyone | 0.0 | 14.9 | 98.3 | 57.1 | +57.1 | chain (clear) |
| whole sequence | weights ratings, misreport on, comprehension failures out | 0.0 | 13.8 | 95.2 | 54.7 | +54.7 | chain (clear) |
| whole sequence | weights ratings, misreport off, everyone | 0.0 | 21.5 | 115.5 | 115.5 | +115.5 | chain (clear) |
| whole sequence | weights ratings, misreport off, comprehension failures out | 0.0 | 20.2 | 112.6 | 112.6 | +112.6 | chain (clear) |
| whole sequence | weights equal, misreport on, everyone | 0.0 | 18.0 | 72.4 | 33.4 | +33.4 | chain (clear) |
| whole sequence | weights equal, misreport on, comprehension failures out | 0.0 | 16.6 | 70.5 | 32.4 | +32.4 | chain (clear) |
| whole sequence | weights equal, misreport off, everyone | 0.0 | 24.7 | 88.3 | 88.3 | +88.3 | chain (clear) |
| whole sequence | weights equal, misreport off, comprehension failures out | 0.0 | 23.1 | 86.6 | 86.6 | +86.6 | chain (clear) |
| whole sequence | weights fitted, misreport on, everyone | 0.0 | 17.5 | 74.0 | 34.8 | +34.8 | chain (clear) |
| whole sequence | weights fitted, misreport on, comprehension failures out | 0.0 | 16.0 | 72.4 | 34.2 | +34.2 | chain (clear) |
| whole sequence | weights fitted, misreport off, everyone | 0.0 | 23.7 | 90.4 | 90.4 | +90.4 | chain (clear) |
| whole sequence | weights fitted, misreport off, comprehension failures out | 0.0 | 22.0 | 88.7 | 88.7 | +88.7 | chain (clear) |
| whole sequence | no discount | 0.0 | 10.2 | 226.5 | 137.2 | +137.2 | chain (clear) |
| whole sequence | discount not squared | 0.0 | 13.2 | 76.4 | 46.4 | +46.4 | chain (clear) |
| whole sequence | without the 1-judgement group | 0.0 | 13.1 | 77.5 | 49.7 | +49.7 | chain (clear) |
| whole sequence | without the 2-judgement group | 0.0 | 9.1 | 64.0 | 43.6 | +43.6 | chain (clear) |
| whole sequence | without the 3-judgement group | 0.0 | 13.5 | 80.4 | 51.7 | +51.7 | chain (clear) |
| whole sequence | without the 4-judgement group | 0.0 | 14.3 | 83.2 | 54.1 | +54.1 | chain (clear) |
| whole sequence | without the 6-judgement group | 0.0 | 14.2 | 91.2 | 48.1 | +48.1 | chain (clear) |
| whole sequence | without the 12-judgement group | 0.0 | 3.4 | 63.4 | 22.4 | +22.4 | chain (clear) |
| first switch | weights ratings, misreport on, everyone | 6.6 | 12.9 | 0.0 | 4.8 | -6.6 | **qubit** (leaning) |
| first switch | weights ratings, misreport on, comprehension failures out | 6.7 | 11.8 | 0.0 | 4.6 | -6.7 | **qubit** (leaning) |
| first switch | weights ratings, misreport off, everyone | 0.0 | 3.1 | 37.3 | 37.3 | +37.3 | chain (clear) |
| first switch | weights ratings, misreport off, comprehension failures out | 0.0 | 2.0 | 37.4 | 37.4 | +37.4 | chain (clear) |
| first switch | weights equal, misreport on, everyone | 8.7 | 17.6 | 0.7 | 0.0 | -8.7 | **qubit** (leaning) |
| first switch | weights equal, misreport on, comprehension failures out | 8.6 | 16.3 | 0.6 | 0.0 | -8.6 | **qubit** (leaning) |
| first switch | weights equal, misreport off, everyone | 0.0 | 4.7 | 23.8 | 23.8 | +23.8 | chain (clear) |
| first switch | weights equal, misreport off, comprehension failures out | 0.0 | 3.2 | 24.3 | 24.3 | +24.3 | chain (clear) |
| first switch | weights fitted, misreport on, everyone | 8.0 | 16.7 | 0.0 | 1.1 | -8.0 | **qubit** (leaning) |
| first switch | weights fitted, misreport on, comprehension failures out | 8.0 | 15.3 | 0.0 | 1.2 | -8.0 | **qubit** (leaning) |
| first switch | weights fitted, misreport off, everyone | 0.0 | 4.8 | 24.5 | 24.5 | +24.5 | chain (clear) |
| first switch | weights fitted, misreport off, comprehension failures out | 0.0 | 3.3 | 25.2 | 25.2 | +25.2 | chain (clear) |
| first switch | no discount | 0.0 | 1.5 | 28.9 | 18.5 | +18.5 | chain (clear) |
| first switch | chains without returns | 2.6 | 8.9 | 0.0 | 4.8 | -2.6 | **qubit** (leaning) |
| first switch | discount not squared | 6.2 | 10.6 | 0.0 | 4.5 | -6.2 | **qubit** (leaning) |
| first switch | without the 1-judgement group | 5.7 | 9.9 | 0.0 | 4.6 | -5.7 | **qubit** (leaning) |
| first switch | without the 2-judgement group | 7.5 | 11.0 | 0.0 | 0.1 | -7.5 | **qubit** (leaning) |
| first switch | without the 3-judgement group | 6.9 | 12.3 | 0.0 | 3.0 | -6.9 | **qubit** (leaning) |
| first switch | without the 4-judgement group | 6.3 | 12.3 | 0.0 | 6.7 | -6.3 | **qubit** (leaning) |
| first switch | without the 6-judgement group | 6.5 | 10.9 | 0.0 | 4.4 | -6.5 | **qubit** (leaning) |
| first switch | without the 12-judgement group | 6.6 | 9.8 | 0.0 | 4.8 | -6.6 | **qubit** (leaning) |
| survival | weights ratings, misreport on, everyone | 8.0 | 15.9 | 0.1 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights ratings, misreport on, comprehension failures out | 8.0 | 14.6 | 0.1 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights ratings, misreport off, everyone | 0.0 | 4.6 | 27.5 | 27.5 | +27.5 | chain (clear) |
| survival | weights ratings, misreport off, comprehension failures out | 0.0 | 3.1 | 28.3 | 28.3 | +28.3 | chain (clear) |
| survival | weights equal, misreport on, everyone | 8.0 | 15.7 | 0.1 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights equal, misreport on, comprehension failures out | 8.0 | 14.6 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights equal, misreport off, everyone | 0.0 | 4.4 | 23.3 | 23.3 | +23.3 | chain (clear) |
| survival | weights equal, misreport off, comprehension failures out | 0.0 | 2.9 | 24.0 | 24.0 | +24.0 | chain (clear) |
| survival | weights fitted, misreport on, everyone | 8.0 | 15.8 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights fitted, misreport on, comprehension failures out | 8.0 | 14.5 | 0.0 | 0.0 | -8.0 | **qubit** (leaning) |
| survival | weights fitted, misreport off, everyone | 0.9 | 5.6 | 0.0 | 0.0 | -0.9 | tie |
| survival | weights fitted, misreport off, comprehension failures out | 3.1 | 6.3 | 0.0 | 0.0 | -3.1 | **qubit** (leaning) |
| survival | no discount | 0.0 | 1.0 | 27.9 | 13.1 | +13.1 | chain (clear) |
| survival | chains without returns | 4.0 | 11.7 | 0.1 | 0.0 | -4.0 | **qubit** (leaning) |
| survival | discount not squared | 7.6 | 15.4 | 0.0 | 0.0 | -7.6 | **qubit** (leaning) |
| last answer | weights ratings, misreport on, everyone | 7.7 | 21.8 | 0.0 | 0.4 | -7.7 | **qubit** (leaning) |
| last answer | weights ratings, misreport on, comprehension failures out | 7.8 | 20.2 | 0.0 | 0.5 | -7.8 | **qubit** (leaning) |
| last answer | weights ratings, misreport off, everyone | 0.8 | 14.7 | 0.0 | 0.0 | -0.8 | tie |
| last answer | weights ratings, misreport off, comprehension failures out | 0.4 | 12.4 | 0.0 | 0.0 | -0.4 | tie |
| last answer | weights equal, misreport on, everyone | 7.6 | 21.5 | 0.3 | 0.0 | -7.6 | **qubit** (leaning) |
| last answer | weights equal, misreport on, comprehension failures out | 7.4 | 19.7 | 0.0 | 0.0 | -7.4 | **qubit** (leaning) |
| last answer | weights equal, misreport off, everyone | 2.1 | 15.7 | 0.0 | 0.0 | -2.1 | **qubit** (leaning) |
| last answer | weights equal, misreport off, comprehension failures out | 1.8 | 13.8 | 0.0 | 0.0 | -1.8 | tie |
| last answer | weights fitted, misreport on, everyone | 7.9 | 22.0 | 0.0 | 0.5 | -7.9 | **qubit** (leaning) |
| last answer | weights fitted, misreport on, comprehension failures out | 7.8 | 20.2 | 0.0 | 0.5 | -7.8 | **qubit** (leaning) |
| last answer | weights fitted, misreport off, everyone | 4.9 | 18.9 | 0.0 | 0.0 | -4.9 | **qubit** (leaning) |
| last answer | weights fitted, misreport off, comprehension failures out | 4.6 | 16.8 | 0.0 | 0.0 | -4.6 | **qubit** (leaning) |
| last answer | no discount | 4.8 | 15.1 | 18.9 | 0.0 | -4.8 | **qubit** (leaning) |
| last answer | chains without returns | 3.8 | 18.0 | 0.0 | 0.4 | -3.8 | **qubit** (leaning) |
| last answer | discount not squared | 7.2 | 21.4 | 0.2 | 0.0 | -7.2 | **qubit** (leaning) |

Log loss per person on the group that was left out:

| outcome | left out | Reset chain | Markov switching | Qubit, collapse + misreport | Qubit, square-root POVM |
|---|---|---|---|---|---|
| whole sequence | without the 1-judgement group | 0.7199 | 0.6799 | 0.8912 | 0.8181 |
| whole sequence | without the 2-judgement group | 1.0408 | 1.0622 | 1.1553 | 1.0855 |
| whole sequence | without the 3-judgement group | 1.2101 | 1.2156 | 1.2684 | 1.2273 |
| whole sequence | without the 4-judgement group | 1.2124 | 1.2144 | 1.2592 | 1.2200 |
| whole sequence | without the 6-judgement group | 1.4270 | 1.4302 | 1.4502 | 1.4658 |
| whole sequence | without the 12-judgement group | 2.1262 | 2.1315 | 2.1752 | 2.1484 |
| first switch | without the 1-judgement group | 0.7353 | 0.6795 | 0.6803 | 0.7082 |
| first switch | without the 2-judgement group | 1.0128 | 1.0228 | 1.0136 | 1.0283 |
| first switch | without the 3-judgement group | 1.1537 | 1.1567 | 1.1543 | 1.1596 |
| first switch | without the 4-judgement group | 1.1902 | 1.1911 | 1.1887 | 1.1830 |
| first switch | without the 6-judgement group | 1.2631 | 1.2702 | 1.2622 | 1.2634 |
| first switch | without the 12-judgement group | 1.5688 | 1.5541 | 1.5524 | 1.5552 |

## Recovery (simulated)

30 simulated repeats of experiment 2 per row. Winner: lowest AIC among reset chain and square-root qubit, each with and without pooling. Spread 0 is the control in which pooling should not win.

| truth | true spread and response sd | right class | winners |
|---|---|---|---|
| Reset chain | 0.0 | 30 of 30 | Reset chain, misreport: 29; Reset chain, pooled, both: 1 |
| Reset chain | 0.5 | 30 of 30 | Reset chain, misreport: 22; Reset chain, pooled, both: 8 |
| Qubit, square-root POVM | 0.0 | 29 of 30 | Reset chain, misreport: 1; Qubit, square-root POVM, misreport: 29 |
| Qubit, square-root POVM | 0.5 | 30 of 30 | Qubit, square-root POVM, pooled, both: 30 |

| truth | true sd | parameter | true | median estimate | 5% to 95% |
|---|---|---|---|---|---|
| Reset chain | 0.0 | rate | 0.949 | 0.957 | 0.682 to 1.369 |
| Reset chain | 0.0 | shape | 1.418 | 1.473 | 1.210 to 1.868 |
| Reset chain | 0.0 | back | 0.032 | 0.023 | 0.000 to 0.044 |
| Reset chain | 0.0 | beta | 0.014 | 0.017 | 0.003 to 0.030 |
| Reset chain | 0.0 | spread | 0.000 | 0.204 | 0.001 to 0.565 |
| Reset chain | 0.0 | response_sd | 0.000 | 0.650 | 0.004 to 3.675 |
| Reset chain | 0.5 | rate | 0.949 | 0.968 | 0.604 to 1.443 |
| Reset chain | 0.5 | shape | 1.418 | 1.413 | 1.149 to 1.835 |
| Reset chain | 0.5 | back | 0.032 | 0.022 | 0.004 to 0.044 |
| Reset chain | 0.5 | beta | 0.014 | 0.015 | 0.004 to 0.033 |
| Reset chain | 0.5 | spread | 0.500 | 0.414 | 0.001 to 0.794 |
| Reset chain | 0.5 | response_sd | 0.500 | 0.031 | 0.003 to 3.380 |
| Qubit, square-root POVM | 0.0 | theta | 1.244 | 1.234 | 1.117 to 1.363 |
| Qubit, square-root POVM | 0.0 | eps | 0.011 | 0.011 | 0.004 to 0.014 |
| Qubit, square-root POVM | 0.0 | beta | 0.022 | 0.022 | 0.015 to 0.030 |
| Qubit, square-root POVM | 0.0 | spread | 0.000 | 0.001 | 0.001 to 0.162 |
| Qubit, square-root POVM | 0.0 | response_sd | 0.000 | 0.002 | 0.001 to 1.134 |
| Qubit, square-root POVM | 0.5 | theta | 1.244 | 1.248 | 1.103 to 1.374 |
| Qubit, square-root POVM | 0.5 | eps | 0.011 | 0.010 | 0.005 to 0.017 |
| Qubit, square-root POVM | 0.5 | beta | 0.022 | 0.021 | 0.014 to 0.034 |
| Qubit, square-root POVM | 0.5 | spread | 0.500 | 0.487 | 0.405 to 0.560 |
| Qubit, square-root POVM | 0.5 | response_sd | 0.500 | 0.007 | 0.002 to 1.180 |
