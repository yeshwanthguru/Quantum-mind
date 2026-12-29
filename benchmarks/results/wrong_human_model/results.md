# What a robot loses by planning with the wrong human model

Produced by `python benchmarks/wrong_human_model_benchmark.py`; protocol in `paper/protocols/wrong_human_model.md`. Costs are in units of the worst wrong commitment. Practical threshold, fixed in advance: 0.02. 48 cost situations.

## Regret, all situations (simulated people, parameters fitted to real people)

Mean and 5th to 95th percentile over 120 bootstrap samples. Rows: planner. Columns: how people really are.

| planner | qubit | reset chain | Markov | commitment |
|---|---|---|---|---|
| qubit | 0.0030 (0.0001 to 0.0136), no practical loss | 0.0031 (0.0006 to 0.0089), no practical loss | 0.0045 (0.0005 to 0.0130), no practical loss | 0.0057 (0.0026 to 0.0097), no practical loss |
| reset chain | 0.0045 (0.0013 to 0.0126), no practical loss | 0.0017 (0.0000 to 0.0067), no practical loss | 0.0030 (0.0008 to 0.0085), no practical loss | 0.0044 (0.0022 to 0.0079), no practical loss |
| Markov | 0.0042 (0.0007 to 0.0130), no practical loss | 0.0026 (0.0005 to 0.0072), no practical loss | 0.0003 (0.0000 to 0.0009), no practical loss | 0.0029 (0.0010 to 0.0054), no practical loss |
| commitment | 0.0065 (0.0023 to 0.0134), no practical loss | 0.0037 (0.0015 to 0.0068), no practical loss | 0.0027 (0.0009 to 0.0061), no practical loss | 0.0010 (0.0000 to 0.0028), no practical loss |
| qubit, no coherence | 0.0057 (0.0011 to 0.0142), no practical loss | 0.0041 (0.0009 to 0.0104), no practical loss | 0.0026 (0.0001 to 0.0101), no practical loss | 0.0056 (0.0021 to 0.0114), no practical loss |
| chain, no reset | 0.0036 (0.0010 to 0.0086), no practical loss | 0.0014 (0.0001 to 0.0051), no practical loss | 0.0018 (0.0006 to 0.0039), no practical loss | 0.0032 (0.0018 to 0.0052), no practical loss |
| equal average | 0.0031 (0.0007 to 0.0089), no practical loss | 0.0018 (0.0006 to 0.0047), no practical loss | 0.0012 (0.0001 to 0.0044), no practical loss | 0.0018 (0.0005 to 0.0040), no practical loss |
| Akaike average | 0.0044 (0.0012 to 0.0124), no practical loss | 0.0017 (0.0000 to 0.0067), no practical loss | 0.0029 (0.0006 to 0.0086), no practical loss | 0.0043 (0.0021 to 0.0076), no practical loss |
| model-free rule | 0.0589 (0.0312 to 0.0940), practical loss | 0.0413 (0.0257 to 0.0641), practical loss | 0.0378 (0.0246 to 0.0574), practical loss | 0.0380 (0.0251 to 0.0561), practical loss |
| ask once halfway | 0.2110 (0.1906 to 0.2298), practical loss | 0.1415 (0.1186 to 0.1651), practical loss | 0.1276 (0.1183 to 0.1388), practical loss | 0.1317 (0.1116 to 0.1538), practical loss |
| never ask | 0.0803 (0.0401 to 0.1369), practical loss | 0.0839 (0.0483 to 0.1389), practical loss | 0.0811 (0.0558 to 0.1517), practical loss | 0.0857 (0.0616 to 0.1362), practical loss |
| ask once late * | 0.0735 (0.0651 to 0.0841), practical loss | 0.0701 (0.0641 to 0.0791), practical loss | 0.0715 (0.0690 to 0.0750), practical loss | 0.0762 (0.0701 to 0.0834), practical loss |
| best rule in the class * | 0.0210 (0.0141 to 0.0258), unclear | 0.0200 (0.0159 to 0.0240), unclear | 0.0197 (0.0187 to 0.0208), unclear | 0.0171 (0.0159 to 0.0186), no practical loss |

\* Exploratory, added after the first run. The last row knows the person and shows what the class of simple rules can reach.

## Regret, situations where the oracle asks (simulated people)

Mean and 5th to 95th percentile over 120 bootstrap samples. Rows: planner. Columns: how people really are.

| planner | qubit | reset chain | Markov | commitment |
|---|---|---|---|---|
| qubit | 0.0026 (0.0000 to 0.0095), no practical loss | 0.0036 (0.0010 to 0.0115), no practical loss | 0.0045 (0.0006 to 0.0085), no practical loss | 0.0078 (0.0041 to 0.0150), no practical loss |
| reset chain | 0.0047 (0.0022 to 0.0076), no practical loss | 0.0012 (0.0000 to 0.0057), no practical loss | 0.0023 (0.0010 to 0.0043), no practical loss | 0.0065 (0.0038 to 0.0121), no practical loss |
| Markov | 0.0066 (0.0011 to 0.0182), no practical loss | 0.0044 (0.0009 to 0.0116), no practical loss | 0.0002 (0.0000 to 0.0009), no practical loss | 0.0049 (0.0017 to 0.0089), no practical loss |
| commitment | 0.0074 (0.0038 to 0.0149), no practical loss | 0.0050 (0.0022 to 0.0086), no practical loss | 0.0024 (0.0009 to 0.0042), no practical loss | 0.0011 (0.0000 to 0.0030), no practical loss |
| qubit, no coherence | 0.0078 (0.0013 to 0.0176), no practical loss | 0.0060 (0.0016 to 0.0155), no practical loss | 0.0022 (0.0001 to 0.0086), no practical loss | 0.0080 (0.0031 to 0.0183), no practical loss |
| chain, no reset | 0.0043 (0.0018 to 0.0099), no practical loss | 0.0018 (0.0000 to 0.0063), no practical loss | 0.0022 (0.0009 to 0.0041), no practical loss | 0.0054 (0.0034 to 0.0083), no practical loss |
| equal average | 0.0034 (0.0009 to 0.0094), no practical loss | 0.0024 (0.0008 to 0.0068), no practical loss | 0.0006 (0.0000 to 0.0016), no practical loss | 0.0024 (0.0007 to 0.0055), no practical loss |
| Akaike average | 0.0045 (0.0016 to 0.0079), no practical loss | 0.0014 (0.0000 to 0.0059), no practical loss | 0.0021 (0.0006 to 0.0044), no practical loss | 0.0063 (0.0038 to 0.0108), no practical loss |
| model-free rule | 0.0947 (0.0502 to 0.1554), practical loss | 0.0687 (0.0438 to 0.1064), practical loss | 0.0642 (0.0476 to 0.0875), practical loss | 0.0651 (0.0463 to 0.0961), practical loss |
| ask once halfway | 0.1921 (0.1710 to 0.2171), practical loss | 0.1166 (0.0920 to 0.1480), practical loss | 0.1022 (0.0950 to 0.1120), practical loss | 0.1017 (0.0833 to 0.1186), practical loss |
| never ask | 0.1490 (0.0836 to 0.2382), practical loss | 0.1548 (0.1008 to 0.2422), practical loss | 0.1557 (0.1117 to 0.2709), practical loss | 0.1634 (0.1288 to 0.2413), practical loss |
| ask once late * | 0.0052 (0.0011 to 0.0091), no practical loss | 0.0032 (0.0017 to 0.0045), no practical loss | 0.0006 (0.0000 to 0.0017), no practical loss | 0.0072 (0.0044 to 0.0097), no practical loss |
| best rule in the class * | 0.0401 (0.0297 to 0.0477), practical loss | 0.0378 (0.0324 to 0.0443), practical loss | 0.0397 (0.0375 to 0.0420), practical loss | 0.0335 (0.0307 to 0.0362), practical loss |

\* Exploratory, added after the first run. The last row knows the person and shows what the class of simple rules can reach.

## In which situations? (simulated)

Mean regret by error costs and delay cost, averaged over the four question costs; in brackets the right family with estimated parameters.

| people | planner | false yes / false no | delay 0 | delay 0.05 | delay 0.15 | delay 0.4 |
|---|---|---|---|---|---|---|
| qubit | reset chain | 1 / 0.25 | 0.0020 (0.0012) | 0.0027 (0.0026) | 0.0001 (0.0005) | 0.0000 (0.0000) |
| qubit | reset chain | 1 / 1 | 0.0032 (0.0009) | 0.0032 (0.0014) | 0.0073 (0.0050) | 0.0247 (0.0194) |
| qubit | reset chain | 0.25 / 1 | 0.0050 (0.0014) | 0.0047 (0.0017) | 0.0008 (0.0015) | 0.0000 (0.0010) |
| reset chain | qubit | 1 / 0.25 | 0.0011 (0.0002) | 0.0021 (0.0015) | 0.0004 (0.0000) | 0.0000 (0.0000) |
| reset chain | qubit | 1 / 1 | 0.0008 (0.0001) | 0.0014 (0.0001) | 0.0056 (0.0013) | 0.0169 (0.0146) |
| reset chain | qubit | 0.25 / 1 | 0.0031 (0.0008) | 0.0028 (0.0008) | 0.0018 (0.0006) | 0.0015 (0.0000) |
| qubit | Markov | 1 / 0.25 | 0.0021 (0.0012) | 0.0052 (0.0026) | 0.0001 (0.0005) | 0.0000 (0.0000) |
| qubit | Markov | 1 / 1 | 0.0022 (0.0009) | 0.0032 (0.0014) | 0.0051 (0.0050) | 0.0242 (0.0194) |
| qubit | Markov | 0.25 / 1 | 0.0044 (0.0014) | 0.0038 (0.0017) | 0.0006 (0.0015) | 0.0000 (0.0010) |
| reset chain | Markov | 1 / 0.25 | 0.0003 (0.0002) | 0.0031 (0.0015) | 0.0000 (0.0000) | 0.0000 (0.0000) |
| reset chain | Markov | 1 / 1 | 0.0004 (0.0001) | 0.0014 (0.0001) | 0.0032 (0.0013) | 0.0202 (0.0146) |
| reset chain | Markov | 0.25 / 1 | 0.0015 (0.0008) | 0.0009 (0.0008) | 0.0002 (0.0006) | 0.0000 (0.0000) |

## The largest situation, how often regret is above the threshold, and how often decisions differ (simulated)

| people | planner | largest mean regret | in the situation | situations with mean above threshold | sample-situations above threshold | chance of a different decision | largest TV | mean bound |
|---|---|---|---|---|---|---|---|---|
| qubit | qubit | 0.0239 | false yes 1, false no 1, question 0.1, delay 0.4 | 1 of 48 | 3.4% | 16.3% | 0.082 | 0.159 |
| qubit | reset chain | 0.0274 | false yes 1, false no 1, question 0.01, delay 0.4 | 4 of 48 | 4.5% | 26.6% | 0.135 | 0.167 |
| qubit | Markov | 0.0340 | false yes 1, false no 1, question 0.01, delay 0.4 | 3 of 48 | 4.1% | 26.5% | 0.153 | 0.173 |
| qubit | commitment | 0.0583 | false yes 1, false no 1, question 0.01, delay 0.4 | 5 of 48 | 8.8% | 25.2% | 0.156 | 0.207 |
| qubit | qubit, no coherence | 0.0380 | false yes 1, false no 1, question 0, delay 0.4 | 3 of 48 | 6.9% | 28.5% | 0.115 | 0.201 |
| qubit | chain, no reset | 0.0264 | false yes 1, false no 1, question 0, delay 0.4 | 3 of 48 | 3.8% | 24.0% | 0.152 | 0.168 |
| qubit | equal average | 0.0219 | false yes 1, false no 1, question 0.01, delay 0.4 | 1 of 48 | 2.7% | 20.6% | 0.117 | 0.156 |
| qubit | Akaike average | 0.0260 | false yes 1, false no 1, question 0.1, delay 0.4 | 4 of 48 | 4.2% | 26.3% | 0.135 | 0.167 |
| qubit | model-free rule | 0.2585 | false yes 1, false no 1, question 0.1, delay 0 | 30 of 48 | 47.4% | 57.8% |  |  |
| qubit | ask once halfway | 0.4473 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 48 of 48 | 100.0% | 100.0% |  |  |
| qubit | never ask | 0.3471 | false yes 1, false no 1, question 0, delay 0 | 27 of 48 | 47.6% | 53.1% |  |  |
| qubit | ask once late * | 0.3590 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 23 of 48 | 48.2% | 70.8% |  |  |
| qubit | best rule in the class * | 0.1679 | false yes 1, false no 1, question 0.1, delay 0 | 13 of 48 | 29.0% | 0.0% |  |  |
| reset chain | qubit | 0.0188 | false yes 1, false no 1, question 0.1, delay 0.4 | 0 of 48 | 3.2% | 26.5% | 0.132 | 0.165 |
| reset chain | reset chain | 0.0166 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 2.2% | 12.8% | 0.069 | 0.128 |
| reset chain | Markov | 0.0323 | false yes 1, false no 1, question 0.01, delay 0.4 | 2 of 48 | 2.7% | 21.5% | 0.084 | 0.135 |
| reset chain | commitment | 0.0317 | false yes 1, false no 1, question 0.01, delay 0.4 | 3 of 48 | 3.7% | 27.0% | 0.105 | 0.157 |
| reset chain | qubit, no coherence | 0.0407 | false yes 1, false no 1, question 0, delay 0.4 | 2 of 48 | 5.2% | 21.8% | 0.162 | 0.201 |
| reset chain | chain, no reset | 0.0180 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 1.9% | 14.2% | 0.073 | 0.116 |
| reset chain | equal average | 0.0164 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 1.9% | 19.7% | 0.071 | 0.121 |
| reset chain | Akaike average | 0.0161 | false yes 1, false no 1, question 0.1, delay 0.4 | 0 of 48 | 2.2% | 13.2% | 0.071 | 0.129 |
| reset chain | model-free rule | 0.1961 | false yes 1, false no 1, question 0.1, delay 0 | 22 of 48 | 45.2% | 58.2% |  |  |
| reset chain | ask once halfway | 0.3756 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 47 of 48 | 97.1% | 98.9% |  |  |
| reset chain | never ask | 0.3578 | false yes 1, false no 1, question 0, delay 0 | 27 of 48 | 48.8% | 53.7% |  |  |
| reset chain | ask once late * | 0.3613 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 23 of 48 | 46.0% | 65.4% |  |  |
| reset chain | best rule in the class * | 0.1526 | false yes 1, false no 1, question 0.1, delay 0 | 15 of 48 | 29.8% | 0.0% |  |  |
| Markov | qubit | 0.0336 | false yes 1, false no 1, question 0.1, delay 0.4 | 2 of 48 | 5.3% | 25.9% | 0.155 | 0.171 |
| Markov | reset chain | 0.0265 | false yes 1, false no 1, question 0.03, delay 0.4 | 3 of 48 | 3.6% | 21.5% | 0.085 | 0.135 |
| Markov | Markov | 0.0066 | false yes 1, false no 1, question 0, delay 0.4 | 0 of 48 | 0.4% | 13.4% | 0.031 | 0.063 |
| Markov | commitment | 0.0350 | false yes 1, false no 1, question 0.01, delay 0.4 | 1 of 48 | 3.5% | 27.0% | 0.099 | 0.173 |
| Markov | qubit, no coherence | 0.0226 | false yes 1, false no 1, question 0.1, delay 0.4 | 1 of 48 | 3.6% | 20.5% | 0.172 | 0.187 |
| Markov | chain, no reset | 0.0169 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 2.5% | 17.4% | 0.045 | 0.082 |
| Markov | equal average | 0.0162 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 1.9% | 18.0% | 0.080 | 0.111 |
| Markov | Akaike average | 0.0260 | false yes 1, false no 1, question 0.03, delay 0.4 | 3 of 48 | 3.5% | 21.2% | 0.083 | 0.134 |
| Markov | model-free rule | 0.1738 | false yes 1, false no 1, question 0.1, delay 0 | 25 of 48 | 49.0% | 59.1% |  |  |
| Markov | ask once halfway | 0.3418 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 48 of 48 | 99.7% | 100.0% |  |  |
| Markov | never ask | 0.3488 | false yes 1, false no 1, question 0, delay 0 | 26 of 48 | 46.8% | 51.2% |  |  |
| Markov | ask once late * | 0.3686 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 23 of 48 | 47.7% | 63.8% |  |  |
| Markov | best rule in the class * | 0.1414 | false yes 1, false no 1, question 0.1, delay 0 | 15 of 48 | 30.6% | 0.0% |  |  |
| commitment | qubit | 0.0257 | false yes 1, false no 0.25, question 0, delay 0 | 5 of 48 | 9.8% | 25.7% | 0.155 | 0.213 |
| commitment | reset chain | 0.0290 | false yes 1, false no 0.25, question 0, delay 0.05 | 3 of 48 | 7.8% | 26.9% | 0.105 | 0.162 |
| commitment | Markov | 0.0283 | false yes 1, false no 1, question 0, delay 0.4 | 2 of 48 | 3.3% | 27.1% | 0.099 | 0.177 |
| commitment | commitment | 0.0123 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 1.4% | 12.9% | 0.059 | 0.102 |
| commitment | qubit, no coherence | 0.0425 | false yes 1, false no 1, question 0, delay 0.4 | 3 of 48 | 7.7% | 29.9% | 0.176 | 0.245 |
| commitment | chain, no reset | 0.0287 | false yes 1, false no 0.25, question 0, delay 0.05 | 3 of 48 | 6.0% | 22.6% | 0.096 | 0.146 |
| commitment | equal average | 0.0160 | false yes 1, false no 1, question 0, delay 0.4 | 0 of 48 | 2.2% | 18.9% | 0.088 | 0.143 |
| commitment | Akaike average | 0.0273 | false yes 1, false no 0.25, question 0, delay 0.05 | 3 of 48 | 7.4% | 26.9% | 0.105 | 0.163 |
| commitment | model-free rule | 0.1869 | false yes 1, false no 1, question 0.1, delay 0 | 25 of 48 | 47.5% | 53.2% |  |  |
| commitment | ask once halfway | 0.3640 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 48 of 48 | 98.8% | 99.9% |  |  |
| commitment | never ask | 0.3870 | false yes 1, false no 1, question 0, delay 0 | 25 of 48 | 47.4% | 52.4% |  |  |
| commitment | ask once late * | 0.3689 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 24 of 48 | 51.6% | 75.3% |  |  |
| commitment | best rule in the class * | 0.1403 | false yes 1, false no 1, question 0.1, delay 0 | 13 of 48 | 25.8% | 0.0% |  |  |

## Excess regret over the right family with estimated parameters (simulated)

| people | planner | excess | 95% interval | p | Holm p |
|---|---|---|---|---|---|
| qubit | reset chain | +0.0014 | -0.0058 to +0.0071 | 0.380 | 1.000 |
| qubit | Markov | +0.0012 | -0.0114 to +0.0140 | 0.661 | 1.000 |
| qubit | commitment | +0.0034 | -0.0067 to +0.0119 | 0.380 | 1.000 |
| qubit | qubit, no coherence | +0.0026 | -0.0054 to +0.0090 | 0.314 | 1.000 |
| qubit | chain, no reset | +0.0005 | -0.0116 to +0.0084 | 0.711 | 1.000 |
| reset chain | qubit | +0.0015 | -0.0023 to +0.0073 | 0.264 | 1.000 |
| reset chain | Markov | +0.0009 | -0.0061 to +0.0072 | 0.562 | 1.000 |
| reset chain | commitment | +0.0021 | -0.0028 to +0.0056 | 0.281 | 1.000 |
| reset chain | qubit, no coherence | +0.0025 | -0.0043 to +0.0090 | 0.231 | 1.000 |
| reset chain | chain, no reset | -0.0002 | -0.0060 to +0.0042 | 0.959 | 1.000 |
| Markov | qubit | +0.0043 | +0.0001 to +0.0171 | 0.033 | 0.628 |
| Markov | reset chain | +0.0027 | +0.0004 to +0.0089 | 0.033 | 0.628 |
| Markov | commitment | +0.0024 | +0.0005 to +0.0060 | 0.017 | 0.331 |
| Markov | qubit, no coherence | +0.0024 | -0.0006 to +0.0110 | 0.264 | 1.000 |
| Markov | chain, no reset | +0.0016 | -0.0002 to +0.0038 | 0.083 | 1.000 |
| commitment | qubit | +0.0047 | +0.0005 to +0.0129 | 0.066 | 1.000 |
| commitment | reset chain | +0.0034 | +0.0003 to +0.0074 | 0.050 | 0.843 |
| commitment | Markov | +0.0019 | -0.0018 to +0.0048 | 0.248 | 1.000 |
| commitment | qubit, no coherence | +0.0046 | -0.0003 to +0.0139 | 0.083 | 1.000 |
| commitment | chain, no reset | +0.0022 | -0.0006 to +0.0048 | 0.165 | 1.000 |

## The oracle (simulated)

| people | cost | questions | situations where it asks | gain over never asking | same, where it asks |
|---|---|---|---|---|---|
| qubit | 0.140 | 1.00 | 52% | 0.070 | 0.135 |
| reset chain | 0.142 | 0.91 | 53% | 0.075 | 0.142 |
| Markov | 0.143 | 0.79 | 49% | 0.063 | 0.127 |
| commitment | 0.151 | 1.19 | 51% | 0.075 | 0.147 |

Control, two models with identical predictions: largest regret 2.2e-16. Bound: 0 of 184320 checks violated.

## Commitments for held-out real people (real answers, robot costs laid over them)

775 people asked at least twice; models fitted to the other experiment; differences from the reset chain, negative is better. Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0)

| planner | cost | difference | 95% interval | with refitting | p | Holm p | equivalent within 0.02 | costs changed | range over situations |
|---|---|---|---|---|---|---|---|---|---|
| qubit | 0.1826 | +0.0046 | -0.0003 to +0.0097 | -0.0005 to +0.0102 | 0.0680 | 0.3400 | yes | 12.6% | -0.008 to +0.015 |
| reset chain | 0.1779 |  |  |  |  |  |  |  |  |
| Markov | 0.1797 | +0.0017 | +0.0006 to +0.0030 | -0.0024 to +0.0039 | 0.0063 | 0.0441 | yes | 4.8% | -0.002 to +0.023 |
| commitment | 0.1789 | +0.0010 | +0.0001 to +0.0019 | -0.0005 to +0.0068 | 0.0337 | 0.2022 | yes | 5.9% | -0.003 to +0.009 |
| qubit, no coherence | 0.1882 | +0.0103 | +0.0044 to +0.0164 | +0.0037 to +0.0167 | 0.0008 | 0.0064 | yes | 19.1% | -0.008 to +0.050 |
| chain, no reset | 0.1783 | +0.0004 | -0.0003 to +0.0011 | -0.0031 to +0.0015 | 0.3171 | 1.0000 | yes | 2.0% | -0.002 to +0.007 |
| equal average | 0.1783 | +0.0004 | -0.0003 to +0.0011 | -0.0031 to +0.0011 | 0.2972 | 1.0000 | yes | 3.8% | -0.010 to +0.014 |
| Akaike average | 0.1779 | +0.0000 | +0.0000 to +0.0000 | -0.0005 to +0.0006 | 1.0000 | 1.0000 | yes | 0.0% | +0.000 to +0.000 |
| model-free rule | 0.1780 | +0.0001 | -0.0022 to +0.0025 | -0.0017 to +0.0099 | 0.9271 | 1.0000 | yes | 13.7% | -0.019 to +0.008 |
| ask once halfway | 0.3166 | +0.1387 | +0.1237 to +0.1538 | +0.1230 to +0.1532 | 0.0001 | 0.0010 | not shown | 87.3% | +0.001 to +0.484 |
| never ask | 0.2059 | +0.0280 | +0.0209 to +0.0352 | +0.0213 to +0.0436 | 0.0001 | 0.0010 | not shown | 28.8% | -0.009 to +0.217 |

## Predictions for the same people (real)

Mean per person; in brackets the Holm-adjusted p value against the reset chain.

| planner | next answer, log loss | next answer, Brier | last answer, log loss | last answer, Brier |
|---|---|---|---|---|
| qubit | 0.3288 (0.024) | 0.0958 (0.109) | 0.4932 (0.035) | 0.1588 (0.198) |
| reset chain | 0.3189 | 0.0929 | 0.4796 | 0.1554 |
| Markov | 0.3218 (0.587) | 0.0931 (1.000) | 0.4856 (0.289) | 0.1567 (1.000) |
| commitment | 0.3323 (0.001) | 0.0954 (0.001) | 0.4871 (0.289) | 0.1565 (1.000) |
| qubit, no coherence | 0.3490 (0.001) | 0.1017 (0.001) | 0.5152 (0.001) | 0.1662 (0.001) |
| chain, no reset | 0.3180 (1.000) | 0.0926 (1.000) | 0.4803 (1.000) | 0.1556 (1.000) |
| equal average | 0.3225 (0.092) | 0.0933 (0.798) | 0.4821 (0.850) | 0.1555 (1.000) |
| Akaike average | 0.3189 (1.000) | 0.0929 (1.000) | 0.4796 (1.000) | 0.1554 (1.000) |
| model-free rule | 0.3179 (1.000) | 0.0924 (1.000) | 0.4828 (0.850) | 0.1562 (1.000) |

## The robot also chooses the number of questions (real, by randomised arm)

| planner | cost | difference | 95% interval | questions chosen: situations |
|---|---|---|---|---|
| qubit | 0.1429 | -0.0065 | -0.0156 to +0.0029 | 2: 26, 6: 6, 12: 64 |
| reset chain | 0.1495 | +0.0000 | +0.0000 to +0.0000 | 1: 13, 2: 13, 3: 2, 4: 6, 6: 6, 12: 56 |
| Markov | 0.1583 | +0.0088 | -0.0025 to +0.0193 | 2: 4, 3: 1, 4: 7, 6: 21, 12: 63 |
| commitment | 0.1459 | -0.0035 | -0.0099 to +0.0030 | 1: 24, 4: 3, 6: 9, 12: 60 |
| qubit, no coherence | 0.1593 | +0.0099 | -0.0111 to +0.0321 | 2: 12, 6: 5, 12: 79 |
| chain, no reset | 0.1486 | -0.0008 | -0.0074 to +0.0063 | 1: 24, 2: 2, 3: 4, 4: 6, 6: 8, 12: 52 |
| equal average | 0.1471 | -0.0023 | -0.0051 to +0.0004 | 1: 13, 2: 12, 4: 4, 6: 9, 12: 58 |
| Akaike average | 0.1495 | +0.0000 | +0.0000 to +0.0000 | 1: 13, 2: 13, 3: 2, 4: 6, 6: 6, 12: 56 |
| model-free rule | 0.1639 | +0.0144 | +0.0020 to +0.0266 | 1: 37, 2: 8, 6: 10, 12: 41 |
| ask once halfway | 0.2619 | +0.1124 | +0.0597 to +0.1644 | 2: 96 |
| never ask | 0.2207 | +0.0713 | +0.0383 to +0.1034 | 1: 96 |

## Regret against the number of people the planner learnt from (simulated)

Mean (standard error) over 20 repeats, all situations.

| people are | people in the study | qubit | reset chain | Markov | model-free rule | ask once halfway | never ask | ask once late * |
|---|---|---|---|---|---|---|---|---|
| qubit | 30 | 0.0221 (0.0076) | 0.0232 (0.0067) | 0.0062 (0.0022) | 0.0992 (0.0111) | 0.2119 (0.0000) | 0.0960 (0.0091) | 0.0747 (0.0000) |
| qubit | 100 | 0.0067 (0.0030) | 0.0089 (0.0029) | 0.0024 (0.0002) | 0.0682 (0.0069) | 0.2119 (0.0000) | 0.0739 (0.0082) | 0.0747 (0.0000) |
| qubit | 300 | 0.0016 (0.0010) | 0.0032 (0.0009) | 0.0019 (0.0001) | 0.0463 (0.0042) | 0.2119 (0.0000) | 0.0628 (0.0056) | 0.0747 (0.0000) |
| qubit | 1000 | 0.0004 (0.0001) | 0.0024 (0.0002) | 0.0021 (0.0001) | 0.0271 (0.0014) | 0.2119 (0.0000) | 0.0572 (0.0000) | 0.0747 (0.0000) |
| reset chain | 30 | 0.0428 (0.0111) | 0.0252 (0.0089) | 0.0014 (0.0003) | 0.0892 (0.0089) | 0.1518 (0.0000) | 0.1058 (0.0082) | 0.0712 (0.0000) |
| reset chain | 100 | 0.0270 (0.0074) | 0.0163 (0.0063) | 0.0013 (0.0002) | 0.0564 (0.0063) | 0.1518 (0.0000) | 0.1001 (0.0096) | 0.0712 (0.0000) |
| reset chain | 300 | 0.0117 (0.0065) | 0.0052 (0.0038) | 0.0010 (0.0002) | 0.0344 (0.0014) | 0.1518 (0.0000) | 0.0633 (0.0000) | 0.0712 (0.0000) |
| reset chain | 1000 | 0.0020 (0.0005) | 0.0006 (0.0002) | 0.0007 (0.0000) | 0.0271 (0.0010) | 0.1518 (0.0000) | 0.0633 (0.0000) | 0.0712 (0.0000) |

## If asking changed people more (simulated, hand-set parameters, not estimates of real people)

Planners refitted to a very large study. Mean regret, with the largest situation in brackets.

| person | "yes" if asked once | "yes" if asked 12 times | qubit | reset chain | Markov | model-free rule | ask once halfway | never ask | ask once late * |
|---|---|---|---|---|---|---|---|---|---|
| reset chain, shape 1 | 0.43 | 0.51 | 0.0193 (0.205) | -0.0000 (0.000) | 0.0065 (0.146) | 0.0175 (0.146) | 0.1602 (0.423) | 0.0696 (0.333) | 0.0853 (0.387) |
| reset chain, shape 1.5 | 0.34 | 0.19 | 0.0005 (0.005) | -0.0000 (0.000) | 0.0006 (0.005) | 0.0251 (0.166) | 0.1488 (0.360) | 0.0626 (0.282) | 0.0698 (0.372) |
| reset chain, shape 2 | 0.27 | 0.06 | 0.0002 (0.004) | 0.0000 (0.000) | 0.0131 (0.088) | 0.0677 (0.248) | 0.1305 (0.293) | 0.0581 (0.237) | 0.0691 (0.381) |
| reset chain, shape 3 | 0.16 | 0.01 | 0.0006 (0.007) | -0.0000 (0.000) | 0.0080 (0.082) | 0.0681 (0.161) | 0.0982 (0.286) | 0.0353 (0.154) | 0.0833 (0.400) |
| reset chain, shape 4 | 0.09 | 0.00 | 0.0001 (0.001) | 0.0000 (0.000) | 0.0071 (0.060) | 0.0292 (0.097) | 0.0913 (0.289) | 0.0146 (0.091) | 0.1084 (0.413) |
| projective qubit | 0.33 | 0.12 | 0.0000 (0.000) | 0.0026 (0.035) | 0.0021 (0.053) | 0.0518 (0.316) | 0.2132 (0.400) | 0.0632 (0.278) | 0.0678 (0.375) |
