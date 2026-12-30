# What a robot loses by planning with the wrong human model

Produced by `python benchmarks/wrong_human_model_benchmark.py`; protocol in `paper/protocols/wrong_human_model.md`. Costs are in units of the worst wrong commitment. Practical threshold, set in the protocol: 0.02. 48 cost situations.

## Regret, all situations (simulated people, parameters fitted to real people)

Mean and 5th to 95th percentile over 120 bootstrap samples. Rows: planner. Columns: how people really are.

| planner | qubit | reset chain | Markov | commitment |
|---|---|---|---|---|
| qubit | 0.0027 (0.0000 to 0.0101), no practical loss | 0.0029 (0.0006 to 0.0091), no practical loss | 0.0043 (0.0009 to 0.0123), no practical loss | 0.0051 (0.0023 to 0.0096), no practical loss |
| reset chain | 0.0043 (0.0014 to 0.0151), no practical loss | 0.0017 (0.0000 to 0.0068), no practical loss | 0.0032 (0.0009 to 0.0085), no practical loss | 0.0044 (0.0021 to 0.0080), no practical loss |
| Markov | 0.0042 (0.0008 to 0.0131), no practical loss | 0.0030 (0.0007 to 0.0081), no practical loss | 0.0003 (0.0000 to 0.0009), no practical loss | 0.0028 (0.0011 to 0.0052), no practical loss |
| commitment | 0.0060 (0.0025 to 0.0123), no practical loss | 0.0039 (0.0013 to 0.0075), no practical loss | 0.0026 (0.0008 to 0.0054), no practical loss | 0.0009 (0.0000 to 0.0027), no practical loss |
| qubit, no coherence | 0.0066 (0.0016 to 0.0145), no practical loss | 0.0051 (0.0009 to 0.0114), no practical loss | 0.0030 (0.0001 to 0.0095), no practical loss | 0.0061 (0.0025 to 0.0127), no practical loss |
| chain, no reset | 0.0032 (0.0010 to 0.0080), no practical loss | 0.0016 (0.0000 to 0.0048), no practical loss | 0.0019 (0.0006 to 0.0043), no practical loss | 0.0029 (0.0017 to 0.0045), no practical loss |
| equal average | 0.0030 (0.0006 to 0.0089), no practical loss | 0.0020 (0.0005 to 0.0057), no practical loss | 0.0013 (0.0001 to 0.0045), no practical loss | 0.0018 (0.0004 to 0.0042), no practical loss |
| Akaike average | 0.0041 (0.0012 to 0.0126), no practical loss | 0.0018 (0.0000 to 0.0065), no practical loss | 0.0031 (0.0007 to 0.0087), no practical loss | 0.0043 (0.0021 to 0.0080), no practical loss |
| model-free rule | 0.0533 (0.0287 to 0.0843), practical loss | 0.0396 (0.0246 to 0.0615), practical loss | 0.0363 (0.0244 to 0.0544), practical loss | 0.0369 (0.0240 to 0.0546), practical loss |
| ask once halfway | 0.1850 (0.1705 to 0.1994), practical loss | 0.1309 (0.1116 to 0.1505), practical loss | 0.1190 (0.1101 to 0.1301), practical loss | 0.1276 (0.1098 to 0.1467), practical loss |
| never ask | 0.0818 (0.0415 to 0.1394), practical loss | 0.0850 (0.0474 to 0.1364), practical loss | 0.0818 (0.0564 to 0.1537), practical loss | 0.0852 (0.0604 to 0.1321), practical loss |
| ask once late * | 0.0729 (0.0644 to 0.0846), practical loss | 0.0694 (0.0631 to 0.0793), practical loss | 0.0710 (0.0684 to 0.0744), practical loss | 0.0768 (0.0708 to 0.0834), practical loss |
| best rule in the class * | 0.0208 (0.0138 to 0.0257), unclear | 0.0196 (0.0157 to 0.0237), unclear | 0.0191 (0.0182 to 0.0202), unclear | 0.0166 (0.0154 to 0.0180), no practical loss |

\* Exploratory, added after the first run. The last row knows the person and shows what the class of simple rules can reach.

## Regret, situations where the oracle asks (simulated people)

Mean and 5th to 95th percentile over 120 bootstrap samples. Rows: planner. Columns: how people really are.

| planner | qubit | reset chain | Markov | commitment |
|---|---|---|---|---|
| qubit | 0.0022 (0.0000 to 0.0068), no practical loss | 0.0035 (0.0010 to 0.0095), no practical loss | 0.0044 (0.0010 to 0.0077), no practical loss | 0.0068 (0.0037 to 0.0123), no practical loss |
| reset chain | 0.0046 (0.0021 to 0.0078), no practical loss | 0.0014 (0.0000 to 0.0066), no practical loss | 0.0024 (0.0011 to 0.0047), no practical loss | 0.0061 (0.0037 to 0.0121), no practical loss |
| Markov | 0.0067 (0.0013 to 0.0182), no practical loss | 0.0050 (0.0012 to 0.0134), no practical loss | 0.0003 (0.0000 to 0.0009), no practical loss | 0.0048 (0.0020 to 0.0084), no practical loss |
| commitment | 0.0073 (0.0041 to 0.0143), no practical loss | 0.0054 (0.0023 to 0.0092), no practical loss | 0.0024 (0.0012 to 0.0045), no practical loss | 0.0010 (0.0000 to 0.0028), no practical loss |
| qubit, no coherence | 0.0088 (0.0026 to 0.0187), no practical loss | 0.0070 (0.0017 to 0.0185), no practical loss | 0.0025 (0.0001 to 0.0090), no practical loss | 0.0083 (0.0030 to 0.0191), no practical loss |
| chain, no reset | 0.0039 (0.0017 to 0.0096), no practical loss | 0.0020 (0.0000 to 0.0068), no practical loss | 0.0022 (0.0010 to 0.0042), no practical loss | 0.0048 (0.0030 to 0.0070), no practical loss |
| equal average | 0.0035 (0.0011 to 0.0097), no practical loss | 0.0028 (0.0008 to 0.0076), no practical loss | 0.0007 (0.0001 to 0.0018), no practical loss | 0.0022 (0.0006 to 0.0054), no practical loss |
| Akaike average | 0.0043 (0.0017 to 0.0070), no practical loss | 0.0014 (0.0000 to 0.0066), no practical loss | 0.0024 (0.0010 to 0.0055), no practical loss | 0.0059 (0.0034 to 0.0116), no practical loss |
| model-free rule | 0.0857 (0.0486 to 0.1367), practical loss | 0.0656 (0.0416 to 0.1008), practical loss | 0.0617 (0.0460 to 0.0834), practical loss | 0.0632 (0.0445 to 0.0939), practical loss |
| ask once halfway | 0.1639 (0.1456 to 0.1802), practical loss | 0.1058 (0.0845 to 0.1324), practical loss | 0.0933 (0.0858 to 0.1031), practical loss | 0.0967 (0.0812 to 0.1121), practical loss |
| never ask | 0.1497 (0.0866 to 0.2416), practical loss | 0.1554 (0.0982 to 0.2382), practical loss | 0.1564 (0.1110 to 0.2740), practical loss | 0.1630 (0.1261 to 0.2387), practical loss |
| ask once late * | 0.0056 (0.0023 to 0.0094), no practical loss | 0.0036 (0.0021 to 0.0049), no practical loss | 0.0007 (0.0000 to 0.0018), no practical loss | 0.0073 (0.0049 to 0.0099), no practical loss |
| best rule in the class * | 0.0392 (0.0289 to 0.0461), practical loss | 0.0367 (0.0312 to 0.0436), practical loss | 0.0385 (0.0360 to 0.0409), practical loss | 0.0326 (0.0303 to 0.0354), practical loss |

\* Exploratory, added after the first run. The last row knows the person and shows what the class of simple rules can reach.

## In which situations? (simulated)

Mean regret by error costs and delay cost, averaged over the four question costs; in brackets the right family with estimated parameters.

| people | planner | false yes / false no | delay 0 | delay 0.05 | delay 0.15 | delay 0.4 |
|---|---|---|---|---|---|---|
| qubit | reset chain | 1 / 0.25 | 0.0021 (0.0010) | 0.0024 (0.0022) | 0.0003 (0.0006) | 0.0000 (0.0000) |
| qubit | reset chain | 1 / 1 | 0.0033 (0.0006) | 0.0035 (0.0006) | 0.0067 (0.0037) | 0.0231 (0.0195) |
| qubit | reset chain | 0.25 / 1 | 0.0051 (0.0014) | 0.0046 (0.0012) | 0.0009 (0.0011) | 0.0000 (0.0000) |
| reset chain | qubit | 1 / 0.25 | 0.0009 (0.0002) | 0.0019 (0.0015) | 0.0005 (0.0001) | 0.0000 (0.0000) |
| reset chain | qubit | 1 / 1 | 0.0009 (0.0001) | 0.0008 (0.0002) | 0.0046 (0.0017) | 0.0182 (0.0149) |
| reset chain | qubit | 0.25 / 1 | 0.0033 (0.0007) | 0.0025 (0.0008) | 0.0011 (0.0008) | 0.0000 (0.0000) |
| qubit | Markov | 1 / 0.25 | 0.0021 (0.0010) | 0.0053 (0.0022) | 0.0001 (0.0006) | 0.0000 (0.0000) |
| qubit | Markov | 1 / 1 | 0.0023 (0.0006) | 0.0034 (0.0006) | 0.0048 (0.0037) | 0.0235 (0.0195) |
| qubit | Markov | 0.25 / 1 | 0.0042 (0.0014) | 0.0037 (0.0012) | 0.0008 (0.0011) | 0.0000 (0.0000) |
| reset chain | Markov | 1 / 0.25 | 0.0004 (0.0002) | 0.0034 (0.0015) | 0.0000 (0.0001) | 0.0000 (0.0000) |
| reset chain | Markov | 1 / 1 | 0.0004 (0.0001) | 0.0014 (0.0002) | 0.0036 (0.0017) | 0.0234 (0.0149) |
| reset chain | Markov | 0.25 / 1 | 0.0015 (0.0007) | 0.0010 (0.0008) | 0.0005 (0.0008) | 0.0000 (0.0000) |

## The largest situation, how often regret is above the threshold, and how often decisions differ (simulated)

| people | planner | largest mean regret | in the situation | situations with mean above threshold | sample-situations above threshold | chance of a different decision | largest TV | mean bound |
|---|---|---|---|---|---|---|---|---|
| qubit | qubit | 0.0247 | false yes 1, false no 1, question 0.1, delay 0.4 | 1 of 48 | 3.1% | 15.4% | 0.079 | 0.155 |
| qubit | reset chain | 0.0261 | false yes 1, false no 1, question 0.1, delay 0.4 | 3 of 48 | 4.0% | 27.6% | 0.125 | 0.163 |
| qubit | Markov | 0.0333 | false yes 1, false no 1, question 0.01, delay 0.4 | 3 of 48 | 4.0% | 26.5% | 0.140 | 0.170 |
| qubit | commitment | 0.0530 | false yes 1, false no 1, question 0.01, delay 0.4 | 4 of 48 | 8.6% | 25.0% | 0.139 | 0.199 |
| qubit | qubit, no coherence | 0.0391 | false yes 1, false no 1, question 0, delay 0.4 | 4 of 48 | 7.5% | 29.2% | 0.116 | 0.206 |
| qubit | chain, no reset | 0.0219 | false yes 1, false no 1, question 0.01, delay 0.4 | 2 of 48 | 3.1% | 24.4% | 0.140 | 0.164 |
| qubit | equal average | 0.0199 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 2.7% | 20.7% | 0.108 | 0.151 |
| qubit | Akaike average | 0.0261 | false yes 1, false no 1, question 0.1, delay 0.4 | 3 of 48 | 3.8% | 26.9% | 0.124 | 0.163 |
| qubit | model-free rule | 0.2342 | false yes 1, false no 1, question 0.1, delay 0 | 30 of 48 | 47.4% | 57.9% |  |  |
| qubit | ask once halfway | 0.4118 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 48 of 48 | 100.0% | 100.0% |  |  |
| qubit | never ask | 0.3511 | false yes 1, false no 1, question 0, delay 0 | 27 of 48 | 48.4% | 53.7% |  |  |
| qubit | ask once late * | 0.3582 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 24 of 48 | 48.4% | 70.7% |  |  |
| qubit | best rule in the class * | 0.1661 | false yes 1, false no 1, question 0.1, delay 0 | 14 of 48 | 29.3% | 0.0% |  |  |
| reset chain | qubit | 0.0200 | false yes 1, false no 1, question 0, delay 0.4 | 1 of 48 | 3.1% | 27.6% | 0.122 | 0.162 |
| reset chain | reset chain | 0.0167 | false yes 1, false no 1, question 0.1, delay 0.4 | 0 of 48 | 2.2% | 13.1% | 0.071 | 0.130 |
| reset chain | Markov | 0.0370 | false yes 1, false no 1, question 0.01, delay 0.4 | 3 of 48 | 3.2% | 22.0% | 0.091 | 0.145 |
| reset chain | commitment | 0.0346 | false yes 1, false no 1, question 0.01, delay 0.4 | 3 of 48 | 4.0% | 27.6% | 0.104 | 0.160 |
| reset chain | qubit, no coherence | 0.0436 | false yes 1, false no 1, question 0, delay 0.4 | 3 of 48 | 5.9% | 22.3% | 0.150 | 0.204 |
| reset chain | chain, no reset | 0.0192 | false yes 1, false no 1, question 0.03, delay 0.4 | 0 of 48 | 2.1% | 15.3% | 0.079 | 0.124 |
| reset chain | equal average | 0.0174 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 2.2% | 20.8% | 0.073 | 0.125 |
| reset chain | Akaike average | 0.0167 | false yes 1, false no 1, question 0.1, delay 0.4 | 0 of 48 | 2.2% | 13.9% | 0.073 | 0.132 |
| reset chain | model-free rule | 0.1862 | false yes 1, false no 1, question 0.1, delay 0 | 22 of 48 | 44.7% | 58.7% |  |  |
| reset chain | ask once halfway | 0.3589 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 47 of 48 | 95.7% | 98.6% |  |  |
| reset chain | never ask | 0.3591 | false yes 1, false no 1, question 0, delay 0 | 27 of 48 | 49.4% | 54.3% |  |  |
| reset chain | ask once late * | 0.3604 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 23 of 48 | 46.0% | 65.5% |  |  |
| reset chain | best rule in the class * | 0.1454 | false yes 1, false no 1, question 0.1, delay 0 | 15 of 48 | 29.8% | 0.0% |  |  |
| Markov | qubit | 0.0335 | false yes 1, false no 1, question 0.1, delay 0.4 | 2 of 48 | 5.3% | 26.4% | 0.142 | 0.169 |
| Markov | reset chain | 0.0269 | false yes 1, false no 1, question 0.03, delay 0.4 | 3 of 48 | 3.8% | 22.0% | 0.091 | 0.144 |
| Markov | Markov | 0.0066 | false yes 1, false no 1, question 0, delay 0.4 | 0 of 48 | 0.3% | 13.4% | 0.031 | 0.063 |
| Markov | commitment | 0.0324 | false yes 1, false no 1, question 0.01, delay 0.4 | 1 of 48 | 3.3% | 26.3% | 0.096 | 0.172 |
| Markov | qubit, no coherence | 0.0193 | false yes 1, false no 1, question 0.1, delay 0.4 | 0 of 48 | 3.9% | 20.8% | 0.157 | 0.187 |
| Markov | chain, no reset | 0.0177 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 2.6% | 17.5% | 0.046 | 0.082 |
| Markov | equal average | 0.0164 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 1.9% | 18.7% | 0.079 | 0.112 |
| Markov | Akaike average | 0.0264 | false yes 1, false no 1, question 0.03, delay 0.4 | 3 of 48 | 3.8% | 21.9% | 0.091 | 0.144 |
| Markov | model-free rule | 0.1658 | false yes 1, false no 1, question 0.1, delay 0 | 25 of 48 | 48.2% | 59.2% |  |  |
| Markov | ask once halfway | 0.3278 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 48 of 48 | 98.6% | 100.0% |  |  |
| Markov | never ask | 0.3498 | false yes 1, false no 1, question 0, delay 0 | 26 of 48 | 47.0% | 51.5% |  |  |
| Markov | ask once late * | 0.3685 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 23 of 48 | 47.5% | 63.7% |  |  |
| Markov | best rule in the class * | 0.1307 | false yes 1, false no 1, question 0.1, delay 0 | 15 of 48 | 30.7% | 0.0% |  |  |
| commitment | qubit | 0.0237 | false yes 1, false no 0.25, question 0, delay 0.05 | 5 of 48 | 9.2% | 25.1% | 0.138 | 0.204 |
| commitment | reset chain | 0.0267 | false yes 1, false no 0.25, question 0, delay 0.05 | 3 of 48 | 7.5% | 27.4% | 0.103 | 0.163 |
| commitment | Markov | 0.0273 | false yes 1, false no 1, question 0, delay 0.4 | 2 of 48 | 3.3% | 26.3% | 0.096 | 0.173 |
| commitment | commitment | 0.0126 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 1.3% | 12.0% | 0.055 | 0.095 |
| commitment | qubit, no coherence | 0.0426 | false yes 1, false no 1, question 0, delay 0.4 | 3 of 48 | 8.2% | 30.1% | 0.158 | 0.246 |
| commitment | chain, no reset | 0.0263 | false yes 1, false no 0.25, question 0, delay 0.05 | 2 of 48 | 5.4% | 22.0% | 0.092 | 0.141 |
| commitment | equal average | 0.0157 | false yes 1, false no 1, question 0.01, delay 0.4 | 0 of 48 | 2.2% | 18.1% | 0.083 | 0.138 |
| commitment | Akaike average | 0.0256 | false yes 1, false no 0.25, question 0, delay 0.05 | 3 of 48 | 7.1% | 27.1% | 0.104 | 0.165 |
| commitment | model-free rule | 0.1824 | false yes 1, false no 1, question 0.1, delay 0 | 23 of 48 | 46.2% | 52.6% |  |  |
| commitment | ask once halfway | 0.3605 | false yes 0.25, false no 1, question 0.1, delay 0.4 | 47 of 48 | 97.5% | 99.7% |  |  |
| commitment | never ask | 0.3856 | false yes 1, false no 1, question 0, delay 0 | 25 of 48 | 47.2% | 52.1% |  |  |
| commitment | ask once late * | 0.3690 | false yes 1, false no 0.25, question 0.1, delay 0.4 | 24 of 48 | 51.8% | 75.1% |  |  |
| commitment | best rule in the class * | 0.1343 | false yes 1, false no 1, question 0.1, delay 0 | 13 of 48 | 25.4% | 0.0% |  |  |

## Excess regret over the right family with estimated parameters (simulated)

| people | planner | excess | 95% interval | p | Holm p |
|---|---|---|---|---|---|
| qubit | reset chain | +0.0017 | -0.0022 to +0.0053 | 0.314 | 1.000 |
| qubit | Markov | +0.0015 | -0.0113 to +0.0138 | 0.595 | 1.000 |
| qubit | commitment | +0.0034 | -0.0070 to +0.0100 | 0.298 | 1.000 |
| qubit | qubit, no coherence | +0.0039 | -0.0026 to +0.0105 | 0.264 | 1.000 |
| qubit | chain, no reset | +0.0005 | -0.0113 to +0.0079 | 0.661 | 1.000 |
| reset chain | qubit | +0.0012 | -0.0021 to +0.0045 | 0.182 | 1.000 |
| reset chain | Markov | +0.0012 | -0.0060 to +0.0080 | 0.496 | 1.000 |
| reset chain | commitment | +0.0022 | -0.0036 to +0.0066 | 0.298 | 1.000 |
| reset chain | qubit, no coherence | +0.0033 | -0.0042 to +0.0118 | 0.231 | 1.000 |
| reset chain | chain, no reset | -0.0002 | -0.0064 to +0.0044 | 0.876 | 1.000 |
| Markov | qubit | +0.0040 | +0.0002 to +0.0145 | 0.017 | 0.331 |
| Markov | reset chain | +0.0029 | +0.0003 to +0.0087 | 0.033 | 0.628 |
| Markov | commitment | +0.0023 | +0.0003 to +0.0058 | 0.050 | 0.793 |
| Markov | qubit, no coherence | +0.0027 | -0.0006 to +0.0122 | 0.215 | 1.000 |
| Markov | chain, no reset | +0.0016 | +0.0000 to +0.0044 | 0.066 | 0.926 |
| commitment | qubit | +0.0042 | +0.0006 to +0.0102 | 0.033 | 0.628 |
| commitment | reset chain | +0.0035 | +0.0002 to +0.0085 | 0.033 | 0.628 |
| commitment | Markov | +0.0019 | -0.0020 to +0.0048 | 0.198 | 1.000 |
| commitment | qubit, no coherence | +0.0052 | +0.0007 to +0.0154 | 0.050 | 0.793 |
| commitment | chain, no reset | +0.0020 | -0.0004 to +0.0040 | 0.116 | 1.000 |

## The oracle (simulated)

| people | cost | questions | situations where it asks | gain over never asking | same, where it asks |
|---|---|---|---|---|---|
| qubit | 0.139 | 1.01 | 53% | 0.071 | 0.135 |
| reset chain | 0.140 | 0.91 | 53% | 0.077 | 0.143 |
| Markov | 0.142 | 0.79 | 50% | 0.063 | 0.127 |
| commitment | 0.152 | 1.19 | 51% | 0.074 | 0.146 |

Control, two models with identical predictions: largest regret 1.7e-16. Bound: 0 of 184320 checks violated.

## Commitments for held-out real people (real answers, robot costs laid over them)

775 people asked at least twice; models fitted to the other experiment; differences from the reset chain, negative is better. Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proc. R. Soc. B, 283, 20160291. Data: https://doi.org/10.5061/dryad.n0k69 (CC0)

| planner | cost | difference | 95% interval | with refitting | p | Holm p | equivalent within 0.02 | costs changed | range over situations |
|---|---|---|---|---|---|---|---|---|---|
| qubit | 0.1821 | +0.0043 | -0.0005 to +0.0093 | -0.0015 to +0.0090 | 0.0812 | 0.4872 | yes | 12.0% | -0.010 to +0.015 |
| reset chain | 0.1778 |  |  |  |  |  |  |  |  |
| Markov | 0.1798 | +0.0020 | +0.0004 to +0.0036 | -0.0037 to +0.0040 | 0.0180 | 0.1260 | yes | 6.0% | -0.003 to +0.022 |
| commitment | 0.1787 | +0.0009 | -0.0003 to +0.0021 | -0.0022 to +0.0055 | 0.1485 | 0.7424 | yes | 6.2% | -0.000 to +0.008 |
| qubit, no coherence | 0.1863 | +0.0085 | +0.0030 to +0.0144 | +0.0017 to +0.0140 | 0.0037 | 0.0296 | yes | 17.9% | -0.010 to +0.035 |
| chain, no reset | 0.1784 | +0.0007 | -0.0002 to +0.0016 | -0.0044 to +0.0016 | 0.1495 | 0.7424 | yes | 2.8% | -0.001 to +0.009 |
| equal average | 0.1783 | +0.0005 | -0.0004 to +0.0014 | -0.0046 to +0.0010 | 0.2915 | 0.8744 | yes | 4.2% | -0.005 to +0.008 |
| Akaike average | 0.1778 | +0.0000 | +0.0000 to +0.0000 | -0.0005 to +0.0027 | 1.0000 | 1.0000 | yes | 0.0% | +0.000 to +0.000 |
| model-free rule | 0.1780 | +0.0002 | -0.0019 to +0.0025 | -0.0021 to +0.0092 | 0.8305 | 1.0000 | yes | 13.5% | -0.019 to +0.011 |
| ask once halfway | 0.3166 | +0.1388 | +0.1239 to +0.1540 | +0.1226 to +0.1526 | 0.0001 | 0.0010 | not shown | 86.6% | +0.001 to +0.484 |
| never ask | 0.2059 | +0.0281 | +0.0208 to +0.0356 | +0.0205 to +0.0435 | 0.0001 | 0.0010 | not shown | 29.9% | -0.006 to +0.217 |

## Predictions for the same people (real)

Mean per person; in brackets the Holm-adjusted p value against the reset chain.

| planner | next answer, log loss | next answer, Brier | last answer, log loss | last answer, Brier |
|---|---|---|---|---|
| qubit | 0.3254 (0.149) | 0.0945 (0.519) | 0.4910 (0.071) | 0.1578 (0.577) |
| reset chain | 0.3184 | 0.0928 | 0.4800 | 0.1555 |
| Markov | 0.3218 (0.356) | 0.0931 (1.000) | 0.4859 (0.501) | 0.1567 (1.000) |
| commitment | 0.3304 (0.001) | 0.0950 (0.001) | 0.4856 (0.501) | 0.1563 (1.000) |
| qubit, no coherence | 0.3421 (0.001) | 0.0990 (0.001) | 0.5102 (0.001) | 0.1639 (0.001) |
| chain, no reset | 0.3181 (1.000) | 0.0927 (1.000) | 0.4808 (1.000) | 0.1558 (1.000) |
| equal average | 0.3215 (0.177) | 0.0931 (1.000) | 0.4820 (1.000) | 0.1554 (1.000) |
| Akaike average | 0.3184 (1.000) | 0.0928 (1.000) | 0.4799 (1.000) | 0.1555 (1.000) |
| model-free rule | 0.3179 (1.000) | 0.0924 (1.000) | 0.4828 (1.000) | 0.1562 (1.000) |

## The robot also chooses the number of questions (real, by randomised arm)

| planner | cost | difference | 95% interval | questions chosen: situations |
|---|---|---|---|---|
| qubit | 0.1426 | -0.0072 | -0.0149 to +0.0011 | 2: 26, 6: 6, 12: 64 |
| reset chain | 0.1497 | +0.0000 | +0.0000 to +0.0000 | 1: 13, 2: 13, 3: 3, 4: 3, 6: 6, 12: 58 |
| Markov | 0.1622 | +0.0124 | -0.0071 to +0.0320 | 1: 17, 2: 4, 3: 4, 4: 15, 6: 10, 12: 46 |
| commitment | 0.1459 | -0.0039 | -0.0101 to +0.0020 | 1: 23, 4: 3, 6: 9, 12: 61 |
| qubit, no coherence | 0.1596 | +0.0099 | -0.0103 to +0.0310 | 2: 11, 6: 5, 12: 80 |
| chain, no reset | 0.1489 | -0.0008 | -0.0108 to +0.0095 | 1: 24, 2: 4, 3: 7, 4: 3, 6: 8, 12: 50 |
| equal average | 0.1467 | -0.0030 | -0.0074 to +0.0013 | 1: 12, 2: 12, 4: 4, 6: 10, 12: 58 |
| Akaike average | 0.1497 | +0.0000 | +0.0000 to +0.0000 | 1: 13, 2: 13, 3: 3, 4: 3, 6: 6, 12: 58 |
| model-free rule | 0.1639 | +0.0142 | +0.0014 to +0.0268 | 1: 37, 2: 8, 6: 10, 12: 41 |
| ask once halfway | 0.2619 | +0.1121 | +0.0591 to +0.1649 | 2: 96 |
| never ask | 0.2207 | +0.0710 | +0.0367 to +0.1038 | 1: 96 |

## Regret against the number of people the planner learnt from (simulated)

Mean (standard error) over 20 repeats, all situations.

| people are | people in the study | qubit | reset chain | Markov | model-free rule | ask once halfway | never ask | ask once late * |
|---|---|---|---|---|---|---|---|---|
| qubit | 30 | 0.0198 (0.0059) | 0.0268 (0.0115) | 0.0056 (0.0021) | 0.1108 (0.0090) | 0.1852 (0.0000) | 0.0963 (0.0092) | 0.0743 (0.0000) |
| qubit | 100 | 0.0054 (0.0025) | 0.0069 (0.0023) | 0.0022 (0.0002) | 0.0716 (0.0090) | 0.1852 (0.0000) | 0.0744 (0.0082) | 0.0743 (0.0000) |
| qubit | 300 | 0.0017 (0.0010) | 0.0032 (0.0010) | 0.0022 (0.0002) | 0.0433 (0.0037) | 0.1852 (0.0000) | 0.0633 (0.0056) | 0.0743 (0.0000) |
| qubit | 1000 | 0.0003 (0.0001) | 0.0022 (0.0001) | 0.0019 (0.0000) | 0.0275 (0.0016) | 0.1852 (0.0000) | 0.0576 (0.0000) | 0.0743 (0.0000) |
| reset chain | 30 | 0.0395 (0.0101) | 0.0187 (0.0074) | 0.0036 (0.0018) | 0.0964 (0.0070) | 0.1396 (0.0000) | 0.1055 (0.0081) | 0.0707 (0.0000) |
| reset chain | 100 | 0.0187 (0.0066) | 0.0083 (0.0035) | 0.0014 (0.0002) | 0.0603 (0.0066) | 0.1396 (0.0000) | 0.1009 (0.0098) | 0.0707 (0.0000) |
| reset chain | 300 | 0.0098 (0.0051) | 0.0049 (0.0035) | 0.0011 (0.0001) | 0.0397 (0.0028) | 0.1396 (0.0000) | 0.0637 (0.0000) | 0.0707 (0.0000) |
| reset chain | 1000 | 0.0016 (0.0003) | 0.0006 (0.0002) | 0.0008 (0.0000) | 0.0268 (0.0011) | 0.1396 (0.0000) | 0.0637 (0.0000) | 0.0707 (0.0000) |

## If asking changed people more (simulated, hand-set parameters, not estimates of real people)

Planners refitted to a very large study. Mean regret, with the largest situation in brackets.

| person | "yes" if asked once | "yes" if asked 12 times | qubit | reset chain | Markov | model-free rule | ask once halfway | never ask | ask once late * |
|---|---|---|---|---|---|---|---|---|---|
| reset chain, shape 1 | 0.44 | 0.54 | 0.0203 (0.217) | -0.0000 (0.000) | 0.0092 (0.131) | 0.0166 (0.135) | 0.1504 (0.412) | 0.0724 (0.342) | 0.0888 (0.394) |
| reset chain, shape 1.5 | 0.35 | 0.22 | 0.0007 (0.006) | -0.0000 (0.000) | 0.0008 (0.008) | 0.0229 (0.158) | 0.1394 (0.353) | 0.0636 (0.290) | 0.0706 (0.371) |
| reset chain, shape 2 | 0.28 | 0.07 | 0.0003 (0.004) | -0.0000 (0.000) | 0.0012 (0.021) | 0.0471 (0.240) | 0.1241 (0.291) | 0.0594 (0.247) | 0.0687 (0.380) |
| reset chain, shape 3 | 0.17 | 0.01 | 0.0005 (0.006) | 0.0000 (0.000) | 0.0110 (0.094) | 0.0681 (0.164) | 0.0942 (0.283) | 0.0409 (0.166) | 0.0801 (0.398) |
| reset chain, shape 4 | 0.10 | 0.00 | 0.0012 (0.024) | 0.0000 (0.000) | 0.0061 (0.060) | 0.0323 (0.100) | 0.0869 (0.287) | 0.0173 (0.102) | 0.1036 (0.411) |
| projective qubit | 0.33 | 0.12 | 0.0000 (0.000) | 0.0035 (0.045) | 0.0020 (0.053) | 0.0494 (0.290) | 0.1852 (0.361) | 0.0631 (0.278) | 0.0678 (0.376) |
