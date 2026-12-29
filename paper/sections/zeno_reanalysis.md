## Does the conclusion survive the original model, differences between people and other assumptions?

*Section draft. Exploratory: the data had been seen. Numbers come from `benchmarks/zeno_reanalysis_benchmark.py`. The original article could not
be opened. What is marked † is from search excerpts of it and must be checked in the full text.*

**The original model.** Yearsley and Pothos (2016) rotate a two-state system by $U = \exp(-i\sigma_x B)$, where the evidence $B$ since the last
judgement is discounted (as restated by Rossi, 2020). Judgements are imperfect measurements. This has the same sequence probabilities as our discounted
qubit without differences between people, if the measurement is a square-root POVM. Their survival formula† has no interference term, so it matches a
second reading: full collapse plus misreport. That reading is mathematically a classical hidden Markov chain. We fit both.

**Their protocol.** They fitted first judgements only and predicted survival, that is, every answer "innocent"†. We confirm their qualitative
result: their quantum model predicts survival better than their Bayesian rival, with squared error 0.022 against 0.124 (experiment 1) and 0.017
against 0.038 (experiment 2). An unsquared discount reverses this in experiment 2. We do not reproduce the size of their Bayes factors.
Other classical models do as well as theirs. The table gives the log-likelihood of the later answers, up to the first "guilty", with no parameter fitted to them.

| Model | Parameters | Exp. 1 | Exp. 2 |
|---|---|---|---|
| Original qubit, collapse + misreport | 3 | -316.6 | -371.3 |
| Original qubit, square-root POVM | 3 | -327.7 | -385.1 |
| Reset chain, no discount | 3 | -315.1 | -371.3 |
| Reset chain, discount | 4 | -334.8 | -371.2 |
| Markov switching (asking changes nothing) | 2 | -316.9 | -369.1 |
| Original Bayesian rival, our sequence version | 3 | -353.3 | -411.9 |

The discounted reset chain does badly in experiment 1: it predicts 28% survival with two judgements, against 58% observed.

**Like for like.** All models have discount and misreport. Summed AIC over both experiments, minus the best in the column:

| Model | Parameters | Whole sequence | Up to first "guilty" | Survival | Last answer |
|---|---|---|---|---|---|
| Reset chain | 5 | 0 | 7.0 | 8.0 | 7.7 |
| Same, no returns, shape 2 | 3 | - | 0 | 0.1 | - |
| Markov switching | 4 | 14.9 | 13.3 | 15.9 | 21.8 |
| Qubit, collapse + misreport | 3 | 98.3 | 0.4 | 0.1 | 0 |
| Qubit, square-root POVM | 3 | 57.1 | 5.2 | 0 | 0.4 |

On whole sequences the chain leads clearly, and in all 20 robustness cells. This is not selection: we tried 16 chain and 12 qubit variants, and the worst chain
(2359.3) beats the best qubit (2391.5). On the other outcomes the order reverses. There the qubit fits no better, but needs fewer parameters.
A classical chain with equally many parameters ties with it. The chains therefore win through what happens after the first "guilty": a rotation must keep moving
people who said "guilty" back toward "innocent" as they read more evidence of guilt. The original formula† treats such returns as negligible.

**Strength of slowing.** On whole sequences the slowing of a projective measurement (shape 2) stays rejected with misreport allowed (p ≤ 0.0025). Up to the
first "guilty", with discount and misreport, it is not (p = 0.48 and 0.49), and no slowing at all is then mildly disfavoured (p = 0.04 and 0.01, uncorrected).

**Differences between people.** Random effects on evidence sensitivity and on the response parameter, integrated numerically, were added to both classes. The estimated spread
of sensitivity was near zero in the reset chain and the discounted qubit, and pooling improved neither. For new people (10-fold cross-validation) the pooled qubit loses
0.034 nats per person to the pooled reset chain (SE 0.009, Holm p = 0.001), and 0.032 (SE 0.009, Holm p = 0.004) for the other
experiment. Against Markov switching the loss does not survive correction (Holm p = 0.07 and 0.12). In simulations the right class won in 119 of
120 data sets. A qubit spread of 0.5 was recovered (median 0.49); the second random effect was not identifiable.

**For a robot.** Thresholded at one half, held-out predictions of the next answer differ between the pooled reset chain and the pooled qubit in 0.3% of 4184 answers. Neither
beats repeating the person's last answer (90.5% correct). The difference matters for calibrated probabilities (log loss 0.280 against 0.287), not for these decisions.

**Conclusion.** The claim that whole sequences favour classical chains stands. It should not be extended to the slowing effect itself: on survival, the original model is as
good as the best chain and more economical than our general one, but nothing in it needs a quantum reading.
