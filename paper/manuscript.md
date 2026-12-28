# Whole answer sequences from a quantum Zeno experiment favour classical chains of answers

Yeshwanth Guru

*Draft. Not peer reviewed. Every number is produced by `benchmarks/repeated_judgement_paths_benchmark.py` and listed in
`benchmarks/results/repeated_judgement_paths/results.md`.*

## Abstract

Asking people for a judgement again and again can keep them from changing their minds. Yearsley and Pothos (2016) read this as a
quantum Zeno effect: each judgement is a measurement that partly collapses the state of belief. Their public data hold 940 people
who judged guilt 1 to 12 times while reading 12 pieces of evidence. We model each person's whole sequence of answers rather than
the last answer alone, and compare a weak-measurement qubit with classical models that include commitment to stated answers. Two
chains of answers fit better than the qubit in both experiments. The better one, with as many parameters as the qubit, leads by 31 and 27
AIC points; the other has two parameters and assumes that answering changes nothing. The better chain can produce a classical
Zeno effect, but the strength of slowing that a projective quantum measurement implies is rejected (p ≤ 0.0012), and no slowing at
all is compatible with the data in three of four analyses. The chains also predict the other experiment better, but person-level
paired tests of this do not survive correction. In simulations, the last answers alone could hardly
separate the best classical from the best quantum-like model with any feasible sample, whereas whole sequences need on the order of 100 people. An
optimised schedule of questions cuts that by about half. The results do not support a quantum account of these data. They do not rule
out that questions change people in some other way: a model-free test finds an effect of earlier questions at one of five points.

## 1. Introduction

In quantum models of cognition a judgement is a measurement that changes the state it reports. A sharp prediction follows: if
evidence slowly turns belief from "innocent" to "guilty", frequent judgements should slow the change, as frequent measurement slows a
quantum transition. Yearsley and Pothos (2016) tested this and concluded that they had demonstrated a quantum Zeno effect in human decisions.

Three questions remain open, to our knowledge.

1. *Is the rival strong enough?* A model in which answering changes nothing is an easy target. Classical work shows that a stated
   choice reduces sensitivity to later evidence (Bronfman et al., 2015) and favours evidence that agrees with it (Talluri et al., 2018).
   A chain in which each answer resets the evidence behaves almost exactly like a projective quantum measurement.
2. *Is the last answer enough?* The experiment recorded every judgement. The order of answers and returns to "innocent" separate
   models that agree about the last answer.
3. *Which experiment would decide?* Optimal design for telling models apart is standard (Atkinson and Fedorov, 1975;
   López-Fidalgo et al., 2007; Cavagnaro et al., 2010). We found no use of it for quantum-like against classical models of cognition. The
   closest work simulates how often such models are recovered at different sample sizes without optimising the design (Basu, 2026).

We do not claim a new design criterion, a new formalism, or the first model of any of these kinds.

## 2. Data

The data are public (CC0; Yearsley and Pothos, 2016). Two online experiments had 424 and 516 people with a usable record. Everyone
first judged the defendant innocent, then read 12 pieces of evidence and judged guilt 1, 2, 3, 4, 6 or 12 times at equal spacing, the
last after all the evidence (between subjects). Each judgement also had to be explained in writing. People rated the strength of
each piece of evidence afterwards; we use the mean ratings as evidence weights, scaled to sum to 1. We excluded nobody
beyond missing records, and repeat the main fits without the 25 people who failed a comprehension question.

## 3. Models

Let $e_m$ be the evidence between two questions. All models give the probability of a whole sequence $a_1, \dots, a_J$.

| Model | Parameters | Does answering change the person? |
|---|---|---|
| Markov switching | rates up, down | No |
| Undisturbed accumulator | drift mean and spread, noise | No |
| Commitment accumulator | + push κ toward the stated answer | Yes, classical |
| Gain-loss accumulator | + loss λ of sensitivity after each answer | Yes, classical |
| Reset chain | rate r, shape k, return b | Yes unless k = 1, classical |
| Weak-measurement qubit | rotation θ and its spread, error ε | Yes, quantum-like |
| Bounded-rotation qubit | rotation θ and its spread, error ε | Yes; not a unitary evolution |

*Reset chain.* After "innocent", evidence $e_m$ leads to "guilty" with probability $1 - \exp(-(r e_m)^k)$; after "guilty", people
return with probability $b$ at each question. With $k = 1$ questions do not slow the switch. A projective qubit is itself a chain with
$\sin^2(\theta e_m) \approx (\theta e_m)^2$ in both directions, so $k \approx 2$. The estimate of $k$ therefore measures how Zeno-like
the data are without choosing between a quantum and a classical mechanism.

*Weak-measurement qubit.* Evidence rotates a real qubit by $\theta_i e_m$, and an answer applies the Kraus operator
$\operatorname{diag}(\sqrt{1-\varepsilon}, \sqrt{\varepsilon})$ or its mirror image. This is our implementation of the kind of model
proposed by Yearsley and Pothos (2016), not a reproduction of their analysis (see Limitations).

Each model was also fitted with a discount: within a block, the $j$-th piece of evidence counts $\exp(-\beta (j-1)^2)$. Differences between
people in the accumulators and qubits were integrated out numerically. Likelihoods were checked against an independent simulation of 400,000 people for five of
the models on three schedules (largest difference in a sequence probability 0.002).

## 4. Analysis

*Test without a model.* If answering changes nothing, people randomly assigned to different schedules give "guilty" equally often at any
point, whether or not they were asked before. This is the no-signalling-in-time condition (Kofler and Brukner, 2013). We compare people
asked for the first time with people asked before, by permutation within experiments, Holm-corrected over five points.

*Fits.* Maximum likelihood and AIC; parametric bootstrap of G² for absolute fit; a likelihood-ratio test of $k = 1$.

*Prediction.* Each model fitted to one experiment predicts every person's sequence in the other. Differences in log loss are tested with
paired permutation tests, Holm-corrected over eight comparisons.

*Design.* With a share $w_s$ of people on schedule $s$, the evidence per person against a rival that is refitted as well as possible is
$D(w) = \min_\theta \sum_s w_s \mathrm{KL}(P_{\text{true}} \,\|\, P_\theta)$. We maximise the smaller of the two directions (chain true,
qubit true) over 70 schedules by cutting planes, which also bound what any other design in the set could reach.

## 5. Results

### 5.1 Does answering change people?

After six pieces of evidence, people asked for the first time answered "guilty" more often than people asked before: 0.254 against 0.141,
and 0.258 against 0.149 (pooled difference 0.111, Holm p = 0.006). The other four points showed no clear difference (Holm p ≥ 0.65).

### 5.2 Fits

AIC, each model in its better version over both experiments (d = with discount):

| Model | Parameters | Exp. 1 | Exp. 2 | Sum |
|---|---|---|---|---|
| Reset chain (d) | 4 | 1094.6 | 1243.2 | 2337.8 |
| Markov switching | 2 | 1105.1 | 1250.2 | 2355.2 |
| Weak-measurement qubit (d) | 4 | 1125.3 | 1270.2 | 2395.5 |
| Bounded-rotation qubit (d) | 4 | 1120.1 | 1292.7 | 2412.8 |
| Commitment accumulator | 4 | 1131.1 | 1285.8 | 2416.9 |
| Gain-loss accumulator | 4 | 1140.2 | 1299.5 | 2439.7 |
| Undisturbed accumulator | 3 | 1141.1 | 1307.1 | 2448.2 |

- The reset chain has the lowest AIC in both experiments, followed by Markov switching. The qubit, with the same number of
  parameters, is behind the reset chain by 30.7 and 27.0, and behind Markov switching by 20.3 and 20.0.
- Without the discount the qubit is the worst model in both experiments.
- Against the accumulators alone, the discounted qubit would have won in total. The conclusion depends on including a strong
  and simple classical rival.
- The discounted qubit's spread between people sits at its lower bound in both experiments, so it effectively uses three parameters, and
  the discount adds nothing to the reset chain in experiment 1. Counting three instead of four lowers the qubit's AIC by 2 per experiment
  and changes no conclusion.
- Slowing: without the discount $k$ = 1.09 and 1.11, compatible with no slowing (p = 0.37 and 0.23). With it, $k$ = 1.09 (p = 0.36) and
  1.39 (p = 0.016), so experiment 2 gives weak, uncorrected evidence of some slowing. $k = 2$, the projective case, is
  rejected in all four fits (p ≤ 0.0012).
- Removing people who failed a comprehension question does not change the order of these three models.
- Absolute fit: experiment 1 is not fully described by the reset chain (p = 0.010), Markov switching (p = 0.002) or the
  qubit (p = 0.002); in experiment 2 none is rejected (p = 0.55, 0.18, 0.07).

### 5.3 Predicting the other experiment

The reset chain has the lowest log loss in both directions, and Markov switching the second lowest. The qubit loses to the reset chain by 0.029 and 0.033 per
person (unadjusted p = 0.028 and 0.080; Holm p = 0.20 and 0.48). The direction agrees with the fits, but this test does not
establish it.

### 5.4 Differences between people

Letting commitment strength differ between people improves the log-likelihood by 1.5 and 0.3 for one more parameter, which AIC does not
clearly reward. One short
sequence per person says little about how strongly that person is changed by being asked.

### 5.5 Can the design tell the models apart? (simulated)

Repeating experiment 2 with whole sequences, 24 times for each of the seven models as the truth, AIC never chose a quantum-like or
collapse model when a classical one was true, or the reverse (0 of 168). Exact recovery was 24 of 24 for the
weak-measurement and bounded-rotation qubits, 23 for Markov switching (the control in which nothing disturbs the person), 21 for the
undisturbed accumulator, 20 for the reset chain, 19 for commitment and 15 for gain loss. The last two are often taken for each other, so this design
cannot say which kind of classical disturbance acts.

Take the reset chain and the qubit as fitted to experiment 2. In the original design, the last answers alone give less than
0.00002 nats per person in either direction: more than 300,000 people would be needed to identify the right model with 90%
probability. Six proportions can be matched by either model. The whole sequences from the same people give 0.027 to 0.046 nats, or about 75
to 135 people. The optimised design gives 0.049 to 0.073 nats, or about 40 to 65 people, and no design in the candidate set
can improve its smaller direction by more than 5% (a bound that holds if every refit found the closest rival model):

| Ask after piece | Share of people |
|---|---|
| 5, 6, 12 | 56% |
| every piece | 24% |
| 10, 11, 12 | 20% |

It places two questions close together, where a rotation predicts almost no switching and a constant rate does not. Refitting both models to
100 simulated studies per cell gave the correct model this often:

| People | Original, chain true | Original, qubit true | Optimised, chain true | Optimised, qubit true |
|---|---|---|---|---|
| 50 | 84% | 63% | 86% | 81% |
| 100 | 93% | 75% | 97% | 93% |
| 200 | 100% | 94% | 100% | 100% |
| 400 | 98% | 100% | 100% | 100% |

The approximation is optimistic when the qubit is true: with the original design it gives 135 people for 90%, while the simulation gave 75% at
100 people and 94% at 200.

### 5.6 What this means for a robot that asks (simulated)

A robot that values a question only for its information will ask too often if asking lowers willingness. With a 30% chance that asking turns
a "yes" into a "no", including the change lowers mean cost from 0.898 to 0.810 and changes 16% of decisions; with a 10% chance, from
0.688 to 0.680. The change must be known. When it is estimated from a trial of 40 people, planning with a true 10% effect is on
average worse than ignoring it, and it pays only from about 400 people. The decision rule is classical, and planning with the effect of
asking on trust has been done (Mangalindan et al., 2025). Here it shows how large an effect must be to matter.

## 6. Discussion

With every answer in the likelihood, two simple chains, neither with more parameters, describe the data better than a quantum-like
model. The
gain comes from two features. People switch at a nearly constant rate per unit of evidence, while a rotation implies a slow start in
every block. And returns to "innocent" happen about as often at every question, which may be a small response wobble.

The model-free test still finds one point at which earlier questions matter, and the best chains miss some structure in experiment 1. So we do
not conclude that asking is harmless, only that the quantum account of how it acts is not supported here.

**Limitations.**

1. The analysis is exploratory. We looked at the data before fixing the test and the models, and the two chains were added after the discounted qubit
   had beaten the accumulators. The result needs a preregistered replication.
2. Our qubit is not the authors' exact model. Their outcome measure (their data file also codes
   whether a person ever changed their mind), error model and exclusions must be compared with ours before this is read
   as a reanalysis of their conclusion.
3. Every judgement was explained in writing, so the effect of judging cannot be separated from that of justifying.
4. The chains treat people as alike; other classical or quantum-like models may do better.
5. The optimal design depends on the assumed parameters.

## 7. Conclusion

Before a slowing of opinion change is read as a quantum effect, whole answer sequences should be compared with classical chains of answers.
In the public data the chains are favoured. The tools to repeat the comparison and to plan a decisive study are in the open-source library.

## Data and code

`quantum_mind.families.dynamics.paths` (models, test), `quantum_mind.study.discrimination` (design),
`quantum_mind.applications.reactive_asking`, `quantum_mind.data.zeno_judgements` (data, CC0).

## References

- Atkinson, A. C., & Fedorov, V. V. (1975). The design of experiments for discriminating between two rival models. *Biometrika*, 62(1), 57-70. https://doi.org/10.1093/biomet/62.1.57
- Basu, A. (2026). Quantum-like spatial decision dynamics: A falsifiable model of cue-order effects in immersive navigation with implications for human-quantum computer interaction. arXiv:2610.07336.
- Bronfman, Z., Brezis, N., Moran, R., Tsetsos, K., Donner, T., & Usher, M. (2015). Decisions reduce sensitivity to subsequent information. *Proceedings of the Royal Society B*, 282(1810), 20150228. https://doi.org/10.1098/rspb.2015.0228
- Cavagnaro, D., Myung, J., Pitt, M., & Kujala, J. (2010). Adaptive design optimization: A mutual information-based approach to model discrimination in cognitive science. *Neural Computation*, 22(4), 887-905. https://doi.org/10.1162/neco.2009.02-09-959
- Kofler, J., & Brukner, Č. (2013). Condition for macroscopic realism beyond the Leggett-Garg inequalities. *Physical Review A*, 87(5), 052115. https://doi.org/10.1103/PhysRevA.87.052115
- López-Fidalgo, J., Tommasi, C., & Trandafir, P. (2007). An optimal experimental design criterion for discriminating between non-normal models. *Journal of the Royal Statistical Society B*, 69(2), 231-242. https://doi.org/10.1111/j.1467-9868.2007.00586.x
- Mangalindan, D. H., Rovira, E., & Srivastava, V. (2025). When to seek help: Trust-aware assistance seeking in human-supervised autonomy. arXiv:2410.20496.
- Talluri, B., Urai, A., Tsetsos, K., Usher, M., & Donner, T. (2018). Confirmation bias through selective overweighting of choice-consistent evidence. *Current Biology*, 28(19), 3128-3135. https://doi.org/10.1016/j.cub.2018.07.052
- Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. *Proceedings of the Royal Society B*, 283(1828), 20160291. https://doi.org/10.1098/rspb.2016.0291
