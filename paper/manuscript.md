# When do quantum-like models and quantum algorithms help a robot? Three tests against strong classical rivals

Yeshwanth Guru

*Draft, not peer reviewed. All analyses of human data are exploratory. Every number comes from a stored benchmark result (see Data and code).*

## Abstract

Quantum probability is used to model human judgement, and quantum algorithms are proposed for planning. Robots that work with people could
use both. We ask when a quantum-like model or a quantum algorithm beats an equally strong classical one, and whether the difference matters for a
robot's decision. The tests use the open-source library Quantum Mind, which aims to report every model next to a classical rival, an ablation and a control.
*Judgement:* we re-analyse public data in which 940 people judged guilt 1 to 12 times, reported as a quantum Zeno effect. We reproduce the
published result, and show that its formula leaves out a leading interference term: what was tested is almost exactly a classical
hidden Markov chain. The stated quantum model, computed exactly, predicts the main outcome less well, though still better than the published rival. On whole
answer sequences, which the original model was not meant to cover beyond the first "guilty", a classical chain leads the better quantum model by 43 AIC points in total (clearly in
the first experiment, uncertainly in the second), but the planned main test, prediction of new people, is not significant. On the published
outcome, a classical chain with equally many parameters ties. We then compare whole classes: over 12 questions, the nearest of *all* classical minds with two internal states is so close to the fitted quantum model
that naming the right one would take about 360 people with the parameters of one experiment and 1,050 with those of the other, against 64 and 73 in the data. A judgement with stronger evidence between questions could decide with far fewer.
*Asking:* for simulated people with parameters fitted to the real ones, a robot that plans its questions with the wrong one of these two models loses 0.003 to 0.004 of the cost of a serious
error, against 0.002 to 0.003 with the right one; on held-out answers of 775 real people the two lead to decisions whose average cost is equivalent within our margin of 0.02 (difference 0.0043, 95% interval
−0.0005 to 0.0093). *Planning:* in simulation with 256 evaluated plans
per solver, depth-2 QAOA with a penalty does worse than random valid plans at the planned tuning effort, and within 0.03 of them on three of four problems after five times that effort; QAOA that keeps the constraints does much better, but annealing or exact search matches or beats it on every problem, and exact search
solves every instance (median time below 1 ms). We find no case here that needs a quantum explanation or a quantum computer. The choice of rival, outcome and
accounting shaped the verdict in each test.

## 1. Introduction

"Quantum" enters robotics in two unrelated ways. Quantum-like models describe human judgement with the probability rules of quantum theory, without
claiming that the brain is a quantum system (Busemeyer and Bruza, 2012; Pothos and Busemeyer, 2013). Quantum algorithms such as QAOA (Farhi et al., 2014) are
proposed for the combinatorial problems of robot planning. In both cases a claim of benefit is a comparison, and a comparison is as good as the rival.

We put one question to both: **when does the quantum-like model or quantum algorithm beat an equally strong classical one, and does the difference matter
for a robot's decision?** Three studies follow the path from a person to a plan:

1. *Judgement.* Does being asked repeatedly change people in the way a quantum measurement would (Section 3)?
2. *Asking.* If a robot uses the wrong model of the person to decide when to ask, what does it lose (Section 4)?
3. *Planning.* Given the same number of evaluated plans, does QAOA find better robot plans than classical methods (Section 5)?

**Contributions.** (a) A reproduction (Bayes factors within a factor of 1.6) and re-analysis of a published quantum Zeno effect in judgement, including an interference
term that its survival formula omits, and a comparison on whole answer sequences. (b) A measurement of what a robot loses by planning with the wrong
one of several human models fitted to the same real data. (c) Paired effect sizes, on four robot problems, of evaluation choices that make QAOA look better or worse. (d) A test of whole classes, not named models: how much classical memory imitates
a quantum-like model of a person, with the number of people needed to tell. The idea and the bounds we check against come from physics (Budroni et al., 2019; Vieira and Budroni, 2022); its use on human answers is, as far as we know, new. (e) An
open library in which these comparisons can be repeated. Close work exists on each side: the sensitivity of reward inference to wrong human models (Hong et al., 2022), and
constrained QAOA compared with uniform sampling of valid solutions (Onah et al., 2025). We are not aware of earlier work that does (a) to (d) on these problems, but our search was limited. We claim no
new formalism, no new algorithm, no quantum advantage, and no evidence from people interacting with a robot.

## 2. Approach

The library Quantum Mind (Python, Apache-2.0) holds quantum-like and classical models of judgement, belief filters, decision rules for asking and
acting, optimisation problems with quantum and classical solvers, and simulated sensing and control. The aim is to report each model with a classical rival
of comparable size, an ablation that removes the feature of interest, a control in which it should not help, and paired tests with Holm correction. Table 1 shows other results; the dialogue study has
no ablation, and the p values of the sensor study are not corrected. The rest of the paper treats the three studies.

**Table 1.** Selected other results in the library.

| Question | Data | Result |
|---|---|---|
| Question order in privacy judgements | Real, 96 people | No order effect detectable; the order-free Bayes model has the lowest AIC and BIC |
| Intent from dialogue context (density-matrix filter) | Real, MultiWOZ 2.2 | Beats a Bayes filter (log loss 1.076 against 1.158); loses to logistic regression (1.047) and a small neural network (0.989) that see the same turns |
| The same filter, synthetic task with a context effect | Simulated | Beats the Bayes filter with 1,000 training sequences and loses with 60; the ablation without coherence does as well (cost 0.202 and 0.202) |
| Quantum-like hand-over rule with hand-set weights | Simulated | Cost 1.57 per decision against 0.85 for a fitted classical rule |
| Quantum accelerometer fused with a MEMS sensor | Simulated, assumed noise | Position error 10.0 m against 339.7 m with MEMS alone after 300 s without fixes; no detectable benefit if the quantum sensor's bias is as unstable (297 m against 340 m, p = 0.51) |

The last row is a different kind of claim: a better sensor, not a quantum computation or a quantum-like mind.

## 3. Judgement: is there a quantum Zeno effect?

### 3.1 Data

Yearsley and Pothos (2016) ran two online experiments (data CC0; 424 and 516 people with a usable record). We use the people who first judged a murder suspect innocent, as the authors did. They then read 12
weak pieces of evidence of guilt, and judged guilt 1, 2, 3, 4, 6 or 12 times at equal spacing, the last time after all the evidence (between subjects). If a
judgement is a measurement that resets the state of belief, frequent judgements should slow the change to "guilty", as frequent measurement slows a quantum
transition (Misra and Sudarshan, 1977). The authors report this effect.

The evidence was shown in four blocks of fixed order; the order within blocks was random and was not recorded. As in the article, each piece has the mean rated strength of its block. The public
spreadsheet lists the evidence alphabetically, not in reading order; we use the order of the article's Table S1.
An earlier run of ours used the alphabetical order; all analyses here and in Section 4 were repeated.

### 3.2 The published model, and what was tested

A two-state system starts in "innocent" $|I\rangle$ and evidence rotates it, $U = \exp(-i\sigma_x B)$, where $B$ sums the evidence since the last judgement with a discount
$e^{-\beta (j-1)^2}$ for the $j$-th piece. Judgements are imperfect: "innocent" has the operator $E_I = (1-\epsilon)|I\rangle\langle I| + \epsilon |G\rangle\langle G|$ and changes the state by
$\sqrt{E_I}$. The probability of answering "innocent" every time ("survival") is then

$$(1-\epsilon)\,\Big\| \prod_i \sqrt{E_I}\, e^{-i\sigma_x B_i} |I\rangle \Big\|^2 .$$

The authors approximate this by two terms (their eq. 3), arguing that $\epsilon$ and $\sin^2 B$ are small, and compare it with a classical rival in which judging changes nothing (eq. 4). Parameters come from first
judgements only, so survival is predicted, not fitted.

**An omitted term.** For two judgements the exact expression is $(1-\epsilon)^2 \left[\sqrt{1-\epsilon}\,c_1 c_2 - \sqrt{\epsilon}\, s_1 s_2\right]^2 + \epsilon(1-\epsilon)\left[\sqrt{1-\epsilon}\,c_1 s_2 + \sqrt{\epsilon}\,s_1 c_2\right]^2$, with
$c_i = \cos B_i$ and $s_i = \sin B_i$. Its leading interference term is $-2(1-\epsilon)^{5/2}\sqrt{\epsilon}\; c_1 c_2 s_1 s_2$, of order $\sqrt{\epsilon}$, larger than the term of order
$\epsilon$ that is kept; at the published $\epsilon = 0.03$, $\sqrt{\epsilon} = 0.17$. Without interference the model is a two-state chain that switches with probability $\sin^2 B_i$ and is misreported with probability
$\epsilon$: a classical hidden Markov chain. Eq. 3 consists of its two leading terms when $\epsilon$ and $\sin^2 B_i$ are both small; at the published parameters
the two survival curves differ by less than 0.002.

**Table 2.** Published tests at the published parameters (real data). Bayes factors against eq. 4, computed as in the article. "Exact" means their eq. S5
without the approximation for small $\epsilon$ and small angles. Like the article, it keeps only the share $1-\epsilon$ whose first "innocent" was meant,
and drops the rest; the likelihood fits below start everyone in $|I\rangle$ instead.

| | Exp. 1, six schedules | Exp. 2, six schedules | Exp. 1, after each of 12 | Exp. 2, after each of 12 |
|---|---|---|---|---|
| As published | 3.4 × 10⁵ | 3.2 × 10³ | 8.2 × 10⁹ | 1.3 × 10⁹ |
| Eq. 3, our computation | 5.0 × 10⁵ | 3.5 × 10³ | 1.2 × 10¹⁰ | 1.9 × 10⁹ |
| Classical hidden chain, all terms | 5.7 × 10⁵ | 3.4 × 10³ | 1.2 × 10¹⁰ | 1.9 × 10⁹ |
| Stated quantum model, exact | 1.1 × 10³ | 1.9 × 10² | 7.0 × 10⁸ | 3.8 × 10¹⁰ |

We reproduce the published values within a factor of 1.6; the published parameters are rounded. The formula and the classical hidden chain agree closely. The stated quantum model is still far
better than eq. 4, but on the main test it is less accurate than the formula that stood in for it (Figure 1). In one of the four tests it is more accurate.

![Survival against number of judgements](figures/survival.png)

**Figure 1.** Share of people who never answered "guilty", with predictions at the published parameters. The omitted interference term is the gap between blue and orange.

So the published evidence supports *a reset of the evidence at each judgement* over a model in which judging changes nothing and errors accumulate. It does not
single out a quantum mechanism. The authors note that a memory of earlier judgements could be added to a classical model, but call this ad hoc and in need of fine
tuning, and do not pursue it.

### 3.3 Rivals and whole sequences

The experiment recorded every answer. We model the whole sequence $a_1,\dots,a_J$ with:

- *Markov switching*: people move between "innocent" and "guilty" at constant rates per unit of evidence; without a discount, asking changes nothing.
- *Reset chain*: after "innocent", evidence $e$ leads to "guilty" with probability $1-\exp(-(re)^k)$; after "guilty", people return with probability $b$ per question. With $k=1$ and no discount asking does not slow the
  switch; a projective qubit has $k \approx 2$ for small angles.
- *Qubit*, in two versions: the stated model (square-root measurement) and full collapse plus misreport.
- Accumulators in which a stated answer changes nothing, pushes the belief toward it, or lowers the sensitivity to later evidence (Bronfman et al., 2015; compare Talluri et al., 2018), and a sequence version of the published classical rival.

All may have a discount; all but the accumulators may have misreport. Fits are by maximum likelihood.

**Table 3.** Like for like: the chains and the qubits, all with discount and misreport (real data). AIC summed over both experiments, minus the best in the column.

| Model | Parameters | Whole sequence | Up to first "guilty" | Survival | Last answer |
|---|---|---|---|---|---|
| Reset chain | 5 | **0** | 7.9 | 8.0 | 7.9 |
| Reset chain, $k = 2$ | 4 | 22.3 | 3.9 | 4.1 | 4.0 |
| Reset chain, $k = 2$, no returns | 3 | 81.8 | **0** | 0.1 | **0** |
| Markov switching | 4 | 18.8 | 17.3 | 15.8 | 21.9 |
| Qubit, stated model | 3 | 43.0 | 3.4 | **0** | 0.4 |
| Qubit, full collapse + misreport | 3 | 80.5 | 0.0 | 0.1 | 0.4 |

- **Whole sequences favour the classical chains**, in all 20 robustness checks (evidence weights, misreport, discount form, exclusions, leaving out any group). The smallest margin is 12.8, without the 12-judgement group. The
  result is not a choice among variants: the worst of 16 chain variants (AIC 2357.0) is ahead of the best of 12 qubit variants (2370.8).
- Resampling people, the lead over the better qubit is 27.5 (95% interval 11.1 to 54.9) in experiment 1 and 15.5 (−0.6 to 39.0) in experiment 2.
  For Markov switching the lead is uncertain in both (intervals −2.6 to 50.2 and −17.7 to 32.1).
- **On the published outcome there is no such lead.** The qubit fits no better but uses fewer parameters, and a classical chain with the same number of parameters ties with it.
  This holds with misreport and a discount allowed. Without misreport the chain leads on survival too, by 5 to 27 points, and without a discount by 14.
  We added this chain after seeing that the qubit's lead equalled its smaller number of parameters. It is the small-angle form of the full-collapse qubit, so a tie is expected: the point is that a classical reading exists.
- **The qubit beats the other classical models**: the accumulators (summed AIC 2406 or more, without misreport) and the sequence version of the published rival (2381 at best), against 2371.
- **Interference helps the qubit on whole sequences**, by 37.6 points at equal parameters, but not enough to reach the chains.
- The difference arises after the first "guilty". A rotation must carry people who said "guilty" back toward "innocent" as they read more evidence of guilt. The authors excluded this
  part on purpose: their unitary dynamics were meant for states far from "guilty". Our result shows a limit of that model, not an error in their use of it.

*Prediction.* Our planned primary comparison was the prediction of new people of the same experiment. There the qubit (stated model, with differences between people) loses 0.021 nats per person to the reset chain, which is not
significant after correction (Holm p = 0.21). For the other experiment it loses 0.024 (SE 0.009, Holm p = 0.047, borderline). Under the decision rule of our plan, the earlier conclusion that the chains fit better is *weakened*: it holds for whole sequences only. Against Markov switching neither difference survives correction (Holm p ≥ 0.69).

*Strength of slowing.* The answer depends on the assumptions. On whole sequences the projective value $k = 2$ is rejected in experiment 1 in all four analyses (p < 10⁻⁵), and in experiment 2 only weakly once a discount is allowed (p = 0.018 and 0.034).
No slowing ($k = 1$) is not rejected in experiment 1 (p = 0.09 to 0.25), and in experiment 2 only with a discount (p = 0.005 and 0.003). Up to the first "guilty", with both discount and misreport, $k = 2$ is compatible with the data (p = 0.92 and 0.88) and
no slowing is disfavoured (p = 0.029 and 0.003); in the other six analyses $k = 2$ is rejected (p ≤ 0.044). These p values are uncorrected.

*Absolute fit.* In experiment 1 no tested model fits fully (parametric bootstrap, 400 samples: p = 0.015 for the reset chain and 0.005 for Markov switching, both without misreport, and p ≤ 0.0025 for the stated qubit with differences between people). In
experiment 2 none is rejected. The versions of the chains in Table 3 were not tested. Sections 3.5 and 4 use the versions tested here; the qubit is 43 AIC points behind the reset chain in this comparison too.

### 3.4 Does asking change people at all?

If not, people assigned to different schedules should answer "guilty" equally often at any point, whether asked before or not (no signalling in time; Kofler and Brukner, 2013). After six pieces of
evidence, people asked for the first time said "guilty" more often than people asked before (0.254 against 0.141, and 0.258 against 0.149; Holm p = 0.006). The other four points showed no clear
difference (Holm p ≥ 0.65). So there is some effect of asking, whatever its mechanism, but none
is visible after all 12 pieces (p = 0.37). This assumes random assignment to schedules and exclusions that do not depend on the schedule. "Asking" here includes writing a justification.

### 3.5 Which experiment would decide? (simulated)

Take the reset chain and the qubit as fitted to experiment 2. From last answers alone, more than 300,000 people would be needed to name the right one with 90% probability; six proportions can be
matched by either. The whole sequences of the same people reduce this to about 140 (85 with the parameters of experiment 1). A design optimised over 70 schedules (questions after pieces 6, 7 and 12 for 68% of people, after every piece for
19%, after 10, 11 and 12 for 13%) needs about 50 to 70 (40 to 60 with the parameters of experiment 1), and no design in the set can improve its smaller direction by more than 5%. In simulated studies with both models refitted, 100 people gave the right answer
in 97 and 90 of 100 studies with this design, and 87 of 100 in either case with the original one. The design depends on the assumed parameters.

### 3.6 Could any simple classical mind give the same answers?

So far we compared named models. A quantum-like model could lose to one of them and still do something that no simple classical mind can do. In physics, sequences of answers from one system are called non-classical when a classical
system with the same number of distinguishable states cannot produce them, however much each measurement disturbs it (Budroni et al., 2019; Vieira and Budroni, 2022). We apply this to people. The same question is asked $L$ times with equal
evidence in between. A *classical mind with $d$ states* has any start distribution and any probabilities of answering and changing state at each question. At equal spacing, the reset chain and Markov switching are special cases with $d = 2$. *Any qubit*
has any start state and any quantum measurement with two outcomes, and contains every classical mind with two states. Our search reproduces the published classical limits. It is local, so distances are upper bounds.

**The fitted qubit is nearly classical (exact calculation).** Table 4 gives the number of people needed to name the qubit rather than its best imitation with 90% probability.

**Table 4.** People needed to tell the stated qubit, as fitted to each experiment, from the nearest classical mind (12 questions).

| Classical states | Exp. 1 | Exp. 2 |
|---|---|---|
| 1 | 8 | 7 |
| 2 | 357 | 1,054 |
| 3 | 3,590 | 13,130 |

We had fixed 1,000 people as the line beyond which the model's success says nothing about more than two classical states. Experiment 2 is just beyond it, experiment 1 is not. Full collapse, the control, is imitated exactly by two states.

**Real people.** We compared any qubit with any two-state classical mind in the six groups with 12, 6 or 4 judgements (parametric bootstrap). In the main groups, with 12 judgements, the qubit gains 0.7 and 0.4 in log-likelihood (p = 0.73 and 0.55). No group is
significant after correction. The smallest p is 0.010 (Holm 0.060), in experiment 2 with 4 judgements; there a classical mind with three states gains more (4.5) than any qubit (1.9). For people in the other experiment, 12 judgements, the qubit and two classical
states predict equally well (difference −0.003 nats per person, SE 0.004, p = 0.39), and both, like simply repeating the last answer, get 3.9% of next answers wrong.

**What this can and cannot show (simulated).** With 73 people the test would notice the fitted qubit in only 5% to 11% of studies, about as often as when two classical states are true (10%), and in 24% to 34% with 1,000. So the data do not exclude it. The qubit that is
hardest to imitate among those we tried (rotation 0.8 per question, error 0.1) was noticed in all of 100 studies with 73 people: if people had been like that, it would have shown.

**A better experiment.** The fitted rotation is about 0.1 per question. At four times that, with a judgement error of 0.1, about 4 people asked 12 times would tell such a qubit from every two-state classical mind; at twice that, 18. An experiment on
quantum-like judgement should therefore put much stronger evidence between questions. This gives the numbers for the model, not a promise about people: stronger evidence may also change how they answer. A gain over two states would still have to survive three.

## 4. Asking: what does the wrong model cost a robot?

### 4.1 Task

Better fit matters to a robot only if it leads to better actions, and the two can part ways (Milli and Dragan, 2019; Lambert et al., 2020). A person reads the 12 pieces of evidence. The robot may ask after pieces 2, 4, 6, 8 and 10, and must commit to
"yes" or "no" before the person's last answer, which decides whether it was right. Questions, delay and wrong commitments cost something. We use all 48 combinations of a cost grid and a threshold for practical relevance of 0.02 (the worst error costs 1). Grid, threshold and
tests were fixed before any decision result was computed; the data had been seen. After the first run we added starts to the optimiser and two reference rules, and repeated everything. Policies are exact (dynamic programming over all histories).

### 4.2 Simulated people with parameters from real people

Models were fitted to 120 bootstrap samples of the real data, and the planner's sample was never the one that defines the person, although both come from the same participants.

**Table 5.** Regret (simulated people): expected cost above that of a robot that knows the person (mean, 5th to 95th percentile).

| Planner | People follow the qubit | People follow the reset chain |
|---|---|---|
| Qubit | 0.0027 (0.0000 to 0.0101) | 0.0029 (0.0006 to 0.0091) |
| Reset chain | 0.0043 (0.0014 to 0.0151) | 0.0017 (0.0000 to 0.0068) |
| Markov switching | 0.0042 (0.0008 to 0.0131) | 0.0030 (0.0007 to 0.0081) |
| Rule learnt without a model | 0.053 (0.029 to 0.084) | 0.040 (0.025 to 0.062) |
| Never ask | 0.082 (0.041 to 0.139) | 0.085 (0.047 to 0.136) |

![Regret by planner](figures/regret.png)

**Figure 2.** Regret by planner (simulated). Lines: 5th to 95th percentile.

Compared with planning with the right family and estimated parameters, the wrong family costs 0.0017 more (95% interval −0.0022 to 0.0053) or 0.0012 (−0.0021 to 0.0045), although the planners differ in some action for about 28% of people. The loss is
concentrated in situations where both errors are equally bad and waiting is expensive: there it reaches 0.026, above the threshold, but the right family then also loses up to 0.025. A rule learnt without any model loses much more when the robot chooses its
own schedule, partly because it can only copy schedules that were tried.

### 4.3 Real people

Each model was fitted to one experiment and committed, answer by answer, for the 775 people of the other who were asked at least twice.

**Table 6.** Average cost of commitments (real answers, our costs). Equivalence was tested with 90% intervals; the fitted models are held fixed.

| Planner | Cost | Difference from reset chain (95% interval) | Holm p | Within ±0.02 |
|---|---|---|---|---|
| Reset chain | 0.1778 | | | |
| Qubit | 0.1821 | +0.0043 (−0.0005 to 0.0093) | 0.49 | yes |
| Qubit without coherence (ablation) | 0.1863 | +0.0085 (0.0030 to 0.0144) | 0.030 | yes |
| Markov switching | 0.1798 | +0.0020 (0.0004 to 0.0036) | 0.13 | yes |
| Rule learnt without a model | 0.1780 | +0.0002 (−0.0019 to 0.0025) | 1.00 | yes |
| Never ask | 0.2059 | +0.0281 (0.0208 to 0.0356) | 0.001 | no |
| Ask once, halfway | 0.3166 | +0.1388 (0.1239 to 0.1540) | 0.001 | no |

The qubit's decisions cost the same as the chain's within 0.02, although they differ in 12% of cases; the interval does not support equivalence within 0.005. With refitting, the 95% intervals are −0.0015 to 0.0090 for the qubit and −0.0037 to 0.0040 for Markov switching. On a schedule that was recorded, the rule without a model is as good as any model. Whether and when to ask matters more than the model: the two fixed rules are the only ones that are
not equivalent.

*If the robot also chooses the number of questions* (planned as secondary, with low power expected), the point estimate favours the qubit: its average cost is 0.1426 against 0.1497 for the reset chain, a difference of −0.0072 (95% interval
−0.0149 to 0.0011). The rule without a model does worse than the chain here (+0.0142, 0.0014 to 0.0268).

*When could the model matter?* With hand-set simulated people, a model that ignores the effect of asking loses up to 0.13 in single situations, and the qubit up to 0.22 when asking speeds the change instead of slowing it. With few people to learn from, the simple Markov model does best: with 30 simulated people its regret is 0.004 to 0.006, against 0.019 to
0.020 for the true family.

*A bound.* Regret is at most the cost range times the total variation distance between person and model under the two policies, the standard argument behind the simulation lemma (Kearns and Singh, 2002; Lobel and Parr, 2024). It held in all 184,320 checks but is far too loose to certify a planner.

## 5. Planning: QAOA at an equal budget (simulated)

### 5.1 Set-up

Four robot problems with 16 to 18 qubits and 729 to 1,820 valid plans: task allocation (3 robots, 6 tasks), grasp selection (4 of 16), slot scheduling (6 robots, 3 slots), and choosing when to use a quantum accelerometer (4 of 16 slots). Every solver has 256
evaluations: one circuit shot, one annealing move or one branch-and-bound node counts as one, and training shots are charged. Every tuned solver had 200 tuning trials on 8 separate instances. We report the chance of returning an exact optimum over 30
test instances, from exact simulation. QAOA with a penalty mixes over all bit strings; the constraint-preserving version (Hadfield et al., 2019) starts from and stays in the valid plans. The protocol was fixed before the test instances were run; seven deviations are listed in it. All QAOA rows
use depth 2; depths 1 and 3 are in the stored results.

### 5.2 Results

**Table 7.** Chance of finding the optimum with 256 evaluations.

| Solver | Allocation | Grasps | Slots | Sensor |
|---|---|---|---|---|
| Random valid plans | 0.30 | 0.13 | 0.96 | 0.14 |
| QAOA with penalty | 0.09 | 0.05 | 0.78 | 0.06 |
| Same, five times the tuning (post hoc) | 0.31 | 0.09 | 0.93 | 0.16 |
| QAOA keeping constraints, angles tuned offline | 1.00 | 1.00 | 1.00 | 0.74 |
| Same, trained on the instance | 0.65 | 0.22 | 1.00 | 0.51 |
| Annealing on valid plans | 0.99 | 0.89 | 0.99 | 0.98 |
| Branch and bound (median nodes to proof) | 1.00 (24) | 1.00 (54) | 1.00 (61) | 1.00 (64) |

![Chance of the best plan against budget](figures/budget.png)

**Figure 3.** Chance of the best plan against the number of evaluated plans. Parameters were tuned for 256 evaluations. Branch and bound and the priced greedy method, which match or beat QAOA in some cases at small budgets, are not drawn.

- *QAOA with a penalty* beat uniformly random bit strings in every problem, the planned test (+0.05 to +0.75), but was worse than random valid plans (−0.08 to −0.20; comparison added after the run). With depth 3, or five times the tuning, it was about level with random valid plans except on grasps.
- *QAOA that keeps the constraints* was far better than random valid plans on three problems (+0.04 on slots, where random plans already reach 0.96), and better than its own ablation with random angles. Against annealing on valid plans it was ahead on grasps (+0.11 [0.08, 0.15]), behind on the sensor problem (−0.24 [−0.32, −0.16]) and within 0.02 on the others.
- *With 32 evaluations* it led annealing by 0.22 to 0.60. This lead depends on the price of a sample: a shot counts as one evaluation although its circuit uses every cost term twice. A randomised greedy method priced in the same way was level on allocation (+0.01 [−0.01, 0.04]), ahead on grasps (−0.17 [−0.24, −0.10]) and behind on slots (+0.05) and
  sensor (+0.23). On those two problems QAOA led every classical method we ran at 32 evaluations; its lead over branch and bound there is not significant after correction.
- *Exact search* proved every optimum with at most 168 nodes, in 0.1 to 0.4 ms at the median.
- *Noise.* In a simple noise model with a two-qubit error of 0.5% and a read-out error of 1%, the constraint-preserving version fell below random valid plans on grasps and the sensor problem.
- *For the robot.* On the sensor problem, random valid plans gave a position error of 11.407 m against 11.399 m for QAOA and annealing. Replacing the exact objective by a quadratic one costs more (0.023 m) than the choice among these solvers.

### 5.3 How evaluation choices change the verdict

**Table 8.** Change in the apparent lead of QAOA when one choice is changed: 6 of the 11 choices studied, the rest are in the stored results (positive flatters QAOA; intervals in the stored results; † not significant after Holm correction).

| Choice | Allocation | Grasps | Slots | Sensor |
|---|---|---|---|---|
| Training shots not counted | +0.35 | +0.77 | +0.00† | +0.10† |
| Rival: library-default bit-flip annealing instead of tuned annealing on valid plans | +0.99 | +0.89 | +0.91 | +0.98 |
| One default penalty for all solvers | +0.42 | +0.02 | +0.49 | +0.17 |
| Best of ten repeats | +0.35 | +0.56 | +0.00† | +0.41 |
| Circuit cost not priced (32 evaluations) | +0.47 | +0.95 | +0.42 | +0.18 |
| Only the final read-out scored | −0.22 | −0.07 | −0.02† | −0.18 |

The second row includes the default annealer of our own library, which found almost no optimum at this budget. An approximation ratio on the penalised energy range gave penalty QAOA 0.86 to 0.97, but uniformly random bits scored 0.75 to 0.86. Not every suspicion was confirmed: reporting only valid
runs, which we expected to flatter, changed nothing for the best of 256 shots (for a single shot it hides 0.28 to 0.53 of the loss, a post hoc result). Unequal effort (Bucher et al., 2024), random controls (Sharma and Lau, 2026) and per-shot reporting (Dolzhkov et al., 2026) have been studied before, mostly on other problems; constraint-preserving QAOA has been
applied to drone assignment (Bang et al., 2026).

## 6. Discussion

**The same three choices decided each test.**

1. *The rival.* The Zeno effect was shown against a model in which asking changes nothing and errors pile up. Against a chain that resets, the lead vanishes. QAOA looks excellent against a default annealer; at 256 evaluations a tuned one, a priced greedy method or exact search matches or beats it.
2. *The outcome.* Survival, last answers and whole sequences rank the same models differently. Reporting only one of them, in either direction, would mislead; an earlier draft of this work overstated the classical lead for this reason.
3. *What counts as a difference.* Models separated by 43 AIC points led to decisions whose average cost was equivalent within 0.02.

**For quantum cognition.** A quantum-like model can be a compact description: with three parameters it matches the published outcome as well as anything we tried. That is worth having. Evidence for a *quantum* mechanism needs a prediction that depends on interference and that no classical mind
with little memory can make (Section 3.6). In these data, restoring the interference made the main published prediction worse at the published parameters, made no difference when survival was fitted, and improved the fit to whole sequences by 38 AIC points, although a classical chain still fitted better.

**For robots.** Given data like these, use any reasonable model of the person, prefer a simple one when data are few, and spend effort on asking at the right time. We found no planning problem here that calls for QAOA.

**Limitations.**

1. The human data had been analysed by us before; the chains were added after a qubit had beaten the accumulators. A preregistered replication is needed, with the design of Section 3.5 to separate the named models or that of Section 3.6 to separate the classes.
2. Nobody interacted with a robot. The people judged guilt in a story, had to justify each answer in writing, and were recruited online. Costs in Section 4 are ours.
3. We used the accepted manuscript of the original article, not the publisher's version. Published parameters are rounded, and the within-block order of evidence is unknown.
4. The classical models are descriptive. We do not claim that people reset their evidence, only that this description is not beaten.
5. The quantum computations are simulations of sizes that can be enumerated. They say nothing about larger problems, asymptotic behaviour or hardware run time.
6. Differences between people could be estimated only weakly from one short sequence each.
7. The plans of Sections 3 to 5 were written before the results they govern, but they entered the public repository together with those results. Their timing rests on our word; none was registered with a third party.
8. In Section 4.3 the strength of the evidence comes from ratings collected in the experiment that is predicted. With the ratings of the other experiment the average costs change by at most 0.0001.
9. Section 3.6 assumes the same rule at every question. The evidence differed by up to 18% between blocks, and people may tire or learn.

## 7. Conclusion

In three tests, quantum-like and quantum methods were often competent and never necessary. A published quantum Zeno effect in judgement is reproduced, but its formula is in effect a classical chain; a robot barely suffers from choosing the wrong model of the person; and constraint-preserving QAOA beats random plans, but at 256 evaluations not
the best classical method; with 32 evaluations it leads on two of four small problems if a circuit is priced as one evaluation, though not significantly over exact search. We suggest that claims of either kind report a strong classical rival, more than one outcome, the full cost of the method, and the effect on the decision.

## Data and code

Library: https://github.com/yeshwanthguru/Quantum-mind. Human data: https://doi.org/10.5061/dryad.n0k69 (CC0), bundled as `quantum_mind.data.zeno_judgements`.

| Section | Benchmark (`benchmarks/`) | Results (`benchmarks/results/`) |
|---|---|---|
| 2 | `privacy_order_benchmark.py`, `dialogue_intent_benchmark.py`, `context_intent_benchmark.py`, `ccqdf_qpdm_benchmark.py`, `quantum_sensing_benchmark.py` | folders of the same names |
| 3.2, 3.3 | `zeno_reanalysis_benchmark.py` | `zeno_reanalysis/` (plan and amendments: `PLAN.md`) |
| 3.3 (absolute fit), 3.4, 3.5 | `repeated_judgement_paths_benchmark.py` | `repeated_judgement_paths/` |
| 3.6 | `classical_memory_benchmark.py` | `classical_memory/` (protocol: `paper/protocols/classical_memory.md`) |
| 4 | `wrong_human_model_benchmark.py` | `wrong_human_model/` (protocol: `paper/protocols/wrong_human_model.md`) |
| 5 | `qaoa_evaluation_choices_benchmark.py` | `qaoa_evaluation_choices/` (protocol: `paper/protocols/qaoa_evaluation_choices_protocol.md`) |

Figures: `python paper/figures.py`.

## References

- Bang, J., Lee, B., An, D., & Kim, H. (2026). Optimality-preserving decomposition for scalable QAOA in natural-language-guided multi-drone assignment. arXiv:2606.14252.
- Bronfman, Z., Brezis, N., Moran, R., Tsetsos, K., Donner, T., & Usher, M. (2015). Decisions reduce sensitivity to subsequent information. *Proceedings of the Royal Society B*, 282(1810), 20150228. https://doi.org/10.1098/rspb.2015.0228
- Bucher, D., Kraus, N., Blenninger, J., Lachner, M., Stein, J., & Linnhoff-Popien, C. (2024). Towards robust benchmarking of quantum optimization algorithms. arXiv:2405.07624.
- Budroni, C., Fagundes, G., & Kleinmann, M. (2019). Memory cost of temporal correlations. *New Journal of Physics*, 21, 093018. https://doi.org/10.1088/1367-2630/ab3cb4
- Busemeyer, J. R., & Bruza, P. D. (2012). *Quantum Models of Cognition and Decision*. Cambridge University Press.
- Dolzhkov, E., Fuchs, F. G., & Theis, D. O. (2026). Per-shot evaluation of QAOA on Max-Cut: A black-box implementation comparison with Goemans-Williamson. arXiv:2604.08367.
- Farhi, E., Goldstone, J., & Gutmann, S. (2014). A quantum approximate optimization algorithm. arXiv:1411.4028.
- Hadfield, S., Wang, Z., O'Gorman, B., Rieffel, E. G., Venturelli, D., & Biswas, R. (2019). From the quantum approximate optimization algorithm to a quantum alternating operator ansatz. *Algorithms*, 12(2), 34. https://doi.org/10.3390/a12020034
- Hong, J., Bhatia, K., & Dragan, A. (2022). On the sensitivity of reward inference to misspecified human models. arXiv:2212.04717.
- Kearns, M., & Singh, S. (2002). Near-optimal reinforcement learning in polynomial time. *Machine Learning*, 49, 209-232. https://doi.org/10.1023/A:1017984413808
- Kofler, J., & Brukner, Č. (2013). Condition for macroscopic realism beyond the Leggett-Garg inequalities. *Physical Review A*, 87(5), 052115. https://doi.org/10.1103/PhysRevA.87.052115
- Lambert, N., Amos, B., Yadan, O., & Calandra, R. (2020). Objective mismatch in model-based reinforcement learning. arXiv:2002.04523.
- Lobel, S., & Parr, R. (2024). An optimal tightness bound for the simulation lemma. arXiv:2406.16249.
- Milli, S., & Dragan, A. D. (2019). Literal or pedagogic human? Analyzing human model misspecification in objective learning. arXiv:1903.03877.
- Misra, B., & Sudarshan, E. C. G. (1977). The Zeno's paradox in quantum theory. *Journal of Mathematical Physics*, 18(4), 756-763. https://doi.org/10.1063/1.523304
- Onah, C., Firt, R., & Michielsen, K. (2025). Empirical quantum advantage in constrained optimization from encoded unitary designs. arXiv:2511.14296.
- Pothos, E. M., & Busemeyer, J. R. (2013). Can quantum probability provide a new direction for cognitive modeling? *Behavioral and Brain Sciences*, 36(3), 255-274. https://doi.org/10.1017/S0140525X12001525
- Sharma, M., & Lau, H. C. (2026). From circuits to hardware: Benchmarking standard and qubit-efficient quantum optimization on real hardware. arXiv:2607.11637.
- Talluri, B., Urai, A., Tsetsos, K., Usher, M., & Donner, T. (2018). Confirmation bias through selective overweighting of choice-consistent evidence. *Current Biology*, 28(19), 3128-3135. https://doi.org/10.1016/j.cub.2018.07.052
- Vieira, L. B., & Budroni, C. (2022). Temporal correlations in the simplest measurement sequences. *Quantum*, 6, 623. https://doi.org/10.22331/q-2022-01-18-623
- Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. *Proceedings of the Royal Society B*, 283(1828), 20160291. https://doi.org/10.1098/rspb.2016.0291 (accepted manuscript: https://openaccess.city.ac.uk/id/eprint/13724/)
