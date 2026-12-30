# Protocol: how much classical memory does it take to imitate a quantum-like mind?

Written before the method was run on human data. Known beforehand: all fits in `benchmarks/results/zeno_reanalysis/` and `repeated_judgement_paths/`; the same people are used
again, so every result on real data is exploratory. Changes made after the first run are listed at the end.

## Question

Named models were compared so far. A quantum-like model can lose to one classical model and still do something no simple classical mind could do, or win and still be easy to
imitate. Here the comparison is between whole classes: *every* classical mind with `d` internal states, whatever asking does to it, against *every* qubit.

## Model classes

The same question is asked `L` times with the same amount of evidence in between, so the same rule applies at each step.

- **Classical, d states**: any start distribution and any probabilities `T[answer, state, next state]`. This contains the reset chain, Markov switching and full collapse plus misreport at equal spacing (d = 2).
- **Qubit**: any start state and any two-answer quantum instrument (four Kraus operators per answer). It contains every classical machine with 2 states.
- **Saturated**: observed frequencies.

Both are fitted by maximum likelihood with exact gradients and several starts. The qubit is also started from the classical fit, so it cannot fit worse.

## Checks of the method (no human data)

1. Largest probability of the answers `0...01`: must equal the published classical values (Vieira & Budroni, 2022, Table 1) for d = 1 to 4, L = 3 to 6.
2. Gradients against finite differences. Qubit with full collapse: distance to the class d = 2 must be 0 (control).

*Added after the first version of the method, before any human data were used:* a review found that 8 starts often missed the best machine with 3 or 4 states, and that the first tests left
those cases out. The default is now 40, 120 and 250 starts for 2, 3 and 4 states, and the tests cover every case named in 1. The search is still local, so each distance is an upper bound;
the number of starts that found the best value is to be reported with it. For the distribution of a qubit, 4 states do not converge reliably even so (3.5% difference between seeds in
one test); the studies below use at most 3.

## Studies

1. **Fitted qubit (simulated).** Take the stated qubit with the parameters fitted to each experiment, equal evidence per step, L = 3, 4, 6, 12. Distance (Kullback-Leibler, nats per person) to the nearest classical machine with
   d = 1, 2, 3; total variation; people needed to name the right one with 90% probability (normal approximation of the log-likelihood ratio, as in the manuscript).
2. **Map (simulated).** The same distance to d = 2 for the stated model over rotation per step and error, L = 6 and 12: where would a qubit of this kind be impossible to imitate, and are the fitted values near it?
3. **Real people.** Groups with 12, 6 and 4 judgements in each experiment (12 primary: 64 and 73 people). Log-likelihood of d = 1, 2, 3 and of the qubit. Test of "two classical states suffice": gain of the qubit over d = 2, parametric bootstrap
   from the fitted d = 2, refitting both, 200 samples; Holm over the six groups. The evidence differed by up to 18% between blocks, so a rejection could also come from unequal steps; a non-rejection cannot be explained that way by itself, but can come from low power (4).
4. **Power (simulated).** The same test at the size of the real group and at larger sizes, when the truth is (a) the fitted qubit and (b) the hardest-to-imitate qubit of study 2. Level: truth is the classical fit of the other experiment.
5. **Prediction (real).** Fit to one experiment, predict people in the other (12 judgements). Log loss per person; paired sign-flip tests of the qubit against d = 2, and d = 3 against d = 2, Holm-corrected. *Relevance:* error of the next answer.

## Reading, fixed in advance

- If the fitted qubit is nearer than needs 1,000 people to tell from d = 2, its success in these data is not evidence of anything beyond two classical states.
- If the class test rejects d = 2 but d = 3 predicts as well as the qubit, the extra is memory, not a quantum mechanism.
- Only a qubit gain that survives d = 3 would be of interest, and would need a new experiment.

## Details fixed before the first run on human data

- *Prediction:* a machine fitted to few people can give probability 0 to answers it has not seen. Every predicted distribution is mixed with 1% of the uniform distribution over the sequences.
- *Bootstrap and power:* both classes are refitted to every sample: d = 2 from 12 random starts and from the machine that made the sample, the qubit from the fitted d = 2 and 4 random starts. A missed optimum of d = 2
  makes the gain of the qubit look larger in the null samples too, and in the observed data d = 2 gets its full 40 starts. In the power study the critical value is the 95th percentile of the gain under the nearest
  d = 2 machine to the truth, from 100 samples of the same size; power is from 100 further samples. Sizes: 73 (the larger real group), 300 and 1,000 people, 12 judgements.
- *Map:* rotation per step 0.05, 0.1, 0.2, 0.4, 0.8 and 1.2; error 0.01, 0.03, 0.1, 0.2, 0.3 and 0.4.

## After the run

- All stages ran once as planned. Nothing was changed after seeing results.
- For three states and 12 judgements in both experiments only 1 of 120 starts found the best value. Two searches with 300 starts gave −141.81 instead of −141.85 (experiment 1) and the same value (experiment 2).
- 80 further starts for the qubit found no better fit in any of the six groups. The classical fits and the exact distances were reproduced by separate code with a different algorithm (expectation-maximisation).
- By the rule fixed above: experiment 2 is beyond the line of 1,000 people, experiment 1 is not. The class test rejects two states in no group after correction.
