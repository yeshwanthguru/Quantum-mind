# Analysis plan: does the conclusion about the Zeno judgements survive?

Written before any fit of the models below. **Exploratory, not preregistered**: the data, and fits of the older seven models, had
been seen. Already known when this was written: every number in `benchmarks/results/repeated_judgement_paths`, and the raw survival
and last-answer proportions per condition. The new classes, their pooled versions and the first-switch outcome had not been fitted.

## Question

Two classical chains (reset chain, Markov switching) beat a weak-measurement qubit on whole answer sequences (Yearsley & Pothos, 2016;
940 people). Does that survive (a) the authors' own model, (b) differences between people, (c) other reasonable assumptions?

## What the sources give

- *Opened and read*: Rossi (2020, arXiv:2006.03620, section II, eq. 2) restates the authors' evolution: a two-state system started in
  "innocent", U = exp(-i sigma_x B), B(t_m, t_n) = alpha * sum_{j=m+1..n} a_j exp(-beta (j-m-1)^2), "assuming that a judgment was made
  at t_m", with POVM judgements.
- *Search-index excerpts of the paper, accepted manuscript and CogSci version (pages could not be opened)*: outcome is "survival", all
  judgements "innocent"; two-term formula with error eps, classical version (1-eps)^(N+1) cos^2(B_C(0,T)) + eps (1-eps)^N sin^2(B_C(0,T));
  a_j are mean ratings (1-9); B_C discounts from the start, not from the last judgement; parameters by least squares; published
  exp. 1 R2 = 0.996, BIC = -27.8; exp. 2 alpha = 0.114, beta = 0.285, R2 = 0.99, BIC = -23.1; Bayes factors 3.4e5 and 3.2e3 for quantum.
- *Unknown*: the matrix form of the POVM's state change; eps; alpha and beta of exp. 1; the BIC formula; what they fitted beyond "the data".

Consequences. sigma_x evolution equals a real rotation for judgements diagonal in the answer basis. The published formula has no
interference term, so it is the leading part of *collapse plus misreport* (coherence 0). A square-root POVM keeps coherence (coherence 1).
Both are fitted.

## Models

One evidence-sensitivity parameter and at most one discount in every class; options are switched on alike in both classes.

| model | kind | parameters |
|---|---|---|
| Authors' qubit, formula | quantum-like | alpha, beta, eps (survival only) |
| Authors' qubit, collapse + misreport | quantum-like | alpha, beta, eps |
| Authors' qubit, square-root POVM | quantum-like | alpha, beta, eps |
| Authors' Bayesian rival | classical | alpha, beta, eps; sequences need our extension: a hidden one-way switch with that survival curve |
| Reset chain | classical | rate, shape, back (+ beta) |
| Markov switching | classical | up, down (+ beta) |

Options: misreport eps on/off; person differences `spread` (log-normal evidence sensitivity) and a second random effect on the
response parameter (`back`, `down` or `eps`), integrated by quadrature; evidence weights rating^power, power = 1 (ratings), 0 (equal) or
fitted ("model-based").

## Outcomes

1. survival (all "innocent"; the authors' outcome); 2. last answer; 3. first switch (answers up to and including the first "guilty":
all that the authors' formula speaks about); 4. whole sequence.

## Criteria and tests

- Published numbers: least squares on six proportions, R2, BIC = n ln(SSE/n) + k ln n, Bayes factor exp(dBIC/2). Same definitions for all models.
- Likelihood, AIC, BIC per experiment and summed. A difference below 2 is a tie, 2-10 is "leaning", above 10 is "clear".
- New people: 10-fold cross-validation, stratified by condition, within each experiment, fixed seed; per-person log loss of the sequence.
- New experiment: fit one, predict the other.
- Paired permutation tests (`quantum_mind.evaluation`), Holm over all tests of the prediction table.
- **Primary comparison**: reset chain against the better qubit, both with the discount and both pooled, whole sequences, 10-fold log loss.
- Recovery (simulated, sizes and schedules of the real experiments): 30 data sets per truth from pooled chain and pooled qubit at fitted
  values and at spread 0.5; bias and spread of estimates; which model wins AIC. Control: data without person differences, where pooling must not win.
- Robustness: weights x misreport x exclusions (none; comprehension failures) x outcome, and leaving out each condition. Report every cell and the margin.
- For a robot: next-answer probabilities under held-out fits: log loss, accuracy at 0.5, share of answers where the two models' thresholded
  prediction differs.

## Decision rule

Conclusion *stands* if the best chain leads the best qubit on whole sequences by AIC > 10 (summed) and lower held-out loss in all main cells;
*weakens* if it holds only for some outcomes, or margins fall below 10; *falls* if a qubit is ahead in the primary comparison.

## Expected limits

People are measured once each with 1-12 answers, so person effects are weakly identified. No model is selected by result: all cells are printed.

## Amendments (written after the reproduction step and single trial fits, before cross-validation, robustness and recovery)

1. Further search excerpts showed that the authors fitted alpha, beta and eps to the **first** judgement of each group (1, 2, 3, 4, 6 or 12
   pieces read; piece 3 dropped as an outlier in exp. 1; alpha = 0.091, beta = 0.10 there) and then *predicted* survival. The plan
   assumed a fit to survival. Both are now reported, and every model is also run through their protocol: fit first judgements, predict the rest.
2. The excerpts say the order of evidence inside a block was not recorded and block means were used. The "equal weights" cells cover this.
3. An unsquared discount reproduces their exp. 2 beta (0.285) while the restated equation has a square. The exponent (`order`) is
   added to the robustness table.
4. Trial fits on whole sequences of experiment 1 were seen for all four classes, with and without pooling (reset chain ahead).
   The fitted `spread` was at its lower bound for the reset chain and the qubit there, so recovery uses spread 0 (control) and 0.5
   only; "fitted values" would repeat the control.
5. A bootstrap over people (refitting both models) is added for the AIC difference, because the models are not nested.
6. (After seeing the first-switch bootstrap, in which a qubit leads by about 3 AIC points.) Returns to "innocent" cannot be observed in
   the first-switch, survival and first-judgement outcomes, so the chains were charged for a parameter with nothing to estimate. Cells
   "chains without returns" are added next to the original cells, which are kept.
7. A like-for-like table is added: one chain against one qubit with the same options, instead of the best of each class.
8. (After the robustness table.) On outcomes without returns the qubit's lead equals its smaller parameter count. A reset chain with the
   same three parameters (no returns, shape held at 2, the small-angle form of the projective qubit) is added to the like-for-like table.
9. The grid over the second random effect was refined from 9 to 21 nodes after a convergence test, before the final run. Summed AICs
   of the pooled models moved by at most 1.2; no ranking changed.
10. Dropped from the plan: nothing. Changed: "fitted values" in the recovery study (see 4). All stages were rerun from scratch at the end.
11. Added last, after the like-for-like table: the manuscript's test of the slowing (shape 1 and shape 2) repeated with misreport allowed.
12. (After the first complete run.) The accepted manuscript was read in full (https://openaccess.city.ac.uk/id/eprint/13724/). It corrects
    three things here. (a) The values in items 1 and 3 were misread from excerpts: beta is 0.010 (exp. 1) and 0.0285 (exp. 2), with a squared
    discount in both. (b) Our weights followed the alphabetical columns of the spreadsheet instead of the reading order; they now follow Table S1.
    (c) Our version of their Bayesian survival formula differed from eq. 4. A stage `original` with their constants was added, and every
    stage was run again. The tables show only the corrected runs. The conclusion under the decision rule above is the same ("weakens": the chains lead
    on whole sequences in all cells, a qubit leads slightly on the other outcomes); the lead on whole sequences went from 57 to 43 AIC points.
