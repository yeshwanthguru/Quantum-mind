# COBRA on real task-oriented dialogues (MultiWOZ 2.2)

Produced by `python benchmarks/dialogue_intent_benchmark.py --multiwoz …` (real data, MultiWOZ 2.2 at commit `fe0c8e65cfcd`, MIT licence). Each user turn is reduced to 4 numbers (hashed TF-IDF + SVD fitted on training turns); a sequence is the last 4 user turns; the label is the service of the last turn's intent (restaurant, hotel, train, attraction). 2000 training sequences per seed (3 seeds), 3000 test sequences. Paired sign-flip tests on per-sequence log loss (averaged over seeds), COBRA minus the model in the row; Holm-corrected within each table.

## Task: turns in their real order

| Model | Parameters | Log loss | Accuracy | COBRA − this | Holm p |
|---|---|---|---|---|---|
| MLP (16 hidden) | 340 | 0.9892 | 0.544 | +0.0870 | 0.0010 |
| Logistic reg. (flattened) | 68 | 1.0474 | 0.507 | +0.0288 | 0.0010 |
| COBRA | 105 | 1.0762 | 0.522 |  |  |
| Bayes filter | 36 | 1.1575 | 0.482 | -0.0813 | 0.0010 |
| Logistic reg. (last turn) | 20 | 1.2011 | 0.422 | -0.1249 | 0.0010 |

## Control: the three earlier turns replaced by turns from random other sequences

| Model | Parameters | Log loss | Accuracy | COBRA − this | Holm p |
|---|---|---|---|---|---|
| MLP (16 hidden) | 340 | 1.1714 | 0.446 | +0.1989 | 0.0010 |
| Logistic reg. (last turn) | 20 | 1.2011 | 0.422 | +0.1692 | 0.0010 |
| Logistic reg. (flattened) | 68 | 1.2182 | 0.419 | +0.1521 | 0.0010 |
| COBRA | 105 | 1.3703 | 0.324 |  |  |
| Bayes filter | 36 | 1.3719 | 0.356 | -0.0016 | 0.8548 |

## Reading

* On real dialogues COBRA uses context: it beats the Bayes filter (which treats turns as independent) and logistic regression on the last turn alone.
* It does **not** beat the classical models that see the whole sequence: logistic regression on the flattened sequence (68 parameters) and especially the 16-unit MLP have lower log loss.
* On the control, where the earlier turns carry no information, COBRA is clearly **worse** than the last-turn model: it does not learn to ignore useless context, while logistic regression and the MLP nearly do.
* With 4 features per turn all accuracies are low (about 0.5 for four classes); the comparison is between models given the same impoverished input, not against dialogue-state trackers.
