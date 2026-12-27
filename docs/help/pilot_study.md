# Pilot-study data and report

The pilot study described on the [validation page](validation.md) produces two blocks of answers per participant.
`quantum_mind.study` turns a CSV of those answers into a Markdown report in one command:

```bash
quantum-mind-pilot report answers.csv -o report.md          # or: python -m quantum_mind.study report ...
quantum-mind-pilot simulate -n 48 -o simulated.csv           # simulated answers in the same schema
```

CI runs both commands on simulated data on every push, so the pipeline stays working before any person
takes part. A report made from simulated rows says so in its title.

## CSV schema

One row per participant and block. Answers are 1 (yes) or 0 (no), in the order asked.

| Column | Meaning |
|---|---|
| `participant_id` | non-identifying code, for example `p01` (never a name or e-mail address) |
| `block` | `trust` or `order` |
| `condition` | trust: `end_only` or `also_midway`; order: `AB` or `BA` (the order asked) |
| `domain` | order: a key of `HRI_DOMAINS` (`object_clarification`, `trust_handover`, `preference_elicitation`); trust: empty |
| `answer_1` | trust: the half-way answer (empty for `end_only`); order: the answer to the question asked first |
| `answer_2` | trust: the final answer; order: the answer to the question asked second |
| `simulated` | `true` for simulated rows, `false` (default) for answers from people |

```text
participant_id,block,condition,domain,answer_1,answer_2,simulated
p01,trust,also_midway,,1,0,false
p01,order,AB,object_clarification,1,1,false
p02,trust,end_only,,,1,false
p02,order,BA,object_clarification,0,1,false
```

The loader checks every row and lists *all* problems with their line numbers: unknown blocks, conditions or
domains, answers other than 0 and 1, a half-way answer in `end_only` or a missing one in `also_midway`,
duplicate blocks, and participant codes that look identifying.

## What the report contains

* **Trust block.** Fits of `OpenSystemBelief` (quantum-like) and `MarkovBelief` (classical) with BIC; the
  question effect (final "yes" rate when also asked half-way minus end only) with a 95% confidence interval
  and a permutation test; cross-validated log loss of the final answer for both models with a paired
  permutation test (`quantum_mind.evaluation.paired_permutation_test`).
* **Order block, per domain.** `qq_test`; fits of the quantum-like, Bayesian and anchoring order models with
  BIC; the order effect on question A with a confidence interval and a permutation test.
* **All tests, Holm-corrected** together.

## Before collecting data

Plan the sample size with `quantum_mind.core.recovery` (see the study protocols in
`docs/help/protocols/`), obtain ethics approval and informed consent, and store only coded answers. Do not
commit files with real participants' answers to a public repository unless the consent form allows it.

## Operator console (Wizard of Oz)

```bash
quantum-mind-pilot console --log-dir pilot_runs        # then open http://127.0.0.1:8765/ on the same computer
```

A local web console for the person running the robot. It suggests balanced conditions for the next
participant (trust condition, domain, question order), then shows one instruction at a time: each of the six
hand-overs with the outcome to stage (success or failure, from `TRUST_PROTOCOL`), the trust question half-way
(`also_midway` only) and at the end, and the two clarification questions in the assigned order. The operator
clicks Done or records Yes / No; notes and aborts are possible at any time.

* Every click is appended with a UTC timestamp to `pilot_runs/events.jsonl`.
* A finished session is appended to `pilot_runs/answers.csv` in the schema above, so
  `quantum-mind-pilot report pilot_runs/answers.csv` works directly. Aborted sessions are logged but not exported.
* The console listens only on this computer (`127.0.0.1`); it refuses other addresses and needs no internet.
