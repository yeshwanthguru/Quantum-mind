# Ethics application outline (template)

*Most ethics boards have their own form; this outline lists what the two protocols in this folder need to say.
Replace the [brackets].*

1. **Title, investigators, institution, funding.** [ … ]
2. **Aims.** Test whether asking about trust changes later trust judgements and whether question order changes
   answers in human-robot interaction (trust study); test whether a context-dependent belief filter predicts
   people's intents better than a classical filter (COBRA study).
3. **Design.** Between-subjects (trust condition) and counterbalanced within-session order; see
   `trust_study.md` and `cobra_study.md`. Pre-registered hypotheses and analysis plan attached.
4. **Participants.** Adults (18+) able to give informed consent; exclusion: [ … ]. Target sample size and its
   justification (simulated power analysis in `benchmarks/results/study_power/`).
5. **Recruitment.** [Posters, mailing list, participant pool]; no coercion; compensation [ … ].
6. **Procedure.** Information sheet and consent (`consent_template.md`), session run with the operator console
   (`quantum-mind-pilot console`), debriefing.
7. **Risks and mitigation.** Live robot: speed and force limits, a marked area, an emergency stop held by the
   experimenter, a pre-session safety check. Planned failures are mild (a dropped soft object, a delayed
   release). Video alternative removes physical risk.
8. **Deception and debriefing.** The failures are staged; participants are told this at the end.
9. **Data management.** Coded answers only (`answers.csv`, `events.jsonl`); the key linking codes to consent
   forms is stored separately and destroyed on [date]; publication of anonymised data only with consent.
10. **Withdrawal.** At any time during the session; data deletion on request until [date].
11. **Reporting.** All pre-registered results are reported, including null results.
