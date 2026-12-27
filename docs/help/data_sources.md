# Data sources and data cards

Real data sets the library can load, with their licences, and the ones requested in the issues that are not
available yet. Nothing here is bundled unless its licence allows it and it is small; loaders download into
`$QUANTUM_MIND_DATA` (default `~/.cache/quantum_mind`).

## MultiWOZ 2.2 (task-oriented dialogue) — loader available

| | |
|---|---|
| What | About 10,000 written dialogues between a tourist and a clerk (Cambridge), with the user's active intent per service on every user turn |
| Loader | `quantum_mind.data.multiwoz.load_multiwoz`, features by `TurnFeaturizer`, sequences by `intent_sequences` |
| Source | https://github.com/budzianowski/multiwoz, folder `data/MultiWOZ_2.2`, pinned commit `fe0c8e65cfcd8462bd33c86e35f21addc84ca82b` |
| Licence | MIT (not bundled because of its size; downloaded on first use or read from a local clone) |
| Collection | Wizard-of-Oz: crowd workers played the user and the clerk; written, not spoken |
| Use here | COBRA against classical baselines on intent sequences (`benchmarks/dialogue_intent_benchmark.py`, issue 21) |
| Known issues | Annotation errors remain in 2.2; the feature vectors used here (4 numbers per turn) throw away most of the text, so absolute accuracies are far below dialogue-state trackers |
| Citation | Budzianowski, P., et al. (2018). MultiWOZ: A large-scale multi-domain Wizard-of-Oz dataset for task-oriented dialogue modelling. *EMNLP*. Zang, X., et al. (2020). MultiWOZ 2.2: A dialogue dataset with additional annotation corrections and state tracking baselines. *NLP for ConvAI workshop, ACL*. |

## Clinton-Gore question order (published aggregate) — bundled

`quantum_mind.data.CLINTON_GORE`: four proportions from a 1997 Gallup poll (Moore, 2002), as analysed by Wang and
Busemeyer (2013). Published aggregate numbers; no individual answers.

## Requested but not available yet

These need hosts that the environment used for development could not reach (Zenodo, OSF, figshare, UCI,
Hugging Face) or a data-use agreement. No numbers were copied from memory: a data set is added only from its
original source, with its licence checked.

| Issue | Data | What is needed |
|---|---|---|
| 18 | Published order-effect aggregates (for example the 70 national surveys of Wang, Solloway, Shiffrin & Busemeyer, 2014) | the supplementary tables from the publisher or the authors, and permission to redistribute the aggregate counts |
| 19 | Trust-in-automation data sets with repeated trust ratings | a public data set with a licence that allows reuse (many are shared on OSF on request) |
| 20 | Public HRI interaction logs | a corpus with consent for redistribution; most HRI logs are available only under data-use agreements |
| 22 | Public sequential-judgement data for the cognition core | an open data set of repeated judgements with order manipulations |
| 23 | Public IMU data (for example the UCI human-activity smartphone recordings, CC BY 4.0) | network access to the UCI repository; then a loader in the style of `multiwoz.py` |
