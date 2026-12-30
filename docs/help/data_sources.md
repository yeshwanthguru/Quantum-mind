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

## Privacy question order (Gotawat & Bhansali, 2026) — bundled

| | |
|---|---|
| What | 96 students, 48 per order, answered two yes/no questions in either order: trust in technology companies with personal data, and willingness to pay for a privacy-guaranteeing platform |
| Loader | `quantum_mind.data.privacy_order.load_privacy_order` and `order_counts` (the format of the order-effects family) |
| Source | Zenodo record 25315960 (`data_anonymised.csv`, bundled unchanged; SHA-256 checked by a test) |
| Licence | CC BY 4.0; attribution in the module, this card and the benchmark |
| Use here | `benchmarks/privacy_order_benchmark.py` (issue 18, partial) |
| Known issues | Small sample from one university (an M.Sc. dissertation); only large order effects are detectable |
| Citation | Gotawat, A., & Bhansali, H. (2026). Data and analysis code for "Order Effects and Structural Symmetry in Privacy-Related Economic Judgments: An Experimental Test of a Quantum-Like Account" [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25315960 |

## Repeated guilt judgements (Yearsley & Pothos, 2016) — bundled

| | |
|---|---|
| What | 940 online participants in two experiments judged a defendant 1, 2, 3, 4, 6 or 12 times (between subjects) while reading 12 pieces of incriminating evidence |
| Loader | `quantum_mind.data.zeno_judgements.load_zeno_judgements` (bundled table) or with `paths=` from the original spreadsheets (`download_zeno_judgements`, checksums pinned) |
| Source | Dryad doi:10.5061/dryad.n0k69, mirrored as Zenodo record 5008603 |
| Licence | CC0 (public domain); a derived table of one row per participant (experiment, number of judgements, judgements, comprehension check) is bundled |
| Use here | `benchmarks/zeno_judgement_benchmark.py` (issue 22): quantum Zeno versus classical models of the last answer; `benchmarks/repeated_judgement_paths_benchmark.py`: models of every answer; `benchmarks/zeno_reanalysis_benchmark.py`: the original model next to classical chains; `benchmarks/wrong_human_model_benchmark.py`: planning questions with these models |
| Known issues | The evidence columns of the spreadsheets are in alphabetical order, not in the order of reading (Table S1 of the article); `EVIDENCE_STRENGTH` follows the reading order. The spreadsheets contain per-condition "Averages" rows and blank rows, which the loader skips (the bundled table reproduces those averages exactly). The benchmark of the last answer uses only the final judgement of each participant; the others use every answer |
| Citation | Yearsley, J. M., & Pothos, E. M. (2016). Zeno's paradox in decision-making. Proceedings of the Royal Society B, 283, 20160291 |

## Drapebot trust ratings (human-robot collaboration) — loader available

| | |
|---|---|
| What | 20 workers, two collaborative tasks with a large industrial manipulator (transport, draping; counterbalanced), robot speed fast or slow between subjects, the 14-item Trust Perception Scale-HRI after each task |
| Loader | `quantum_mind.data.drapebot.load_drapebot_trust` (standard-library xlsx reader, no extra dependency) |
| Source | Zenodo record 8224067, file `trustscores.xlsx`, SHA-256 pinned |
| Licence | CC BY 4.0 (not bundled; downloaded on first use) |
| Use here | Classical comparisons in `benchmarks/drapebot_trust_benchmark.py` (issue 19) |
| Known issues | Task order is not recorded; one rating per task; no binary answers, so the question-order, QQ and trust-dynamics models cannot be tested. The file's TrustScore is the plain item mean, without the reverse scoring of the three negative items that the scale specifies (both are reported). Cronbach's alpha is low (0.52 raw, 0.60 reverse-scored) and "Reliable" correlates negatively with the other items, which should be checked with the authors |
| Phase annotations | `load_drapebot_phases` and `trials` read `sorted_transport.xlsx` and `sorted_draping.xlsx` (2.6 MB each, checksums pinned): a task-phase label for every 60 Hz motion frame, turned into per-trial phase durations; analysed in `benchmarks/drapebot_phases_benchmark.py` (issue 20). Transport phases are paced by the robot; only the draping phase is paced by the worker |
| Not loaded | The full-body motion capture of every trial (about 19 GB of xlsx in two zip files) |
| Citation | Rehm, M., & Hald, K. (2023). Benchmark movement data set for trust assessment in human robot collaboration [Data set]. Zenodo. https://doi.org/10.5281/zenodo.8224067 |

## UCI HAR smartphone IMU — loader available

| | |
|---|---|
| What | 30 people with a waist-worn smartphone (accelerometer and gyroscope, 50 Hz) walking, climbing stairs, sitting, standing and lying |
| Loader | `quantum_mind.data.uci_har.load_uci_har` and `continuous_segments` (stitches the 50%-overlapping windows back into continuous recordings after checking the overlaps) |
| Source | UCI Machine Learning Repository, data set 240, archive SHA-256 pinned |
| Licence | CC BY 4.0 (not bundled: 61 MB) |
| Use here | `benchmarks/uci_har_imu_benchmark.py` (issue 23): Allan deviation of resting recordings |
| Known issues | The signals were median- and low-pass-filtered before publication and people move while lying, so the Allan deviation rises with tau and sits 7 to about 300 times above a MEMS noise line: the data cannot calibrate the sensor models |
| Citation | Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). Human Activity Recognition Using Smartphones [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K |

## Clinton-Gore question order (published aggregate) — bundled

`quantum_mind.data.CLINTON_GORE`: four proportions from a 1997 Gallup poll (Moore, 2002), as analysed by Wang and
Busemeyer (2013). Published aggregate numbers; no individual answers.

## Requested but not available yet

Hosts for Zenodo, UCI, figshare and Hugging Face became reachable during the work; OSF still refuses automated requests
(HTTP 403) and publisher supplements are not reachable. No numbers were copied from memory: a data set is added only from its
original source, with its licence checked.

| Issue | Data | Status and what is needed |
|---|---|---|
| 18 | Published order-effect aggregates (for example the 70 national surveys of Wang, Solloway, Shiffrin & Busemeyer, 2014) | a small open order experiment was added (privacy questions, above); the large-survey aggregates are on the publisher's site and still need the files and permission to redistribute the counts |
| 19 | Trust-in-automation data with repeated ratings | Drapebot added (above), but it has one rating per task and no order record; a data set with repeated trust ratings over a session is still needed to test the dynamics models |
| 20 | Public HRI interaction logs | Drapebot phase annotations added (above); the motion capture itself (about 19 GB) still has no loader |
| 22 | Public sequential-judgement data for the cognition core | Yearsley & Pothos (2016) added (above): repeated judgements, but no question-order manipulation; an open order-effect data set is still needed |
| 23 | Public IMU data | UCI HAR added (above); it is filtered activity data and cannot calibrate sensor noise; a raw static IMU log is still needed |
