# Security policy

## Supported versions

Only the latest release of Quantum Mind receives fixes.

## Reporting a vulnerability

Please do not open a public issue for security problems. Email **yeshwanth445@gmail.com** with a
description, the affected version and steps to reproduce. Reports are acknowledged within 7 days.

## Scope notes

- Quantum Mind runs locally. It makes network calls only when you ask for one of these: a cloud backend
  (`ibm:<device>`, `braket:<ARN>` in `quantum_mind.circuits.run`), a data set that is downloaded on first use (from Zenodo, UCI or
  GitHub, `quantum_mind.data`), or a language model served by Ollama (this computer only, unless you allow a remote host). Credentials are read by the providers' own
  SDKs (Qiskit Runtime saved account, AWS configuration); Quantum Mind never stores or logs them.
- The chat page and the study console listen on 127.0.0.1 only and refuse requests from other web sites.
- Interactive HTML figures load Plotly's JavaScript from its CDN.
- Hardware runs are billed by the provider; check the provider's pricing before submitting jobs.
