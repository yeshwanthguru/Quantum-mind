"""Question order in two privacy judgements (Gotawat & Bhansali, 2026; real data, CC BY 4.0, bundled).

96 students (48 per order) answered two yes/no questions in either order: A, "Do you trust that major technology
companies handle your personal data responsibly and in your best interest?", and B, whether they would pay a monthly fee
(Rs 800-850) for a social media platform that guarantees privacy (hypothetical). The anonymised file (question order,
both answers, age band, gender) is bundled unchanged as ``privacy_order.csv``, with attribution as the licence requires.

The sample is small: an order effect of the size seen in large surveys cannot be detected reliably with 48 people per
order (the authors' own sensitivity analysis says so).

Citation: Gotawat, A., & Bhansali, H. (2026). Data and analysis code for "Order Effects and Structural Symmetry in
Privacy-Related Economic Judgments: An Experimental Test of a Quantum-Like Account" [Data set]. Zenodo.
https://doi.org/10.5281/zenodo.25315960 (CC BY 4.0).
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

__all__ = ['PRIVACY_ORDER_CITATION', 'PRIVACY_ORDER_SHA256', 'QUESTIONS', 'load_privacy_order', 'order_counts']

PRIVACY_ORDER_CITATION = ('Gotawat, A., & Bhansali, H. (2026). Data and analysis code for "Order Effects and Structural Symmetry in '
                          'Privacy-Related Economic Judgments: An Experimental Test of a Quantum-Like Account" [Data set]. Zenodo. '
                          'https://doi.org/10.5281/zenodo.25315960 (CC BY 4.0)')
#: SHA-256 of ``data_anonymised.csv`` in the Zenodo record (the bundled file is that file, unchanged).
PRIVACY_ORDER_SHA256 = '011d86691ed3bbe8287099473d60027f10e4db8198a142430a52f08ebb5399f4'
QUESTIONS = {'A': 'trust technology companies with personal data', 'B': 'willing to pay for a privacy-guaranteeing platform'}
_BUNDLED = Path(__file__).with_name('privacy_order.csv')


def load_privacy_order(path=None):
    """Participant records: ``id``, ``order`` ('AB' = trust question first, 'BA'), ``A`` and ``B`` answers (1 = yes),
    ``age_band``, ``gender``."""
    with open(path or _BUNDLED, newline='') as f:
        return [dict(id=r['participant_id'], order=r['group'], A=int(r['trust']), B=int(r['wtp']), age_band=r['age_band'],
                     gender=r['gender']) for r in csv.DictReader(f)]


def order_counts(records):
    """``{'AB': [yy, yn, ny, nn], 'BA': [...]}``, the first letter being the answer to the question asked first
    (the data format of :mod:`quantum_mind.families.order_effects`)."""
    out = {'AB': np.zeros(4), 'BA': np.zeros(4)}
    for r in records:
        first, second = (r['A'], r['B']) if r['order'] == 'AB' else (r['B'], r['A'])
        out[r['order']][(1 - first) * 2 + (1 - second)] += 1
    return out
