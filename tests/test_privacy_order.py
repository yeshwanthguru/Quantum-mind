"""Bundled privacy question-order data (Gotawat & Bhansali, 2026, CC BY 4.0) and the order-effect tooling on it."""
import hashlib

import numpy as np
import pytest

from quantum_mind.data import privacy_order as po
from quantum_mind.families.order_effects import qq_test


def test_bundled_file_is_the_published_file_and_counts_are_right():
    assert hashlib.sha256(po._BUNDLED.read_bytes()).hexdigest() == po.PRIVACY_ORDER_SHA256
    recs = po.load_privacy_order()
    assert len(recs) == 96 and sum(r['order'] == 'AB' for r in recs) == 48
    c = po.order_counts(recs)
    assert c['AB'].tolist() == [2, 9, 15, 22] and c['BA'].tolist() == [5, 11, 9, 23]
    # the authors' reported QQ statistic and z (codebook: QQ = 0.083, z = 0.82)
    q, z, p = qq_test(c)
    assert q == pytest.approx(1 / 12) and z == pytest.approx(0.82, abs=0.005) and 0.40 < p < 0.42


def test_order_counts_puts_the_first_asked_answer_first():
    recs = [dict(order='BA', A=1, B=0), dict(order='AB', A=1, B=0)]
    c = po.order_counts(recs)
    assert np.array_equal(c['BA'], [0, 0, 1, 0]) and np.array_equal(c['AB'], [0, 1, 0, 0])
