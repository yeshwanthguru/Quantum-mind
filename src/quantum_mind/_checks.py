"""Input checks shared by the code that decides. An invalid number must be refused: compared with anything it is False, and
``argmin`` returns its position, so that a decision rule would otherwise go on and act."""
from __future__ import annotations

import numpy as np


def finite(name, value):
    """``value`` as a float array; ValueError if it holds NaN or infinity."""
    out = np.asarray(value, float)
    if not np.all(np.isfinite(out)):
        raise ValueError('%s must hold finite numbers only' % name)
    return out


def probability(name, value):
    """``value`` as a float array; ValueError unless every entry is in [0, 1] (up to rounding)."""
    out = finite(name, value)
    if np.any(out < -1e-9) or np.any(out > 1 + 1e-9):
        raise ValueError('%s must be between 0 and 1' % name)
    return out
