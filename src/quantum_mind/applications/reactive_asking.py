r"""Value of a question when asking also changes the person.

A robot must choose an action whose cost depends on a yes/no state of a person (willing to take the object, trusting the
robot). Asking gives a noisy answer, but the question itself can move the state: with probability ``up`` a "no" becomes
"yes", and with probability ``down`` a "yes" becomes "no", before the robot acts. The value of asking splits exactly:

.. math:: V_{\text{ask}} = \underbrace{V_{\text{passive}}}_{\text{information, state unchanged}}
          + \underbrace{(V_{\text{ask}} - V_{\text{passive}})}_{\text{change of state}} - c .

The second part can have either sign. ``up`` and ``down`` are estimated from a trial in which people are randomly asked or
not asked (:func:`estimate_shift`).

This is a one-step decision in an ordinary partially observable Markov decision process, and it is classical: a query action
with a state transition is not a new formalism, and robots that plan with the effect of asking on trust exist (Mangalindan,
Rovira and Srivastava, 2025, arXiv:2410.20496). What the module adds is the split and its estimation from a no-ask control.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .._checks import finite, probability
from scipy.optimize import minimize

__all__ = ['ReactiveQuestion', 'AskValue', 'estimate_shift']


@dataclass
class AskValue:
    """Expected reduction in cost from asking, split into its parts (``total = information + change - cost``)."""
    information: float
    change: float
    cost: float

    @property
    def total(self):
        return self.information + self.change - self.cost


class ReactiveQuestion:
    """A yes/no question that may change the state it asks about.

    Parameters
    ----------
    costs : array_like, shape (actions, 2)
        Cost of each action when the state is "no" (column 0) and "yes" (column 1).
    hit, false_yes : float
        Probability of answering "yes" when the state is "yes", and when it is "no" (before any change).
    up, down : float
        Probability that being asked turns "no" into "yes", and "yes" into "no". Both 0 is ordinary value of information.
    ask_cost : float
        Cost of asking.

    Examples
    --------
    >>> q = ReactiveQuestion([[0, 4], [4, 0]], hit=0.9, false_yes=0.1, up=0.0, down=0.3, ask_cost=0.2)
    >>> v = q.value(0.9)                                  # nearly sure of "yes": asking mostly does harm
    >>> bool(v.change < 0), q.should_ask(0.9)
    (True, False)
    """

    def __init__(self, costs, hit=0.9, false_yes=0.1, up=0.0, down=0.0, ask_cost=0.0):
        self.costs = finite('costs', costs)
        finite('ask_cost', ask_cost)
        if self.costs.ndim != 2 or self.costs.shape[1] != 2:
            raise ValueError('costs must have shape (actions, 2)')
        for k, v in dict(hit=hit, false_yes=false_yes, up=up, down=down).items():
            if not 0 <= v <= 1:
                raise ValueError('%s must be a probability' % k)
        self.hit, self.false_yes, self.up, self.down, self.ask_cost = hit, false_yes, up, down, ask_cost

    def act(self, p_yes):
        """Best action and its expected cost for a belief."""
        p_yes = float(probability('p_yes', p_yes))
        c = self.costs @ np.array([1 - p_yes, p_yes])
        return int(np.argmin(c)), float(c.min())

    def after(self, p_yes, answer, up=None, down=None):
        """``(probability of the answer, belief that the state is now "yes")``."""
        up, down = self.up if up is None else up, self.down if down is None else down
        l1, l0 = (self.hit, self.false_yes) if answer else (1 - self.hit, 1 - self.false_yes)
        joint1, joint0 = p_yes * l1, (1 - p_yes) * l0
        pa = joint1 + joint0
        if pa <= 0:
            return 0.0, p_yes
        return float(pa), float((joint1 * (1 - down) + joint0 * up) / pa)

    def _cost_if_asked(self, p_yes, up, down):
        return sum(pa * self.act(b)[1] for pa, b in (self.after(p_yes, a, up, down) for a in (0, 1)) if pa > 0)

    def value(self, p_yes):
        """:class:`AskValue` at a belief."""
        now = self.act(p_yes)[1]
        passive, reactive = self._cost_if_asked(p_yes, 0.0, 0.0), self._cost_if_asked(p_yes, self.up, self.down)
        return AskValue(now - passive, passive - reactive, self.ask_cost)

    def should_ask(self, p_yes):
        """Whether asking lowers the expected cost."""
        return bool(self.value(p_yes).total > 0)

    def realised_cost(self, p_yes, ask, planner=None):
        """True expected cost at a belief if the robot asks or not, acting on the beliefs of ``planner``.

        ``self`` holds the true question; ``planner`` (default ``self``) is what the robot believes about it.
        """
        planner = planner or self
        if not ask:
            return float(self.costs[planner.act(p_yes)[0]] @ np.array([1 - p_yes, p_yes]))
        out = self.ask_cost
        for a in (0, 1):
            pa, b = self.after(p_yes, a)
            if pa > 0:
                out += pa * float(self.costs[planner.act(planner.after(p_yes, a)[1])[0]] @ np.array([1 - b, b]))
        return float(out)


def estimate_shift(asked, not_asked, hit=0.9, false_yes=0.1, prior=0.5):
    """Estimate how asking changes people from a randomised ask / no-ask trial.

    The state before the question is never observed directly, because observing it would be another question. It is
    identified from the control group (share of "yes" when nobody is asked) and from how the final state depends on the
    answer in the asked group.

    Parameters
    ----------
    asked : array_like, shape (2, 2)
        People asked, by answer (row 0 "no", row 1 "yes") and final state (column 0 "no", column 1 "yes"), the final state
        being read from behaviour.
    not_asked : array_like, shape (2,)
        People not asked, by final state ("no", "yes").
    hit, false_yes : float
        Known answer probabilities, as in :class:`ReactiveQuestion`.
    prior : float
        Beta(1, 1 + prior) penalty on ``up`` and ``down``, which shrinks small samples toward no change.

    Returns
    -------
    dict
        ``p_yes`` (before asking), ``up`` and ``down``. The change is assumed not to depend on the answer given the state.
    """
    asked, not_asked = np.asarray(asked, float), np.asarray(not_asked, float)
    if asked.shape != (2, 2) or not_asked.shape != (2,) or not_asked.sum() <= 0 or asked.sum() <= 0:
        raise ValueError('asked must be 2 x 2 and not_asked of length 2, both with people in them')
    if hit == false_yes:
        raise ValueError('the answer must carry information about the state (hit != false_yes)')

    def loss(z):
        p, up, down = np.clip(z, 1e-9, 1 - 1e-9)
        out = -not_asked @ np.log([1 - p, p]) - prior * (np.log(1 - up) + np.log(1 - down))
        for a, (l1, l0) in enumerate(((1 - hit, 1 - false_yes), (hit, false_yes))):
            yes = p * l1 * (1 - down) + (1 - p) * l0 * up
            no = p * l1 * down + (1 - p) * l0 * (1 - up)
            out -= asked[a] @ np.log(np.maximum([no, yes], 1e-300))
        return out

    p0 = float(np.clip(not_asked[1] / not_asked.sum(), 0.01, 0.99))
    fits = [minimize(loss, [p0, u, d], method='L-BFGS-B', bounds=[(1e-6, 1 - 1e-6)] * 3)
            for u, d in ((0.05, 0.05), (0.4, 0.05), (0.05, 0.4))]
    x = min(fits, key=lambda r: r.fun).x
    return dict(p_yes=float(x[0]), up=float(x[1]), down=float(x[2]))
