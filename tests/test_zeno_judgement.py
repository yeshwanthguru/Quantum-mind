"""Quantum Zeno judgement models, their classical baselines, and the bundled Yearsley & Pothos (2016) data."""
import numpy as np
import pytest

from quantum_mind.core import fit
from quantum_mind.data.zeno_judgements import load_zeno_judgements, switch_counts, to_csv
from quantum_mind.families.dynamics import CommitmentJudgement, ConstantJudgement, PartialZenoJudgement, ZenoJudgement


def test_zeno_closed_form_and_limits():
    z = ZenoJudgement(theta=0.8)
    assert z.p_switch(1) == pytest.approx(np.sin(0.8) ** 2)
    ps = [z.p_switch(J) for J in (1, 2, 3, 4, 6, 12, 200)]
    assert all(a > b for a, b in zip(ps, ps[1:])) and ps[-1] < 0.01          # more judgements, fewer switches
    # partial collapse: eta -> 1 is the projective model, eta -> 0 removes any effect of asking (the ablation)
    for J in (1, 2, 5, 12):
        assert PartialZenoJudgement(theta=0.8, eta=1 - 1e-12).p_switch(J) == pytest.approx(z.p_switch(J), abs=1e-9)
        assert PartialZenoJudgement(theta=0.8, eta=1e-12).p_switch(J) == pytest.approx(np.sin(0.8) ** 2, abs=1e-9)
    # commitment with kappa = 0 is the constant classical model
    assert all(CommitmentJudgement(r=0.3, kappa=1e-12).p_switch(J) == pytest.approx(0.3, abs=1e-9) for J in (1, 4, 12))
    assert CommitmentJudgement(r=0.3, kappa=0.3).p_switch(12) < 0.3
    p = ConstantJudgement(p=0.25).predict({'a': 3})['a']
    assert np.allclose(p, [0.25, 0.75])


def test_models_recover_their_own_simulated_data():
    """Simulated data: each model fits its own generator better than the constant baseline (and vice versa)."""
    rng = np.random.default_rng(0)
    design = {'J=%d' % J: J for J in (1, 2, 3, 4, 6, 12)}
    truth = PartialZenoJudgement(theta=0.75, eta=0.6)
    counts = {c: np.array([k, 4000 - k]) for c, J in design.items() for k in [rng.binomial(4000, truth.p_switch(J))]}
    fz = fit(PartialZenoJudgement, counts, design, restarts=4, rng=rng)
    fc = fit(ConstantJudgement, counts, design, restarts=2, rng=rng)
    assert fz.loglik > fc.loglik + 10 and abs(fz.model.eta - 0.6) < 0.15
    flat = {c: np.array([1200, 2800]) for c in design}                       # control: no effect of J
    fz0 = fit(PartialZenoJudgement, flat, design, restarts=4, rng=rng)
    fc0 = fit(ConstantJudgement, flat, design, restarts=2, rng=rng)
    assert fz0.loglik - fc0.loglik < 1.0                                     # an extra parameter buys nothing


def test_bundled_data_match_the_published_condition_means():
    recs = load_zeno_judgements()
    assert len(recs) == 940 and {r['experiment'] for r in recs} == {1, 2}
    c1, c2 = switch_counts(recs, 1), switch_counts(recs, 2)
    assert list(c1) == ['J=1', 'J=2', 'J=3', 'J=4', 'J=6', 'J=12']
    # per-condition means printed in the original spreadsheets ("Averages" rows)
    assert c1['J=1'][0] / c1['J=1'].sum() == pytest.approx(0.48)
    assert c2['J=1'][0] / c2['J=1'].sum() == pytest.approx(0.34444444444444444)
    assert c2['J=12'][0] / c2['J=12'].sum() == pytest.approx(0.23287671232876711)
    assert len(load_zeno_judgements(comprehension_only=True)) == 915
    assert to_csv(recs[:1]).splitlines()[0] == 'experiment,judgements,guilty,comprehension,answers'
