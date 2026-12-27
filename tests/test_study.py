"""Pilot-study tooling: schema validation, simulation, analysis, report and command line."""
import numpy as np
import pytest

from quantum_mind.study import (COLUMNS, PilotDataError, analyse, load_pilot_csv, main, report_markdown, simulate_pilot,
                                write_pilot_csv)


def _write(tmp_path, text):
    p = tmp_path / 'answers.csv'
    p.write_text(text)
    return p


def test_simulated_round_trip_and_counts(tmp_path):
    rows = simulate_pilot(24, seed=1)
    path = tmp_path / 'sim.csv'
    write_pilot_csv(rows, path)
    data = load_pilot_csv(path)
    assert data.simulated and len(data.participants) == 24
    counts = data.trust_counts()
    assert counts['end_only'].sum() == 12 and counts['also_midway'].sum() == 12
    for dom in data.domains():
        c = data.order_counts(dom)
        assert c['AB'].sum() + c['BA'].sum() == sum(r[1] == dom for r in data.order)


def test_counts_follow_the_order_asked(tmp_path):
    header = ','.join(COLUMNS)
    text = '\n'.join([header,
                      'p1,order,AB,trust_handover,1,0,false',
                      'p2,order,BA,trust_handover,0,1,false',
                      'p1,trust,also_midway,,0,1,false',
                      'p2,trust,end_only,,,0,false'])
    data = load_pilot_csv(_write(tmp_path, text))
    c = data.order_counts('trust_handover')
    assert c['AB'].tolist() == [0, 1, 0, 0] and c['BA'].tolist() == [0, 0, 1, 0]
    t = data.trust_counts()
    assert t['also_midway'].tolist() == [0, 0, 1, 0] and t['end_only'].tolist() == [0, 1]
    assert not data.simulated


def test_loader_reports_every_problem_with_line_numbers(tmp_path):
    header = ','.join(COLUMNS)
    text = '\n'.join([header,
                      'p1,trust,end_only,,1,1,false',           # end_only with a half-way answer
                      'p2,trust,sometimes,,,1,false',           # unknown condition
                      'p3,order,AB,kitchen,1,1,false',          # unknown domain
                      'p4,order,CA,trust_handover,1,2,false',   # bad order and bad answer
                      'bob@example.com,order,AB,trust_handover,1,1,false',
                      'p5,trust,also_midway,,,1,maybe',         # missing half-way answer, bad simulated flag
                      'p6,trust,end_only,,,1,false',
                      'p6,trust,end_only,,,0,false',            # duplicate block
                      'p7,survey,AB,,1,1,false'])
    with pytest.raises(PilotDataError) as e:
        load_pilot_csv(_write(tmp_path, text))
    msg = '\n'.join(e.value.problems)
    for needle in ('line 2', 'line 3', 'line 4', 'line 5', 'line 6', 'line 7', 'line 9', 'line 10',
                   'identifying', 'duplicate', 'unknown domain', 'simulated'):
        assert needle in msg, needle


def test_loader_rejects_missing_columns_and_empty_files(tmp_path):
    with pytest.raises(PilotDataError, match='missing column'):
        load_pilot_csv(_write(tmp_path, 'participant_id,block\np1,trust\n'))
    with pytest.raises(PilotDataError, match='no answers'):
        load_pilot_csv(_write(tmp_path, ','.join(COLUMNS) + '\n'))


def test_analysis_and_report_on_simulated_data(tmp_path):
    path = tmp_path / 'sim.csv'
    write_pilot_csv(simulate_pilot(40, seed=2), path)
    res = analyse(load_pilot_csv(path), restarts=2)
    assert {f['model'] for f in res['trust']['fits']} == {'OpenSystemBelief', 'MarkovBelief'}
    assert 'cv_log_loss' in res['trust'] and 'question_effect' in res['trust']
    ps = [t['p_value'] for t in res['tests']]
    holm = [t['holm_p'] for t in res['tests']]
    assert all(h >= p - 1e-12 for p, h in zip(ps, holm)) and all(0 < p <= 1 for p in ps)
    text = report_markdown(res, 'sim.csv')
    assert text.startswith('# Pilot-study report (SIMULATED DATA')
    assert 'QQ test' in text and 'Holm' in text


def test_command_line(tmp_path, capsys):
    csv_path, rep = tmp_path / 'a.csv', tmp_path / 'r.md'
    assert main(['simulate', '-n', '20', '-o', str(csv_path)]) == 0
    assert main(['report', str(csv_path), '-o', str(rep), '--json', str(tmp_path / 'r.json')]) == 0
    assert 'SIMULATED' in rep.read_text() and (tmp_path / 'r.json').exists()
    bad = _write(tmp_path, ','.join(COLUMNS) + '\np1,trust,never,,,1,false\n')
    assert main(['report', str(bad)]) == 2
    assert 'trust condition' in capsys.readouterr().out


def test_question_effect_is_detected_when_present(tmp_path):
    """Sanity check of the pipeline: a large simulated question effect is found."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(120):
        cond = ('end_only', 'also_midway')[i % 2]
        end = int(rng.random() < (0.9 if cond == 'end_only' else 0.3))
        rows.append(dict(participant_id=f's{i}', block='trust', condition=cond, domain='',
                         answer_1='' if cond == 'end_only' else int(rng.random() < 0.5), answer_2=end, simulated='true'))
    path = tmp_path / 'effect.csv'
    write_pilot_csv(rows, path)
    eff = analyse(load_pilot_csv(path), restarts=2)['trust']['question_effect']
    assert eff['difference'] < -0.4 and eff['p_value'] < 0.01
