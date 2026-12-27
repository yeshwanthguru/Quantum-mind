"""Hand-over and ask action logic of the ROS 2 integration, tested without ROS."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1] / 'integrations' / 'ros2'
spec = importlib.util.spec_from_file_location('interaction_logic', ROOT / 'quantum_mind_ros' / 'quantum_mind_ros' / 'interaction_logic.py')
logic = importlib.util.module_from_spec(spec)
sys.modules['interaction_logic'] = logic          # dataclasses look the module up
spec.loader.exec_module(logic)


def run(gen):
    items = list(gen)
    return items[:-1], items[-1]


def test_handover_succeeds_and_reports_stages():
    done = []
    ex = logic.HandOverExecutor(motion=lambda s: done.append(s) or True, grasp_detected=lambda: True)
    fb, res = run(ex.run(0.9))
    assert res['success'] and res['outcome'] == 'handed_over'
    assert [s for s, _ in fb] == ['check', *logic.HANDOVER_STAGES]
    assert done == ['approach', 'offer', 'release', 'retreat']


def test_handover_declines_times_out_cancels_and_aborts():
    ex = logic.HandOverExecutor(motion=lambda s: True, grasp_detected=lambda: True)
    assert run(ex.run(0.3))[1]['outcome'] == 'declined_ask_first'
    assert run(ex.run(1.5))[1]['outcome'] == 'aborted'
    moves = []
    ex = logic.HandOverExecutor(motion=lambda s: moves.append(s) or True, grasp_detected=lambda: False, grasp_timeout_steps=3)
    res = run(ex.run(0.9))[1]
    assert res['outcome'] == 'timeout' and moves[-1] == 'retreat' and 'release' not in moves
    calls = iter([False, True])
    assert run(ex.run(0.9, cancelled=lambda: next(calls, True)))[1]['outcome'] == 'cancelled'
    ex = logic.HandOverExecutor(motion=lambda s: s != 'offer', grasp_detected=lambda: True)
    assert run(ex.run(0.9))[1]['outcome'] == 'aborted'


def test_ask_uses_the_human_model_service():
    from quantum_mind.applications.robotics import HumanModelService
    asked = []
    ex = logic.AskExecutor(HumanModelService(), lambda q: asked.append(q) or 'yes')
    fb, res = run(ex.run('AB', 'Is this your cup?'))
    assert res['action'] == 'ask' and res['answer'] == 'yes' and asked == ['Is this your cup?']   # no data yet: ask
    assert fb == ['deciding', 'asking', 'waiting_for_answer']

    class Confident:
        def query(self, req):
            return {'action': 'act', 'reason': 'expected cost of acting is lower'}
    fb, res = run(logic.AskExecutor(Confident(), lambda q: 'unused').run('AB'))
    assert res['action'] == 'act' and res['answer'] == '' and fb == ['deciding']


def test_action_definitions_have_goal_result_feedback():
    for name in ('HandOver', 'Ask'):
        text = (ROOT / 'quantum_mind_interfaces' / 'action' / ('%s.action' % name)).read_text()
        assert text.count('\n---\n') == 2
