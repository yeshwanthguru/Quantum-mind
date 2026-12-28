"""ROS-free logic of the hand-over and ask action servers, so it can be tested without ROS 2.

The decisions are classical by default: the hand-over is offered only if the perceived readiness clears a threshold, and
the ask decision is :meth:`quantum_mind.applications.robotics.HumanModelService.query` (expected cost of asking against
acting under the fitted human models). Robot motions and speech are callables supplied by the node (or a test).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Callable, Iterator

HANDOVER_STAGES = ('approach', 'offer', 'wait_for_grasp', 'release', 'retreat')


@dataclass
class HandOverExecutor:
    """Runs one hand-over as a sequence of stages.

    ``motion(stage) -> bool`` performs a stage on the robot and returns False on failure; ``grasp_detected() -> bool`` is
    polled during ``wait_for_grasp`` up to ``grasp_timeout_steps`` times and must report a grasp seen *after* that stage began
    (``start_grasp_wait()``, if given, is called first so that the node can forget older messages); ``cancelled() -> bool`` is
    checked between stages and while waiting for the grasp.
    """
    motion: Callable[[str], bool]
    grasp_detected: Callable[[], bool]
    min_readiness: float = 0.6
    grasp_timeout_steps: int = 50
    log: list = field(default_factory=list)
    start_grasp_wait: Callable[[], None] | None = None

    def run(self, readiness: float, min_readiness: float = 0.0, cancelled: Callable[[], bool] = lambda: False
            ) -> Iterator[tuple[str, float] | dict]:
        """Yields ``(stage, progress)`` feedback and finally a result dict ``{success, outcome, reason}``."""
        yield ('check', 0.0)
        if not (math.isfinite(min_readiness) and 0.0 <= min_readiness <= 1.0 and 0.0 <= self.min_readiness <= 1.0):
            yield dict(success=False, outcome='aborted', reason='min_readiness must be in [0, 1]')
            return
        threshold = max(min_readiness, self.min_readiness)            # a goal can ask for more caution, never for less
        if not 0.0 <= readiness <= 1.0:
            yield dict(success=False, outcome='aborted', reason='readiness must be in [0, 1]')
            return
        if readiness < threshold:
            yield dict(success=False, outcome='declined_ask_first',
                       reason='readiness %.2f below %.2f: ask the person before offering' % (readiness, threshold))
            return
        for i, stage in enumerate(HANDOVER_STAGES):
            if cancelled():
                self.motion('retreat')
                yield dict(success=False, outcome='cancelled', reason='cancelled before %s' % stage)
                return
            if stage == 'wait_for_grasp' and self.start_grasp_wait is not None:
                self.start_grasp_wait()
            yield (stage, i / len(HANDOVER_STAGES))
            if stage == 'wait_for_grasp':
                for _ in range(self.grasp_timeout_steps):
                    if cancelled():
                        self.motion('retreat')
                        yield dict(success=False, outcome='cancelled', reason='cancelled while waiting for the grasp')
                        return
                    if self.grasp_detected():
                        break
                else:
                    self.motion('retreat')
                    yield dict(success=False, outcome='timeout', reason='no grasp detected; object kept')
                    return
                continue
            if not self.motion(stage):
                self.motion('retreat')
                yield dict(success=False, outcome='aborted', reason='motion failed at %s' % stage)
                return
            self.log.append(stage)
        yield dict(success=True, outcome='handed_over', reason='grasp detected and object released')


@dataclass
class AskExecutor:
    """Decides ask-or-act with a :class:`HumanModelService` and, if asking, asks through ``say_and_listen``."""
    service: object
    say_and_listen: Callable[[str], str]
    ask_cost: float = 1.0
    error_cost: float = 5.0

    def run(self, order: str, question: str = '', ask_cost: float = 0.0, error_cost: float = 0.0
            ) -> Iterator[str | dict]:
        yield 'deciding'
        req = {'order': order, 'ask_cost': ask_cost or self.ask_cost, 'error_cost': error_cost or self.error_cost}
        try:
            reply = self.service.query(req)                       # type: ignore[attr-defined]
        except (ValueError, TypeError) as e:
            reply = {'action': 'ask', 'reason': 'bad query: %s' % e}
        decision = reply.get('decision', reply)
        action = decision.get('action', 'ask')
        answer = ''
        if action == 'ask':
            yield 'asking'
            answer = self.say_and_listen(question or 'Can you confirm before I go on?')
            yield 'waiting_for_answer'
        yield dict(action=action, reason=str(decision.get('reason', '')), answer=answer, decision_json=json.dumps(reply))
