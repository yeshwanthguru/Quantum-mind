"""ROS 2 action servers for hand-over and ask (not yet run on a ROS 2 system; the logic is tested without ROS).

Actions (package ``quantum_mind_interfaces``):
  ~/hand_over   quantum_mind_interfaces/action/HandOver   check readiness, approach, offer, wait for grasp, release, retreat
  ~/ask         quantum_mind_interfaces/action/Ask        ask-or-act from the human-model ensemble; asks if worth it
Topics used:
  subscribes  ~/answers        std_msgs/String JSON {"order": "AB", "answers": [1, 0]}   (feeds the human models)
  subscribes  ~/grasp          std_msgs/Bool   true while the person's grasp is detected (gripper force or vision)
  subscribes  ~/heard          std_msgs/String the person's spoken answer (from a speech recogniser)
  publishes   ~/say            std_msgs/String text for the speech synthesiser
  publishes   ~/motion_stage   std_msgs/String the hand-over stage the arm controller must execute
Parameters: min_readiness (0.6), grasp_timeout_s (5.0), ask_cost (1.0), error_cost (5.0), answer_timeout_s (10.0).

The arm controller must execute the published stages and its own safety limits; this node only sequences them.

Run:  ros2 run quantum_mind_ros interaction_actions_node
      ros2 action send_goal /interaction/hand_over quantum_mind_interfaces/action/HandOver "{object_id: cup, readiness: 0.8}" --feedback
"""
import json
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Bool, String

from quantum_mind.applications.robotics import HumanModelService
from quantum_mind_interfaces.action import Ask, HandOver

from .interaction_logic import AskExecutor, HandOverExecutor


class InteractionActions(Node):
    def __init__(self):
        super().__init__('interaction')
        for name, default in (('min_readiness', 0.6), ('grasp_timeout_s', 5.0), ('ask_cost', 1.0), ('error_cost', 5.0),
                              ('answer_timeout_s', 10.0)):
            self.declare_parameter(name, default)
        p = lambda n: float(self.get_parameter(n).value)                 # noqa: E731
        group = ReentrantCallbackGroup()
        self.grasp, self.heard = False, None
        self.service = HumanModelService()
        self.say_pub = self.create_publisher(String, '~/say', 10)
        self.stage_pub = self.create_publisher(String, '~/motion_stage', 10)
        self.create_subscription(String, '~/answers', lambda m: self._safe(lambda: self.service.add_answer(json.loads(m.data))), 10)
        self.create_subscription(Bool, '~/grasp', lambda m: setattr(self, 'grasp', bool(m.data)), 10, callback_group=group)
        self.create_subscription(String, '~/heard', lambda m: setattr(self, 'heard', m.data), 10, callback_group=group)
        self.handover = HandOverExecutor(motion=self._motion, grasp_detected=self._grasp_poll, min_readiness=p('min_readiness'),
                                         grasp_timeout_steps=max(1, int(p('grasp_timeout_s') / 0.1)),
                                         start_grasp_wait=self._forget_grasp)
        self.ask = AskExecutor(self.service, self._say_and_listen, p('ask_cost'), p('error_cost'))
        self.answer_timeout = p('answer_timeout_s')
        ActionServer(self, HandOver, '~/hand_over', self.run_handover, callback_group=group,
                     cancel_callback=lambda _: CancelResponse.ACCEPT)
        ActionServer(self, Ask, '~/ask', self.run_ask, callback_group=group, cancel_callback=lambda _: CancelResponse.ACCEPT)

    def _safe(self, f):
        try:
            f()
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self.get_logger().warning('ignored message: %s' % e)

    def _motion(self, stage):
        self.stage_pub.publish(String(data=stage))
        return True

    def _forget_grasp(self):
        """A grasp reported before the object was offered must not release it."""
        self.grasp = False

    def _grasp_poll(self):
        time.sleep(0.1)
        return self.grasp

    def _say_and_listen(self, text):
        self.heard = None
        self.say_pub.publish(String(data=text))
        t0 = time.monotonic()
        while self.heard is None and time.monotonic() - t0 < self.answer_timeout:
            time.sleep(0.05)
        return self.heard or ''

    def run_handover(self, handle):
        g = handle.request
        result = HandOver.Result()
        for item in self.handover.run(g.readiness, g.min_readiness, cancelled=lambda: handle.is_cancel_requested):
            if isinstance(item, tuple):
                handle.publish_feedback(HandOver.Feedback(stage=item[0], progress=float(item[1])))
                continue
            result.success, result.outcome, result.reason = item['success'], item['outcome'], item['reason']
        if result.outcome == 'cancelled':
            handle.canceled()
        elif result.success:
            handle.succeed()
        else:
            handle.abort()
        return result

    def run_ask(self, handle):
        g = handle.request
        result = Ask.Result()
        for item in self.ask.run(g.order or 'AB', g.question, g.ask_cost, g.error_cost):
            if isinstance(item, str):
                handle.publish_feedback(Ask.Feedback(stage=item))
                continue
            result.action, result.reason, result.answer, result.decision_json = (item['action'], item['reason'], item['answer'],
                                                                                 item['decision_json'])
        handle.succeed()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = InteractionActions()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
