# ROS 2 integration (`quantum_mind_ros`)

A ROS 2 (`ament_python`) package with one node, `human_model_node`, that serves Quantum Mind's
`HumanModelService`: it collects people's answers, refits the human-model ensemble, and answers
queries with a predicted answer distribution, its uncertainty and an ask-or-act decision.

| Topic | Type | Content |
|---|---|---|
| `/human_model/answers` (subscribed) | `std_msgs/String` | JSON `{"order": "AB", "answers": [1, 0]}` (1 = yes, in the order asked) |
| `/human_model/query` (subscribed) | `std_msgs/String` | JSON `{"order": "AB", "ask_cost": 1, "error_cost": 3}` (fields optional) |
| `/human_model/decision` (published) | `std_msgs/String` | JSON reply: `prediction`, `p_first_yes`, `uncertainty`, `weights`, `action`, `reason` |

The human-model node uses only standard messages, so it needs no interface package. The action servers below do.

```bash
# in a ROS 2 workspace (Humble or later), with Quantum Mind installed in the same Python environment
cp -r integrations/ros2/quantum_mind_ros ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select quantum_mind_ros && source install/setup.bash
ros2 launch quantum_mind_ros human_model.launch.py
ros2 topic pub --once /human_model/answers std_msgs/String "{data: '{\"order\": \"AB\", \"answers\": [1, 0]}'}"
ros2 topic pub --once /human_model/query std_msgs/String "{data: '{\"order\": \"AB\"}'}"
ros2 topic echo /human_model/decision
```

**Testing status.** The service logic (`quantum_mind.applications.robotics.HumanModelService`) is tested in
the package's CI, and the node's callbacks are tested there with stand-in `rclpy` and `std_msgs`
modules (`tests/test_ros2_node.py`). The package has not yet been built and run in a ROS 2
installation; please report problems via the issue tracker.

## Hand-over and ask action servers (`interaction_actions_node`)

Two action servers, defined in the interface package `quantum_mind_interfaces` (`action/HandOver.action`, `action/Ask.action`):

| Action | What it does |
|---|---|
| `/interaction/hand_over` | refuses to offer if the perceived readiness is below `min_readiness` (outcome `declined_ask_first`); otherwise publishes the stages approach, offer, wait for grasp, release, retreat on `~/motion_stage`, waits for `~/grasp` (std_msgs/Bool) up to `grasp_timeout_s`, and retreats while keeping the object on timeout, failure or cancel |
| `/interaction/ask` | decides ask-or-act with `HumanModelService.query` (fed by `~/answers`); if asking, publishes the question on `~/say` and waits for `~/heard` |

The decisions are classical (a readiness threshold and expected cost under the fitted human models). CCQDF is not used here:
in `benchmarks/results/ccqdf_qpdm/` it cost more than the classical rule. The node only sequences stages; the arm controller
must enforce its own limits.

```bash
cp -r integrations/ros2/quantum_mind_interfaces integrations/ros2/quantum_mind_ros ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select quantum_mind_interfaces quantum_mind_ros && source install/setup.bash
ros2 run quantum_mind_ros interaction_actions_node
ros2 action send_goal /interaction/hand_over quantum_mind_interfaces/action/HandOver "{object_id: cup, readiness: 0.8}" --feedback
```

**Testing status.** The logic (`quantum_mind_ros/interaction_logic.py`) is tested without ROS in `tests/test_ros_interaction.py`.
The node and the interface package have not been built or run on a ROS 2 system.
