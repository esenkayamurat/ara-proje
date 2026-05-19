"""Simple Nav2 cancel coordinator for the simplified Husky NAMO architecture.

M14-C2 scope:
- Subscribes to /husky_namo/push_trigger_debug.
- Subscribes to /a200_0000/goal_pose.
- If trigger_push == true:
    - calls Nav2 NavigateToPose cancel service
    - publishes BLOCKED_STOPPED state
- New goal resets state back to NORMAL.
- Startup ignore prevents immediate false cancel.
- Does not publish cmd_vel.
- Does not execute push.
"""

import json
from typing import Optional

import rclpy
from rclpy.node import Node

from action_msgs.srv import CancelGoal
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String


class SimpleNavCancelCoordinatorNode(Node):
    """Cancels active Nav2 goal when plan-monitor trigger fires."""

    def __init__(self):
        super().__init__('simple_nav_cancel_coordinator_node')

        self.declare_parameter(
            'push_trigger_debug_topic',
            '/husky_namo/push_trigger_debug'
        )
        self.declare_parameter(
            'goal_pose_topic',
            '/a200_0000/goal_pose'
        )
        self.declare_parameter(
            'state_topic',
            '/husky_namo/simple_stop_state'
        )
        self.declare_parameter(
            'nav2_cancel_service',
            '/a200_0000/navigate_to_pose/_action/cancel_goal'
        )

        self.declare_parameter('state_publish_rate_hz', 5.0)
        self.declare_parameter('debug_log_period_s', 1.0)

        self.declare_parameter('require_goal_seen_before_cancel', True)
        self.declare_parameter('startup_ignore_duration_s', 3.0)
        self.declare_parameter('goal_reset_ignore_duration_s', 1.5)

        trigger_topic = self.get_parameter('push_trigger_debug_topic').value
        goal_topic = self.get_parameter('goal_pose_topic').value
        state_topic = self.get_parameter('state_topic').value
        cancel_service = self.get_parameter('nav2_cancel_service').value

        state_publish_rate_hz = float(
            self.get_parameter('state_publish_rate_hz').value
        )
        self.debug_log_period_s = float(
            self.get_parameter('debug_log_period_s').value
        )

        self.require_goal_seen_before_cancel = bool(
            self.get_parameter('require_goal_seen_before_cancel').value
        )
        self.startup_ignore_duration_s = float(
            self.get_parameter('startup_ignore_duration_s').value
        )
        self.goal_reset_ignore_duration_s = float(
            self.get_parameter('goal_reset_ignore_duration_s').value
        )

        self._trigger_sub = self.create_subscription(
            String,
            trigger_topic,
            self._trigger_cb,
            10
        )
        self._goal_sub = self.create_subscription(
            PoseStamped,
            goal_topic,
            self._goal_cb,
            10
        )

        self._state_pub = self.create_publisher(
            String,
            state_topic,
            10
        )

        self._cancel_client = self.create_client(
            CancelGoal,
            cancel_service
        )

        self._timer = self.create_timer(
            1.0 / state_publish_rate_hz,
            self._publish_state
        )

        self._node_start_time = self.get_clock().now()

        self._goal_seen = False
        self._latest_goal_time = None

        self._state = 'NORMAL'
        self._last_reason = 'waiting for push trigger'
        self._last_trigger_payload: Optional[dict] = None

        self._cancel_request_sent = False
        self._cancel_future = None
        self._cancel_result_text = None
        self._cancel_call_time = None

        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'simple_nav_cancel_coordinator_node M14-C2 started '
            f'(trigger={trigger_topic}, goal={goal_topic}, state={state_topic}, '
            f'cancel_service={cancel_service})'
        )
        self.get_logger().info(
            'This node cancels Nav2 goal only. It does not publish cmd_vel.'
        )

    def _goal_cb(self, msg: PoseStamped) -> None:
        self._goal_seen = True
        self._latest_goal_time = self.get_clock().now()

        self._state = 'NORMAL'
        self._last_reason = 'new goal received; state reset to NORMAL'
        self._last_trigger_payload = None

        self._cancel_request_sent = False
        self._cancel_future = None
        self._cancel_result_text = None
        self._cancel_call_time = None

        self.get_logger().warn(
            'New goal received. Cancel coordinator reset to NORMAL.'
        )

    def _trigger_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(
                f'Failed to parse push trigger JSON: {exc}'
            )
            return

        self._last_trigger_payload = payload

        trigger_push = bool(payload.get('trigger_push', False))

        if not trigger_push:
            return

        if self._is_startup_ignore_active():
            self._state = 'NORMAL'
            self._last_reason = 'startup ignore active; trigger ignored'
            return

        if self.require_goal_seen_before_cancel and not self._goal_seen:
            self._state = 'NORMAL'
            self._last_reason = 'waiting for new goal_pose after node startup'
            return

        if self._is_goal_reset_ignore_active():
            self._state = 'NORMAL'
            self._last_reason = 'goal reset ignore active; trigger ignored'
            return

        if self._state in ('CANCEL_REQUESTED', 'BLOCKED_STOPPED'):
            return

        self._send_cancel_request(payload)

    def _send_cancel_request(self, trigger_payload: dict) -> None:
        if not self._cancel_client.service_is_ready():
            self.get_logger().warn(
                'Nav2 cancel service is not ready yet. '
                'Cancel request not sent.'
            )
            self._state = 'CANCEL_FAILED'
            self._last_reason = 'nav2 cancel service not ready'
            return

        request = CancelGoal.Request()

        self._cancel_future = self._cancel_client.call_async(request)
        self._cancel_request_sent = True
        self._cancel_call_time = self.get_clock().now()
        self._cancel_result_text = None

        self._state = 'CANCEL_REQUESTED'
        self._last_reason = (
            'plan difference large and movable obstacle detected; '
            'Nav2 cancel requested'
        )

        self.get_logger().warn(
            'Nav2 cancel requested because push trigger fired. '
            f'length_ratio={trigger_payload.get("length_ratio", None)}, '
            f'length_delta_m={trigger_payload.get("length_delta_m", None)}, '
            f'mean_deviation_m={trigger_payload.get("mean_deviation_m", None)}'
        )

    def _publish_state(self) -> None:
        self._update_cancel_result_if_ready()

        payload = {
            'state': self._state,
            'reason': self._last_reason,
            'goal_seen': self._goal_seen,
            'startup_ignore_active': self._is_startup_ignore_active(),
            'goal_reset_ignore_active': self._is_goal_reset_ignore_active(),
            'cancel_request_sent': self._cancel_request_sent,
            'cancel_result': self._cancel_result_text,
            'cancel_age_s': self._cancel_age_s(),
        }

        if self._last_trigger_payload is not None:
            payload['last_trigger_push'] = bool(
                self._last_trigger_payload.get('trigger_push', False)
            )
            payload['last_trigger_reason'] = self._last_trigger_payload.get(
                'reason',
                None
            )
            payload['length_ratio'] = self._last_trigger_payload.get(
                'length_ratio',
                None
            )
            payload['length_delta_m'] = self._last_trigger_payload.get(
                'length_delta_m',
                None
            )
            payload['mean_deviation_m'] = self._last_trigger_payload.get(
                'mean_deviation_m',
                None
            )

        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._state_pub.publish(msg)

        self._log_debug_periodically(msg.data)

    def _update_cancel_result_if_ready(self) -> None:
        if self._state != 'CANCEL_REQUESTED':
            return

        if self._cancel_future is None:
            return

        if not self._cancel_future.done():
            return

        try:
            response = self._cancel_future.result()
        except Exception as exc:  # noqa: BLE001
            self._state = 'CANCEL_FAILED'
            self._last_reason = f'cancel service call failed: {exc}'
            self._cancel_result_text = 'exception'
            self.get_logger().error(self._last_reason)
            return

        return_code = int(response.return_code)
        goals_canceling_count = len(response.goals_canceling)

        self._cancel_result_text = (
            f'return_code={return_code}, '
            f'goals_canceling={goals_canceling_count}'
        )

        self._state = 'BLOCKED_STOPPED'
        self._last_reason = (
            'Nav2 cancel request completed; waiting in blocked stopped state'
        )

        self.get_logger().warn(
            'Nav2 cancel completed: '
            f'return_code={return_code}, '
            f'goals_canceling={goals_canceling_count}'
        )

    def _is_startup_ignore_active(self) -> bool:
        elapsed_s = (
            self.get_clock().now() - self._node_start_time
        ).nanoseconds / 1e9

        return elapsed_s < self.startup_ignore_duration_s

    def _is_goal_reset_ignore_active(self) -> bool:
        if self._latest_goal_time is None:
            return False

        elapsed_s = (
            self.get_clock().now() - self._latest_goal_time
        ).nanoseconds / 1e9

        return elapsed_s < self.goal_reset_ignore_duration_s

    def _cancel_age_s(self):
        if self._cancel_call_time is None:
            return None

        age_s = (
            self.get_clock().now() - self._cancel_call_time
        ).nanoseconds / 1e9

        return round(age_s, 3)

    def _log_debug_periodically(self, text: str) -> None:
        now = self.get_clock().now()
        elapsed_s = (
            now - self._last_debug_log_time
        ).nanoseconds / 1e9

        if elapsed_s >= self.debug_log_period_s:
            self.get_logger().info(text)
            self._last_debug_log_time = now


def main(args=None):
    rclpy.init(args=args)
    node = SimpleNavCancelCoordinatorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()