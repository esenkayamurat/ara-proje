"""Plan monitor for the simplified Husky NAMO architecture.

Responsibilities:
- Subscribes to Nav2 global plan.
- Subscribes to movable obstacle detections.
- Subscribes to /a200_0000/goal_pose.
- Subscribes to /husky_namo/push_episode_state.
- Stores the first valid plan after a goal as baseline.
- Compares current Nav2 plan with baseline.
- Publishes debug JSON.
- Publishes push trigger JSON.

Important:
- While push episode is active, new push triggers are suppressed.
"""

import json
import math
from typing import Optional

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray


class PlanMonitorNode(Node):
    """Monitors Nav2 plan changes and movable obstacle detections."""

    def __init__(self):
        super().__init__('plan_monitor_node')

        self.declare_parameter('global_path_topic', '/a200_0000/plan')
        self.declare_parameter('detection_topic', '/husky_namo/detections')
        self.declare_parameter('goal_pose_topic', '/a200_0000/goal_pose')
        self.declare_parameter('push_episode_state_topic', '/husky_namo/push_episode_state')

        self.declare_parameter('plan_monitor_debug_topic', '/husky_namo/plan_monitor_debug')
        self.declare_parameter('push_trigger_debug_topic', '/husky_namo/push_trigger_debug')

        self.declare_parameter('monitor_rate_hz', 5.0)
        self.declare_parameter('debug_log_period_s', 1.0)

        self.declare_parameter('min_plan_points', 5)
        self.declare_parameter('min_baseline_length_m', 0.5)

        self.declare_parameter('length_ratio_trigger_threshold', 1.60)
        self.declare_parameter('length_delta_trigger_threshold_m', 3.0)
        self.declare_parameter('mean_deviation_trigger_threshold_m', 1.10)

        self.declare_parameter('detection_timeout_s', 1.0)
        self.declare_parameter('ready_class_id', 'READY_TO_PUSH')
        self.declare_parameter('far_class_id', 'FAR')
        self.declare_parameter('min_detection_area_ratio', 0.005)

        self.declare_parameter('trigger_cooldown_s', 5.0)
        self.declare_parameter('enable_push_trigger', True)

        self.declare_parameter('auto_reset_baseline_when_plan_improves', True)
        self.declare_parameter('baseline_accept_ratio', 1.15)

        self.declare_parameter('require_goal_seen_before_trigger', True)
        self.declare_parameter('startup_ignore_duration_s', 3.0)
        self.declare_parameter('goal_reset_grace_s', 2.0)

        path_topic = self.get_parameter('global_path_topic').value
        detection_topic = self.get_parameter('detection_topic').value
        goal_topic = self.get_parameter('goal_pose_topic').value
        episode_state_topic = self.get_parameter('push_episode_state_topic').value
        plan_debug_topic = self.get_parameter('plan_monitor_debug_topic').value
        trigger_debug_topic = self.get_parameter('push_trigger_debug_topic').value

        monitor_rate_hz = float(self.get_parameter('monitor_rate_hz').value)
        self.debug_log_period_s = float(self.get_parameter('debug_log_period_s').value)

        self.min_plan_points = int(self.get_parameter('min_plan_points').value)
        self.min_baseline_length_m = float(self.get_parameter('min_baseline_length_m').value)

        self.length_ratio_trigger_threshold = float(
            self.get_parameter('length_ratio_trigger_threshold').value
        )
        self.length_delta_trigger_threshold_m = float(
            self.get_parameter('length_delta_trigger_threshold_m').value
        )
        self.mean_deviation_trigger_threshold_m = float(
            self.get_parameter('mean_deviation_trigger_threshold_m').value
        )

        self.detection_timeout_s = float(self.get_parameter('detection_timeout_s').value)
        self.ready_class_id = str(self.get_parameter('ready_class_id').value)
        self.far_class_id = str(self.get_parameter('far_class_id').value)
        self.min_detection_area_ratio = float(
            self.get_parameter('min_detection_area_ratio').value
        )

        self.trigger_cooldown_s = float(self.get_parameter('trigger_cooldown_s').value)
        self.enable_push_trigger = bool(self.get_parameter('enable_push_trigger').value)

        self.auto_reset_baseline_when_plan_improves = bool(
            self.get_parameter('auto_reset_baseline_when_plan_improves').value
        )
        self.baseline_accept_ratio = float(self.get_parameter('baseline_accept_ratio').value)

        self.require_goal_seen_before_trigger = bool(
            self.get_parameter('require_goal_seen_before_trigger').value
        )
        self.startup_ignore_duration_s = float(
            self.get_parameter('startup_ignore_duration_s').value
        )
        self.goal_reset_grace_s = float(self.get_parameter('goal_reset_grace_s').value)

        self._path_sub = self.create_subscription(Path, path_topic, self._path_cb, 10)
        self._detection_sub = self.create_subscription(
            Detection3DArray,
            detection_topic,
            self._detection_cb,
            10
        )
        self._goal_sub = self.create_subscription(PoseStamped, goal_topic, self._goal_cb, 10)
        self._episode_state_sub = self.create_subscription(
            String,
            episode_state_topic,
            self._episode_state_cb,
            10
        )

        self._plan_debug_pub = self.create_publisher(String, plan_debug_topic, 10)
        self._trigger_debug_pub = self.create_publisher(String, trigger_debug_topic, 10)

        self._timer = self.create_timer(1.0 / monitor_rate_hz, self._tick)

        self._node_start_time = self.get_clock().now()

        self._goal_seen = False
        self._latest_goal: Optional[PoseStamped] = None
        self._latest_goal_time = None

        self._baseline_plan: Optional[Path] = None
        self._baseline_length_m = 0.0
        self._baseline_stamp = None

        self._latest_plan: Optional[Path] = None
        self._latest_plan_length_m = 0.0
        self._latest_plan_time = None

        self._latest_detection_class: Optional[str] = None
        self._latest_detection_area_ratio = 0.0
        self._latest_detection_error_x = 0.0
        self._latest_detection_time = None

        self._push_episode_state = 'NORMAL'
        self._push_episode_active = False
        self._latest_episode_payload: Optional[dict] = None

        self._last_trigger_time = None
        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'plan_monitor_node started '
            f'(path={path_topic}, detections={detection_topic}, '
            f'goal={goal_topic}, episode_state={episode_state_topic})'
        )

    def _goal_cb(self, msg: PoseStamped) -> None:
        self._goal_seen = True
        self._latest_goal = msg
        self._latest_goal_time = self.get_clock().now()

        self._baseline_plan = None
        self._baseline_length_m = 0.0
        self._baseline_stamp = None

        self._latest_plan = None
        self._latest_plan_length_m = 0.0
        self._latest_plan_time = None

        self._last_trigger_time = None

        self.get_logger().warn(
            'New goal received. Baseline plan reset. Waiting for fresh Nav2 plan.'
        )

    def _episode_state_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Failed to parse push episode state JSON: {exc}')
            return

        self._latest_episode_payload = payload
        self._push_episode_state = str(payload.get('state', 'UNKNOWN'))
        self._push_episode_active = bool(payload.get('episode_active', False))

    def _path_cb(self, msg: Path) -> None:
        if len(msg.poses) < self.min_plan_points:
            return

        length_m = self._compute_path_length(msg)

        if length_m < self.min_baseline_length_m:
            return

        self._latest_plan = msg
        self._latest_plan_length_m = length_m
        self._latest_plan_time = self.get_clock().now()

        if (
            self._baseline_plan is None
            and not self._is_startup_ignore_active()
            and not self._is_goal_reset_grace_active()
            and self._goal_seen_or_not_required()
        ):
            self._set_baseline_plan(msg, length_m, reason='first valid plan after goal')

    def _detection_cb(self, msg: Detection3DArray) -> None:
        if len(msg.detections) == 0:
            return

        detection = msg.detections[0]

        if len(detection.results) == 0:
            return

        hypothesis = detection.results[0].hypothesis

        self._latest_detection_class = hypothesis.class_id
        self._latest_detection_area_ratio = float(hypothesis.score)
        self._latest_detection_error_x = float(detection.bbox.center.position.x)
        self._latest_detection_time = self.get_clock().now()

    def _tick(self) -> None:
        self._maybe_initialize_baseline_from_latest_plan()

        plan_payload = self._make_plan_monitor_payload()
        trigger_payload = self._make_push_trigger_payload(plan_payload)

        if (
            self.auto_reset_baseline_when_plan_improves
            and trigger_payload.get('trigger_push', False) is False
        ):
            self._maybe_accept_current_plan_as_baseline(plan_payload)

        plan_msg = String()
        plan_msg.data = json.dumps(plan_payload, ensure_ascii=False)
        self._plan_debug_pub.publish(plan_msg)

        trigger_msg = String()
        trigger_msg.data = json.dumps(trigger_payload, ensure_ascii=False)
        self._trigger_debug_pub.publish(trigger_msg)

        self._log_debug_periodically(trigger_msg.data)

    def _maybe_initialize_baseline_from_latest_plan(self) -> None:
        if self._baseline_plan is not None:
            return

        if self._latest_plan is None:
            return

        if self._is_startup_ignore_active():
            return

        if self._is_goal_reset_grace_active():
            return

        if not self._goal_seen_or_not_required():
            return

        self._set_baseline_plan(
            self._latest_plan,
            self._latest_plan_length_m,
            reason='latest valid plan after grace'
        )

    def _make_plan_monitor_payload(self) -> dict:
        movable_seen = self._is_movable_obstacle_seen()

        base = {
            'goal_seen': self._goal_seen,
            'startup_ignore_active': self._is_startup_ignore_active(),
            'goal_reset_grace_active': self._is_goal_reset_grace_active(),
            'push_episode_state': self._push_episode_state,
            'push_episode_active': self._push_episode_active,
            'push_episode_suppresses_trigger': self._push_episode_suppresses_trigger(),
            'movable_obstacle_seen': movable_seen,
            'detection_class': self._latest_detection_class,
            'detection_area_ratio': round(self._latest_detection_area_ratio, 4),
            'detection_error_x': round(self._latest_detection_error_x, 4),
            'detection_fresh': self._is_detection_fresh(),
        }

        if self._baseline_plan is None:
            return {
                **base,
                'baseline_available': False,
                'current_plan_available': self._latest_plan is not None,
                'reason': 'baseline plan is not available yet',
            }

        if self._latest_plan is None:
            return {
                **base,
                'baseline_available': True,
                'current_plan_available': False,
                'reason': 'current plan is not available yet',
                'baseline_length_m': round(self._baseline_length_m, 4),
            }

        length_delta_m = self._latest_plan_length_m - self._baseline_length_m

        if self._baseline_length_m > 1e-6:
            length_ratio = self._latest_plan_length_m / self._baseline_length_m
        else:
            length_ratio = 1.0

        mean_deviation_m = self._compute_mean_plan_deviation(
            baseline=self._baseline_plan,
            current=self._latest_plan
        )

        length_ratio_large = length_ratio >= self.length_ratio_trigger_threshold
        length_delta_large = length_delta_m >= self.length_delta_trigger_threshold_m
        mean_deviation_large = mean_deviation_m >= self.mean_deviation_trigger_threshold_m

        plan_difference_large = (
            length_ratio_large
            or length_delta_large
            or mean_deviation_large
        )

        return {
            **base,
            'baseline_available': True,
            'current_plan_available': True,

            'baseline_length_m': round(self._baseline_length_m, 4),
            'current_length_m': round(self._latest_plan_length_m, 4),
            'length_delta_m': round(length_delta_m, 4),
            'length_ratio': round(length_ratio, 4),
            'mean_deviation_m': round(mean_deviation_m, 4),

            'length_ratio_large': length_ratio_large,
            'length_delta_large': length_delta_large,
            'mean_deviation_large': mean_deviation_large,
            'plan_difference_large': plan_difference_large,

            'baseline_age_s': self._age_from_stamp(self._baseline_stamp),
            'plan_age_s': self._age_from_stamp(self._latest_plan_time),
            'goal_age_s': self._age_from_stamp(self._latest_goal_time),
        }

    def _make_push_trigger_payload(self, plan_payload: dict) -> dict:
        if not self.enable_push_trigger:
            return {
                'trigger_push': False,
                'reason': 'push trigger disabled',
                'mode': 'DEBUG_ONLY',
            }

        if self._push_episode_suppresses_trigger():
            return {
                'trigger_push': False,
                'reason': 'push episode active; trigger suppressed',
                'mode': 'DEBUG_ONLY',
                'push_episode_state': self._push_episode_state,
                **self._copy_relevant_plan_fields(plan_payload),
            }

        if self._is_startup_ignore_active():
            return {
                'trigger_push': False,
                'reason': 'startup ignore active',
                'mode': 'DEBUG_ONLY',
                'startup_ignore_remaining_s': round(self._startup_ignore_remaining_s(), 3),
            }

        if not self._goal_seen_or_not_required():
            return {
                'trigger_push': False,
                'reason': 'waiting for a new goal_pose after node startup',
                'mode': 'DEBUG_ONLY',
            }

        if self._is_goal_reset_grace_active():
            return {
                'trigger_push': False,
                'reason': 'goal reset grace active',
                'mode': 'DEBUG_ONLY',
                'goal_grace_remaining_s': round(self._goal_reset_grace_remaining_s(), 3),
            }

        if not plan_payload.get('baseline_available', False):
            return {
                'trigger_push': False,
                'reason': 'baseline plan unavailable',
                'mode': 'DEBUG_ONLY',
            }

        if not plan_payload.get('current_plan_available', False):
            return {
                'trigger_push': False,
                'reason': 'current plan unavailable',
                'mode': 'DEBUG_ONLY',
            }

        if not plan_payload.get('movable_obstacle_seen', False):
            return {
                'trigger_push': False,
                'reason': 'no fresh movable obstacle detection',
                'mode': 'DEBUG_ONLY',
                **self._copy_relevant_plan_fields(plan_payload),
            }

        if not plan_payload.get('plan_difference_large', False):
            return {
                'trigger_push': False,
                'reason': 'plan difference is below threshold',
                'mode': 'DEBUG_ONLY',
                **self._copy_relevant_plan_fields(plan_payload),
            }

        if self._is_trigger_cooldown_active():
            return {
                'trigger_push': False,
                'reason': 'trigger cooldown active',
                'mode': 'DEBUG_ONLY',
                'cooldown_remaining_s': round(self._trigger_cooldown_remaining_s(), 3),
                **self._copy_relevant_plan_fields(plan_payload),
            }

        self._last_trigger_time = self.get_clock().now()

        return {
            'trigger_push': True,
            'reason': 'plan difference is large and movable obstacle is detected',
            'mode': 'DEBUG_ONLY',
            **self._copy_relevant_plan_fields(plan_payload),
        }

    def _push_episode_suppresses_trigger(self) -> bool:
        suppress_states = {
            'BLOCKED_STOPPED',
            'ANALYZE',
            'PUSH_PLAN_READY',
            'FALLBACK',

            'APPROACH',
            'APPROACH_REQUESTED',
            'APPROACH_ACTIVE',
            'APPROACH_SUCCEEDED',
            'APPROACH_FAILED',
            'APPROACH_SKIPPED',

            'INITIALPOSE_RESET',
            'WAIT_AFTER_INITIALPOSE',

            'ALIGN_PUSH_YAW_READY',
            'ALIGN_PUSH_YAW',

            'CONTACT_APPROACH_READY',
            'CONTACT_APPROACH',

            'ALIGN_READY',
            'EXECUTE_READY',
            'EXECUTE_PUSH',
            'EXECUTE_BLOCKED',

            'RECOVER',
            'FINAL_STOP',
            'VERIFY_READY',
            'CLEAR_COSTMAPS',
            'WAIT_AFTER_CLEAR',
            'VERIFY_DONE',

            'RESUME_REQUESTED',
            'RESUME_ACTIVE',
            'RESUME_PLAN_VERIFY',
            'RESUME_SUCCEEDED',
            'RESUME_FAILED',

            'REPEAT_PUSH_NEEDED',
        }

        return self._push_episode_active or self._push_episode_state in suppress_states

    @staticmethod
    def _copy_relevant_plan_fields(plan_payload: dict) -> dict:
        return {
            'baseline_length_m': plan_payload.get('baseline_length_m', None),
            'current_length_m': plan_payload.get('current_length_m', None),
            'length_delta_m': plan_payload.get('length_delta_m', None),
            'length_ratio': plan_payload.get('length_ratio', None),
            'mean_deviation_m': plan_payload.get('mean_deviation_m', None),
            'plan_difference_large': plan_payload.get('plan_difference_large', None),
            'detection_class': plan_payload.get('detection_class', None),
            'detection_area_ratio': plan_payload.get('detection_area_ratio', None),
            'detection_error_x': plan_payload.get('detection_error_x', None),
            'goal_seen': plan_payload.get('goal_seen', None),
            'push_episode_state': plan_payload.get('push_episode_state', None),
        }

    def _maybe_accept_current_plan_as_baseline(self, plan_payload: dict) -> None:
        if self._latest_plan is None:
            return

        if self._baseline_plan is None:
            return

        length_ratio = plan_payload.get('length_ratio', None)

        if length_ratio is None:
            return

        if length_ratio <= self.baseline_accept_ratio:
            return

    def _set_baseline_plan(self, plan: Path, length_m: float, reason: str) -> None:
        self._baseline_plan = plan
        self._baseline_length_m = length_m
        self._baseline_stamp = self.get_clock().now()

        self.get_logger().warn(
            f'Baseline plan stored ({reason}): length={length_m:.3f} m, '
            f'points={len(plan.poses)}'
        )

    @staticmethod
    def _compute_path_length(path: Path) -> float:
        if len(path.poses) < 2:
            return 0.0

        total = 0.0

        for i in range(1, len(path.poses)):
            p0 = path.poses[i - 1].pose.position
            p1 = path.poses[i].pose.position
            total += math.hypot(p1.x - p0.x, p1.y - p0.y)

        return total

    def _compute_mean_plan_deviation(self, baseline: Path, current: Path) -> float:
        baseline_points = [
            (pose.pose.position.x, pose.pose.position.y)
            for pose in baseline.poses
        ]
        current_points = [
            (pose.pose.position.x, pose.pose.position.y)
            for pose in current.poses
        ]

        if len(baseline_points) == 0 or len(current_points) == 0:
            return 0.0

        sample_count = min(30, len(current_points))

        if sample_count <= 1:
            sample_indices = [0]
        else:
            step = (len(current_points) - 1) / float(sample_count - 1)
            sample_indices = [
                int(round(i * step))
                for i in range(sample_count)
            ]

        distances = []

        for index in sample_indices:
            cx, cy = current_points[index]
            nearest_distance = self._nearest_distance_to_points(
                x=cx,
                y=cy,
                points=baseline_points
            )
            distances.append(nearest_distance)

        if len(distances) == 0:
            return 0.0

        return sum(distances) / len(distances)

    @staticmethod
    def _nearest_distance_to_points(
        x: float,
        y: float,
        points: list[tuple[float, float]]
    ) -> float:
        min_dist = float('inf')

        for px, py in points:
            dist = math.hypot(px - x, py - y)
            if dist < min_dist:
                min_dist = dist

        if not math.isfinite(min_dist):
            return 0.0

        return min_dist

    def _is_movable_obstacle_seen(self) -> bool:
        if not self._is_detection_fresh():
            return False

        if self._latest_detection_class not in (self.ready_class_id, self.far_class_id):
            return False

        if self._latest_detection_area_ratio < self.min_detection_area_ratio:
            return False

        return True

    def _is_detection_fresh(self) -> bool:
        if self._latest_detection_time is None:
            return False

        age_s = (
            self.get_clock().now() - self._latest_detection_time
        ).nanoseconds / 1e9

        return age_s <= self.detection_timeout_s

    def _goal_seen_or_not_required(self) -> bool:
        if not self.require_goal_seen_before_trigger:
            return True

        return self._goal_seen

    def _is_startup_ignore_active(self) -> bool:
        return self._startup_ignore_remaining_s() > 0.0

    def _startup_ignore_remaining_s(self) -> float:
        elapsed_s = (
            self.get_clock().now() - self._node_start_time
        ).nanoseconds / 1e9

        return max(0.0, self.startup_ignore_duration_s - elapsed_s)

    def _is_goal_reset_grace_active(self) -> bool:
        return self._goal_reset_grace_remaining_s() > 0.0

    def _goal_reset_grace_remaining_s(self) -> float:
        if self._latest_goal_time is None:
            return 0.0

        elapsed_s = (
            self.get_clock().now() - self._latest_goal_time
        ).nanoseconds / 1e9

        return max(0.0, self.goal_reset_grace_s - elapsed_s)

    def _is_trigger_cooldown_active(self) -> bool:
        return self._trigger_cooldown_remaining_s() > 0.0

    def _trigger_cooldown_remaining_s(self) -> float:
        if self._last_trigger_time is None:
            return 0.0

        elapsed_s = (
            self.get_clock().now() - self._last_trigger_time
        ).nanoseconds / 1e9

        return max(0.0, self.trigger_cooldown_s - elapsed_s)

    def _age_from_stamp(self, stamp) -> Optional[float]:
        if stamp is None:
            return None

        age_s = (
            self.get_clock().now() - stamp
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
    node = PlanMonitorNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()