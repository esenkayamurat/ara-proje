"""Pre-push pose planner for Husky NAMO.

M13-B scope:
- Subscribes to tracked obstacle JSON.
- Subscribes to decision debug JSON.
- Subscribes to Nav2 global path.
- If decision == PUSH_CANDIDATE:
    - If blocking_source is MISSION_CORRIDOR or BOTH:
        use robot->goal direction as push direction.
    - If blocking_source is PATH:
        use global path tangent as push direction.
    - Computes pre_push_pose behind the object.
    - Publishes /husky_namo/pre_push_pose.
    - Publishes /husky_namo/pre_push_debug JSON.

This node does not move the robot.
It does not send Nav2 actions.
It does not modify FSM state.
"""

import json
import math
from typing import Optional

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String


class PrePushPlannerNode(Node):
    """Computes candidate pre-push pose for an interactive movable obstacle."""

    def __init__(self):
        super().__init__('pre_push_planner_node')

        self.declare_parameter(
            'tracked_obstacle_topic',
            '/husky_namo/tracked_obstacle'
        )
        self.declare_parameter(
            'decision_debug_topic',
            '/husky_namo/decision_debug'
        )
        self.declare_parameter(
            'global_path_topic',
            '/a200_0000/plan'
        )

        self.declare_parameter(
            'pre_push_pose_topic',
            '/husky_namo/pre_push_pose'
        )
        self.declare_parameter(
            'pre_push_debug_topic',
            '/husky_namo/pre_push_debug'
        )

        self.declare_parameter('planning_rate_hz', 5.0)
        self.declare_parameter('debug_log_period_s', 1.0)

        self.declare_parameter('tracked_timeout_s', 1.5)
        self.declare_parameter('decision_timeout_s', 1.5)
        self.declare_parameter('path_timeout_s', 2.0)

        self.declare_parameter('required_decision', 'PUSH_CANDIDATE')

        self.declare_parameter('pre_push_standoff_m', 1.00)
        self.declare_parameter('min_pre_push_distance_from_robot_m', 0.30)
        self.declare_parameter('max_pre_push_distance_from_robot_m', 8.00)

        self.declare_parameter('path_tangent_lookahead_points', 8)
        self.declare_parameter('max_object_to_path_distance_m', 1.20)

        # M13-B parameters.
        self.declare_parameter('use_mission_direction_when_available', True)
        self.declare_parameter('prefer_mission_direction_for_both', True)

        tracked_topic = self.get_parameter('tracked_obstacle_topic').value
        decision_topic = self.get_parameter('decision_debug_topic').value
        path_topic = self.get_parameter('global_path_topic').value

        pre_push_pose_topic = self.get_parameter('pre_push_pose_topic').value
        pre_push_debug_topic = self.get_parameter('pre_push_debug_topic').value

        planning_rate_hz = float(
            self.get_parameter('planning_rate_hz').value
        )
        self.debug_log_period_s = float(
            self.get_parameter('debug_log_period_s').value
        )

        self.tracked_timeout_s = float(
            self.get_parameter('tracked_timeout_s').value
        )
        self.decision_timeout_s = float(
            self.get_parameter('decision_timeout_s').value
        )
        self.path_timeout_s = float(
            self.get_parameter('path_timeout_s').value
        )

        self.required_decision = str(
            self.get_parameter('required_decision').value
        )

        self.pre_push_standoff_m = float(
            self.get_parameter('pre_push_standoff_m').value
        )
        self.min_pre_push_distance_from_robot_m = float(
            self.get_parameter('min_pre_push_distance_from_robot_m').value
        )
        self.max_pre_push_distance_from_robot_m = float(
            self.get_parameter('max_pre_push_distance_from_robot_m').value
        )

        self.path_tangent_lookahead_points = int(
            self.get_parameter('path_tangent_lookahead_points').value
        )
        self.max_object_to_path_distance_m = float(
            self.get_parameter('max_object_to_path_distance_m').value
        )

        self.use_mission_direction_when_available = bool(
            self.get_parameter('use_mission_direction_when_available').value
        )
        self.prefer_mission_direction_for_both = bool(
            self.get_parameter('prefer_mission_direction_for_both').value
        )

        self._tracked_sub = self.create_subscription(
            String,
            tracked_topic,
            self._tracked_cb,
            10
        )
        self._decision_sub = self.create_subscription(
            String,
            decision_topic,
            self._decision_cb,
            10
        )
        self._path_sub = self.create_subscription(
            Path,
            path_topic,
            self._path_cb,
            10
        )

        self._pre_push_pose_pub = self.create_publisher(
            PoseStamped,
            pre_push_pose_topic,
            10
        )
        self._pre_push_debug_pub = self.create_publisher(
            String,
            pre_push_debug_topic,
            10
        )

        self._timer = self.create_timer(
            1.0 / planning_rate_hz,
            self._tick
        )

        self._latest_tracked: Optional[dict] = None
        self._latest_tracked_time = None

        self._latest_decision: Optional[dict] = None
        self._latest_decision_time = None

        self._latest_path: Optional[Path] = None
        self._latest_path_time = None

        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'pre_push_planner_node M13-B started '
            f'(tracked={tracked_topic}, decision={decision_topic}, '
            f'path={path_topic}, pose_out={pre_push_pose_topic}, '
            f'debug_out={pre_push_debug_topic})'
        )
        self.get_logger().info(
            f'required_decision={self.required_decision}, '
            f'standoff={self.pre_push_standoff_m:.2f} m, '
            f'use_mission_direction={self.use_mission_direction_when_available}, '
            f'prefer_mission_for_both={self.prefer_mission_direction_for_both}'
        )

    def _tracked_cb(self, msg: String) -> None:
        try:
            self._latest_tracked = json.loads(msg.data)
            self._latest_tracked_time = self.get_clock().now()
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Failed to parse tracked JSON: {exc}')

    def _decision_cb(self, msg: String) -> None:
        try:
            self._latest_decision = json.loads(msg.data)
            self._latest_decision_time = self.get_clock().now()
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Failed to parse decision JSON: {exc}')

    def _path_cb(self, msg: Path) -> None:
        self._latest_path = msg
        self._latest_path_time = self.get_clock().now()

    def _tick(self) -> None:
        result = self._compute_pre_push_plan()

        debug_msg = String()
        debug_msg.data = json.dumps(result, ensure_ascii=False)
        self._pre_push_debug_pub.publish(debug_msg)

        if result.get('valid', False):
            pose_msg = self._make_pose_stamped_from_result(result)
            self._pre_push_pose_pub.publish(pose_msg)

        self._log_debug_periodically(debug_msg.data)

    def _compute_pre_push_plan(self) -> dict:
        if not self._is_tracked_fresh():
            return self._invalid('tracked_obstacle is missing or stale')

        if not self._is_decision_fresh():
            return self._invalid('decision_debug is missing or stale')

        decision = self._latest_decision.get('decision', None)

        if decision != self.required_decision:
            return self._invalid(
                f'decision is {decision}, required {self.required_decision}',
                include_context=True
            )

        object_x = self._get_float(
            self._latest_tracked,
            'object_x',
            float('nan')
        )
        object_y = self._get_float(
            self._latest_tracked,
            'object_y',
            float('nan')
        )
        robot_x = self._get_float(
            self._latest_tracked,
            'robot_x',
            float('nan')
        )
        robot_y = self._get_float(
            self._latest_tracked,
            'robot_y',
            float('nan')
        )

        if not all(math.isfinite(v) for v in (object_x, object_y, robot_x, robot_y)):
            return self._invalid(
                'object or robot pose is not finite',
                include_context=True
            )

        direction_result = self._select_push_direction(
            object_x=object_x,
            object_y=object_y,
            robot_x=robot_x,
            robot_y=robot_y
        )

        if not direction_result.get('valid', False):
            return self._invalid(
                direction_result.get('reason', 'could not select push direction'),
                include_context=True
            )

        push_dx = float(direction_result['push_direction_x'])
        push_dy = float(direction_result['push_direction_y'])
        direction_source = str(direction_result['direction_source'])

        pre_push_x = object_x - push_dx * self.pre_push_standoff_m
        pre_push_y = object_y - push_dy * self.pre_push_standoff_m
        pre_push_yaw = math.atan2(push_dy, push_dx)

        pre_push_distance_from_robot = math.hypot(
            pre_push_x - robot_x,
            pre_push_y - robot_y
        )

        if pre_push_distance_from_robot < self.min_pre_push_distance_from_robot_m:
            return self._invalid(
                f'pre-push pose too close to robot: {pre_push_distance_from_robot:.2f} m',
                include_context=True
            )

        if pre_push_distance_from_robot > self.max_pre_push_distance_from_robot_m:
            return self._invalid(
                f'pre-push pose too far from robot: {pre_push_distance_from_robot:.2f} m',
                include_context=True
            )

        return {
            'valid': True,
            'reason': 'pre-push pose generated',

            'decision': decision,
            'blocking_source': self._latest_decision.get('blocking_source', None),
            'direction_source': direction_source,

            'object_x': round(object_x, 4),
            'object_y': round(object_y, 4),

            'robot_x': round(robot_x, 4),
            'robot_y': round(robot_y, 4),

            'push_direction_x': round(push_dx, 4),
            'push_direction_y': round(push_dy, 4),
            'push_yaw': round(pre_push_yaw, 4),

            'pre_push_x': round(pre_push_x, 4),
            'pre_push_y': round(pre_push_y, 4),
            'pre_push_yaw': round(pre_push_yaw, 4),
            'pre_push_distance_from_robot_m': round(pre_push_distance_from_robot, 4),

            'pre_push_standoff_m': round(self.pre_push_standoff_m, 4),

            'nearest_path_index': direction_result.get('nearest_path_index', None),
            'nearest_path_x': direction_result.get('nearest_path_x', None),
            'nearest_path_y': direction_result.get('nearest_path_y', None),
            'object_to_path_distance_m': direction_result.get(
                'object_to_path_distance_m',
                None
            ),

            'goal_x': direction_result.get('goal_x', None),
            'goal_y': direction_result.get('goal_y', None),
        }

    def _select_push_direction(
        self,
        object_x: float,
        object_y: float,
        robot_x: float,
        robot_y: float
    ) -> dict:
        blocking_source = self._latest_decision.get('blocking_source', None)

        use_mission = False

        if self.use_mission_direction_when_available:
            if blocking_source == 'MISSION_CORRIDOR':
                use_mission = True

            if (
                blocking_source == 'BOTH'
                and self.prefer_mission_direction_for_both
            ):
                use_mission = True

        if use_mission:
            mission_direction = self._compute_mission_direction(
                robot_x=robot_x,
                robot_y=robot_y
            )

            if mission_direction.get('valid', False):
                return mission_direction

            self.get_logger().warn(
                'Mission direction requested but invalid. Falling back to path tangent.'
            )

        return self._compute_path_tangent_direction(
            object_x=object_x,
            object_y=object_y
        )

    def _compute_mission_direction(
        self,
        robot_x: float,
        robot_y: float
    ) -> dict:
        goal_x = self._get_float(
            self._latest_decision,
            'goal_x',
            float('nan')
        )
        goal_y = self._get_float(
            self._latest_decision,
            'goal_y',
            float('nan')
        )

        if not all(math.isfinite(v) for v in (robot_x, robot_y, goal_x, goal_y)):
            return {
                'valid': False,
                'reason': 'mission direction requested but goal or robot pose is invalid'
            }

        dx = goal_x - robot_x
        dy = goal_y - robot_y

        norm = math.hypot(dx, dy)

        if norm < 1e-6:
            return {
                'valid': False,
                'reason': 'mission direction norm is too small'
            }

        return {
            'valid': True,
            'direction_source': 'MISSION_CORRIDOR',
            'push_direction_x': dx / norm,
            'push_direction_y': dy / norm,
            'goal_x': round(goal_x, 4),
            'goal_y': round(goal_y, 4),
        }

    def _compute_path_tangent_direction(
        self,
        object_x: float,
        object_y: float
    ) -> dict:
        if not self._is_path_fresh():
            return {
                'valid': False,
                'reason': 'global path is missing or stale'
            }

        nearest = self._find_nearest_path_index(
            object_x=object_x,
            object_y=object_y
        )

        if nearest is None:
            return {
                'valid': False,
                'reason': 'could not find nearest path point'
            }

        nearest_index, nearest_dist = nearest

        if nearest_dist > self.max_object_to_path_distance_m:
            return {
                'valid': False,
                'reason': f'object is too far from path: {nearest_dist:.2f} m'
            }

        tangent = self._estimate_path_tangent(nearest_index)

        if tangent is None:
            return {
                'valid': False,
                'reason': 'could not estimate path tangent'
            }

        push_dx, push_dy = tangent
        nearest_pose = self._latest_path.poses[nearest_index].pose.position

        return {
            'valid': True,
            'direction_source': 'PATH_TANGENT',
            'push_direction_x': push_dx,
            'push_direction_y': push_dy,
            'nearest_path_index': int(nearest_index),
            'nearest_path_x': round(nearest_pose.x, 4),
            'nearest_path_y': round(nearest_pose.y, 4),
            'object_to_path_distance_m': round(nearest_dist, 4),
        }

    def _find_nearest_path_index(
        self,
        object_x: float,
        object_y: float
    ) -> Optional[tuple[int, float]]:
        if self._latest_path is None or len(self._latest_path.poses) == 0:
            return None

        min_dist = float('inf')
        min_index = -1

        for index, pose_stamped in enumerate(self._latest_path.poses):
            px = pose_stamped.pose.position.x
            py = pose_stamped.pose.position.y
            dist = math.hypot(px - object_x, py - object_y)

            if dist < min_dist:
                min_dist = dist
                min_index = index

        if min_index < 0:
            return None

        return min_index, min_dist

    def _estimate_path_tangent(
        self,
        nearest_index: int
    ) -> Optional[tuple[float, float]]:
        if self._latest_path is None:
            return None

        poses = self._latest_path.poses

        if len(poses) < 2:
            return None

        start_index = nearest_index
        end_index = min(
            len(poses) - 1,
            nearest_index + max(1, self.path_tangent_lookahead_points)
        )

        if end_index == start_index:
            start_index = max(
                0,
                nearest_index - max(1, self.path_tangent_lookahead_points)
            )

        p0 = poses[start_index].pose.position
        p1 = poses[end_index].pose.position

        dx = p1.x - p0.x
        dy = p1.y - p0.y

        norm = math.hypot(dx, dy)

        if norm < 1e-6:
            return None

        return dx / norm, dy / norm

    def _make_pose_stamped_from_result(self, result: dict) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        yaw = float(result['pre_push_yaw'])

        msg.pose.position.x = float(result['pre_push_x'])
        msg.pose.position.y = float(result['pre_push_y'])
        msg.pose.position.z = 0.0

        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)

        return msg

    def _invalid(self, reason: str, include_context: bool = False) -> dict:
        result = {
            'valid': False,
            'reason': reason,
        }

        if include_context:
            if self._latest_decision is not None:
                result['decision'] = self._latest_decision.get('decision', None)
                result['blocking_source'] = self._latest_decision.get(
                    'blocking_source',
                    None
                )
                result['blocking_path'] = self._latest_decision.get(
                    'blocking_path',
                    None
                )
                result['mission_corridor_blocking'] = self._latest_decision.get(
                    'mission_corridor_blocking',
                    None
                )
                result['min_distance_to_path_m'] = self._latest_decision.get(
                    'min_distance_to_path_m',
                    None
                )
                result['goal_x'] = self._latest_decision.get('goal_x', None)
                result['goal_y'] = self._latest_decision.get('goal_y', None)

            if self._latest_tracked is not None:
                result['object_x'] = self._latest_tracked.get('object_x', None)
                result['object_y'] = self._latest_tracked.get('object_y', None)
                result['robot_x'] = self._latest_tracked.get('robot_x', None)
                result['robot_y'] = self._latest_tracked.get('robot_y', None)

        return result

    def _is_tracked_fresh(self) -> bool:
        return self._is_time_fresh(
            self._latest_tracked_time,
            self.tracked_timeout_s
        )

    def _is_decision_fresh(self) -> bool:
        return self._is_time_fresh(
            self._latest_decision_time,
            self.decision_timeout_s
        )

    def _is_path_fresh(self) -> bool:
        return self._is_time_fresh(
            self._latest_path_time,
            self.path_timeout_s
        )

    def _is_time_fresh(self, stamp, timeout_s: float) -> bool:
        if stamp is None:
            return False

        age_s = (self.get_clock().now() - stamp).nanoseconds / 1e9
        return age_s <= timeout_s

    @staticmethod
    def _get_float(payload: dict, key: str, default):
        if payload is None:
            return default

        value = payload.get(key, default)

        if value is None:
            return default

        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _log_debug_periodically(self, text: str) -> None:
        now = self.get_clock().now()
        elapsed_s = (now - self._last_debug_log_time).nanoseconds / 1e9

        if elapsed_s >= self.debug_log_period_s:
            self.get_logger().info(text)
            self._last_debug_log_time = now


def main(args=None):
    rclpy.init(args=args)
    node = PrePushPlannerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()