"""Decision node for Husky NAMO.

M12-D scope:
- Subscribes to /husky_namo/tracked_obstacle JSON.
- Subscribes to Nav2 global path.
- Subscribes to /a200_0000/goal_pose.
- Checks whether the tracked movable object is near:
    1. current global path
    2. robot-goal mission corridor
- Computes a simple push-vs-avoid score.
- Publishes decision debug JSON on /husky_namo/decision_debug.

This node does not control the robot.
It does not publish cmd_vel.
It does not modify FSM state.

Decisions:
- NO_OBJECT
- MONITOR
- IGNORE_TOO_FAR
- IGNORE_NOT_BLOCKING_PATH
- AVOID_PREFERRED
- PUSH_CANDIDATE
"""

import json
import math
from typing import Optional

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path
from std_msgs.msg import String


class DecisionNode(Node):
    """High-level decision layer for push/avoid reasoning."""

    def __init__(self):
        super().__init__('decision_node')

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
            'goal_pose_topic',
            '/a200_0000/goal_pose'
        )

        self.declare_parameter('tracked_timeout_s', 1.5)
        self.declare_parameter('path_timeout_s', 2.0)
        self.declare_parameter('goal_timeout_s', 30.0)

        self.declare_parameter('decision_publish_rate_hz', 5.0)
        self.declare_parameter('debug_log_period_s', 1.0)

        self.declare_parameter('min_confidence', 0.55)
        self.declare_parameter('max_push_candidate_distance_m', 5.0)
        self.declare_parameter('min_push_candidate_distance_m', 0.4)

        self.declare_parameter('max_abs_error_x_for_candidate', 0.95)
        self.declare_parameter('min_area_ratio_for_candidate', 0.005)

        self.declare_parameter('path_blocking_distance_m', 0.75)
        self.declare_parameter('path_lookahead_distance_m', 8.0)

        # M12-D mission corridor parameters.
        self.declare_parameter('mission_corridor_enabled', True)
        self.declare_parameter('mission_corridor_half_width_m', 1.00)
        self.declare_parameter('mission_projection_min', 0.05)
        self.declare_parameter('mission_projection_max', 0.95)

        # Scoring parameters.
        self.declare_parameter('push_decision_margin', 0.20)

        self.declare_parameter('avoid_base_cost', 1.0)
        self.declare_parameter('avoid_path_distance_weight', 1.0)

        self.declare_parameter('push_base_cost', 0.6)
        self.declare_parameter('push_distance_weight', 0.7)
        self.declare_parameter('push_alignment_weight', 0.7)
        self.declare_parameter('push_risk_weight', 0.8)

        self.declare_parameter('blocking_strength_weight', 1.2)
        self.declare_parameter('far_object_penalty_weight', 0.35)

        tracked_topic = self.get_parameter('tracked_obstacle_topic').value
        debug_topic = self.get_parameter('decision_debug_topic').value
        path_topic = self.get_parameter('global_path_topic').value
        goal_topic = self.get_parameter('goal_pose_topic').value

        self.tracked_timeout_s = float(
            self.get_parameter('tracked_timeout_s').value
        )
        self.path_timeout_s = float(
            self.get_parameter('path_timeout_s').value
        )
        self.goal_timeout_s = float(
            self.get_parameter('goal_timeout_s').value
        )

        decision_publish_rate_hz = float(
            self.get_parameter('decision_publish_rate_hz').value
        )
        self.debug_log_period_s = float(
            self.get_parameter('debug_log_period_s').value
        )

        self.min_confidence = float(
            self.get_parameter('min_confidence').value
        )
        self.max_push_candidate_distance_m = float(
            self.get_parameter('max_push_candidate_distance_m').value
        )
        self.min_push_candidate_distance_m = float(
            self.get_parameter('min_push_candidate_distance_m').value
        )
        self.max_abs_error_x_for_candidate = float(
            self.get_parameter('max_abs_error_x_for_candidate').value
        )
        self.min_area_ratio_for_candidate = float(
            self.get_parameter('min_area_ratio_for_candidate').value
        )

        self.path_blocking_distance_m = float(
            self.get_parameter('path_blocking_distance_m').value
        )
        self.path_lookahead_distance_m = float(
            self.get_parameter('path_lookahead_distance_m').value
        )

        self.mission_corridor_enabled = bool(
            self.get_parameter('mission_corridor_enabled').value
        )
        self.mission_corridor_half_width_m = float(
            self.get_parameter('mission_corridor_half_width_m').value
        )
        self.mission_projection_min = float(
            self.get_parameter('mission_projection_min').value
        )
        self.mission_projection_max = float(
            self.get_parameter('mission_projection_max').value
        )

        self.push_decision_margin = float(
            self.get_parameter('push_decision_margin').value
        )

        self.avoid_base_cost = float(
            self.get_parameter('avoid_base_cost').value
        )
        self.avoid_path_distance_weight = float(
            self.get_parameter('avoid_path_distance_weight').value
        )

        self.push_base_cost = float(
            self.get_parameter('push_base_cost').value
        )
        self.push_distance_weight = float(
            self.get_parameter('push_distance_weight').value
        )
        self.push_alignment_weight = float(
            self.get_parameter('push_alignment_weight').value
        )
        self.push_risk_weight = float(
            self.get_parameter('push_risk_weight').value
        )

        self.blocking_strength_weight = float(
            self.get_parameter('blocking_strength_weight').value
        )
        self.far_object_penalty_weight = float(
            self.get_parameter('far_object_penalty_weight').value
        )

        self._tracked_sub = self.create_subscription(
            String,
            tracked_topic,
            self._tracked_obstacle_cb,
            10
        )
        self._path_sub = self.create_subscription(
            Path,
            path_topic,
            self._path_cb,
            10
        )
        self._goal_sub = self.create_subscription(
            PoseStamped,
            goal_topic,
            self._goal_cb,
            10
        )

        self._decision_pub = self.create_publisher(
            String,
            debug_topic,
            10
        )

        self._timer = self.create_timer(
            1.0 / decision_publish_rate_hz,
            self._tick
        )

        self._latest_payload: Optional[dict] = None
        self._latest_msg_time = None

        self._latest_path: Optional[Path] = None
        self._latest_path_time = None

        self._latest_goal: Optional[PoseStamped] = None
        self._latest_goal_time = None

        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'decision_node M12-D started '
            f'(tracked={tracked_topic}, path={path_topic}, '
            f'goal={goal_topic}, debug={debug_topic})'
        )
        self.get_logger().info(
            f'mission_corridor_enabled={self.mission_corridor_enabled}, '
            f'half_width={self.mission_corridor_half_width_m:.2f}, '
            f'projection=[{self.mission_projection_min:.2f}, '
            f'{self.mission_projection_max:.2f}]'
        )

    def _tracked_obstacle_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(
                f'Failed to parse tracked obstacle JSON: {exc}'
            )
            return

        self._latest_payload = payload
        self._latest_msg_time = self.get_clock().now()

    def _path_cb(self, msg: Path) -> None:
        self._latest_path = msg
        self._latest_path_time = self.get_clock().now()

    def _goal_cb(self, msg: PoseStamped) -> None:
        self._latest_goal = msg
        self._latest_goal_time = self.get_clock().now()

    def _tick(self) -> None:
        decision_payload = self._make_decision_payload()

        msg = String()
        msg.data = json.dumps(decision_payload, ensure_ascii=False)
        self._decision_pub.publish(msg)

        self._log_debug_periodically(msg.data)

    def _make_decision_payload(self) -> dict:
        if self._latest_payload is None or not self._is_tracked_msg_fresh():
            return {
                'decision': 'NO_OBJECT',
                'reason': 'no fresh tracked_obstacle message',
                'object_seen': False,
                'object_tracked': False,
                'path_available': self._is_path_fresh(),
                'goal_available': self._is_goal_fresh(),
            }

        obstacle = self._latest_payload

        object_seen = bool(obstacle.get('object_seen', False))
        object_tracked = bool(obstacle.get('object_tracked', False))
        confidence = self._get_float(obstacle, 'confidence', 0.0)

        area_ratio = self._get_float(obstacle, 'area_ratio', 0.0)
        error_x = self._get_float(obstacle, 'error_x', 0.0)
        distance_m = self._get_float(obstacle, 'object_distance_m', float('nan'))

        object_x = self._get_float(obstacle, 'object_x', float('nan'))
        object_y = self._get_float(obstacle, 'object_y', float('nan'))
        robot_x = self._get_float(obstacle, 'robot_x', float('nan'))
        robot_y = self._get_float(obstacle, 'robot_y', float('nan'))

        if not object_seen:
            return self._decision(
                decision='NO_OBJECT',
                reason='object_seen is false',
                obstacle=obstacle
            )

        if not object_tracked or confidence < self.min_confidence:
            return self._decision(
                decision='MONITOR',
                reason='object is seen but not tracked with sufficient confidence',
                obstacle=obstacle
            )

        if not math.isfinite(distance_m):
            return self._decision(
                decision='MONITOR',
                reason='object distance is not finite',
                obstacle=obstacle
            )

        if distance_m > self.max_push_candidate_distance_m:
            return self._decision(
                decision='IGNORE_TOO_FAR',
                reason=(
                    f'distance {distance_m:.2f} m is greater than '
                    f'{self.max_push_candidate_distance_m:.2f} m'
                ),
                obstacle=obstacle
            )

        if distance_m < self.min_push_candidate_distance_m:
            return self._decision(
                decision='MONITOR',
                reason=(
                    f'distance {distance_m:.2f} m is too close for high-level decision'
                ),
                obstacle=obstacle
            )

        if abs(error_x) > self.max_abs_error_x_for_candidate:
            return self._decision(
                decision='MONITOR',
                reason=(
                    f'object is seen but too close to image edge for stable world decision '
                    f'(abs_error_x={abs(error_x):.2f})'
                ),
                obstacle=obstacle
            )

        if area_ratio < self.min_area_ratio_for_candidate:
            return self._decision(
                decision='IGNORE_TOO_FAR',
                reason=(
                    f'area_ratio {area_ratio:.3f} is smaller than '
                    f'{self.min_area_ratio_for_candidate:.3f}'
                ),
                obstacle=obstacle
            )

        if not all(math.isfinite(v) for v in (object_x, object_y, robot_x, robot_y)):
            return self._decision(
                decision='MONITOR',
                reason='object or robot map position is not finite',
                obstacle=obstacle
            )

        path_check = self._check_path_blocking(
            object_x=object_x,
            object_y=object_y,
            robot_x=robot_x,
            robot_y=robot_y,
        )

        mission_check = self._check_mission_corridor_blocking(
            object_x=object_x,
            object_y=object_y,
            robot_x=robot_x,
            robot_y=robot_y,
        )

        combined_blocking = (
            path_check.get('blocking_path', False)
            or mission_check.get('mission_corridor_blocking', False)
        )

        if not combined_blocking:
            return self._decision(
                decision='IGNORE_NOT_BLOCKING_PATH',
                reason='object is not blocking current path or mission corridor',
                obstacle=obstacle,
                path_check=path_check,
                mission_check=mission_check
            )

        score = self._compute_push_vs_avoid_score(
            obstacle=obstacle,
            path_check=path_check,
            mission_check=mission_check
        )

        if score['push_preferred']:
            return self._decision(
                decision='PUSH_CANDIDATE',
                reason=(
                    f'push preferred by {score["blocking_source"]} '
                    f'(push={score["push_cost"]:.3f}, avoid={score["avoid_cost"]:.3f})'
                ),
                obstacle=obstacle,
                path_check=path_check,
                mission_check=mission_check,
                score=score
            )

        return self._decision(
            decision='AVOID_PREFERRED',
            reason=(
                f'avoid preferred or push advantage insufficient '
                f'(push={score["push_cost"]:.3f}, avoid={score["avoid_cost"]:.3f})'
            ),
            obstacle=obstacle,
            path_check=path_check,
            mission_check=mission_check,
            score=score
        )

    def _check_mission_corridor_blocking(
        self,
        object_x: float,
        object_y: float,
        robot_x: float,
        robot_y: float
    ) -> dict:
        if not self.mission_corridor_enabled:
            return self._empty_mission_check()

        if self._latest_goal is None or not self._is_goal_fresh():
            check = self._empty_mission_check()
            check['goal_available'] = False
            return check

        goal_x = self._latest_goal.pose.position.x
        goal_y = self._latest_goal.pose.position.y

        vx = goal_x - robot_x
        vy = goal_y - robot_y
        length_sq = vx * vx + vy * vy

        if length_sq < 1e-6:
            check = self._empty_mission_check()
            check['goal_available'] = True
            check['reason'] = 'robot-goal distance too small'
            return check

        wx = object_x - robot_x
        wy = object_y - robot_y

        projection_ratio = (wx * vx + wy * vy) / length_sq

        closest_x = robot_x + projection_ratio * vx
        closest_y = robot_y + projection_ratio * vy

        lateral_distance = math.hypot(object_x - closest_x, object_y - closest_y)

        projection_ok = (
            self.mission_projection_min
            <= projection_ratio
            <= self.mission_projection_max
        )
        lateral_ok = lateral_distance <= self.mission_corridor_half_width_m

        blocking = projection_ok and lateral_ok

        return {
            'goal_available': True,
            'mission_corridor_blocking': blocking,
            'object_to_mission_line_distance_m': round(lateral_distance, 4),
            'mission_projection_ratio': round(projection_ratio, 4),
            'mission_corridor_half_width_m': round(
                self.mission_corridor_half_width_m,
                4
            ),
            'mission_projection_ok': projection_ok,
            'mission_lateral_ok': lateral_ok,
            'goal_x': round(goal_x, 4),
            'goal_y': round(goal_y, 4),
            'mission_closest_x': round(closest_x, 4),
            'mission_closest_y': round(closest_y, 4),
        }

    def _compute_push_vs_avoid_score(
        self,
        obstacle: dict,
        path_check: dict,
        mission_check: dict
    ) -> dict:
        distance_m = self._get_float(
            obstacle,
            'object_distance_m',
            self.max_push_candidate_distance_m
        )
        error_x = abs(self._get_float(obstacle, 'error_x', 1.0))
        area_ratio = self._get_float(obstacle, 'area_ratio', 0.0)

        path_strength = 0.0
        mission_strength = 0.0

        min_distance_to_path = path_check.get('min_distance_to_path_m', None)
        if min_distance_to_path is not None:
            min_distance_to_path = float(min_distance_to_path)
            path_strength = 1.0 - self._clip(
                min_distance_to_path / max(self.path_blocking_distance_m, 1e-6),
                0.0,
                1.0
            )

        mission_distance = mission_check.get(
            'object_to_mission_line_distance_m',
            None
        )
        if mission_distance is not None:
            mission_distance = float(mission_distance)
            mission_strength = 1.0 - self._clip(
                mission_distance / max(self.mission_corridor_half_width_m, 1e-6),
                0.0,
                1.0
            )

        blocking_strength = max(path_strength, mission_strength)

        if (
            path_check.get('blocking_path', False)
            and mission_check.get('mission_corridor_blocking', False)
        ):
            blocking_source = 'BOTH'
        elif mission_check.get('mission_corridor_blocking', False):
            blocking_source = 'MISSION_CORRIDOR'
        elif path_check.get('blocking_path', False):
            blocking_source = 'PATH'
        else:
            blocking_source = 'NONE'

        normalized_distance = self._clip(
            distance_m / max(self.max_push_candidate_distance_m, 1e-6),
            0.0,
            1.0
        )

        alignment_penalty = self._clip(error_x, 0.0, 1.0)
        visual_uncertainty = 1.0 - self._clip(area_ratio / 0.10, 0.0, 1.0)

        push_risk = self._clip(
            0.4 * normalized_distance
            + 0.3 * alignment_penalty
            + 0.3 * visual_uncertainty,
            0.0,
            1.0
        )

        avoid_cost = (
            self.avoid_base_cost
            + self.avoid_path_distance_weight * blocking_strength
        )

        push_cost = (
            self.push_base_cost
            + self.push_distance_weight * normalized_distance
            + self.push_alignment_weight * alignment_penalty
            + self.push_risk_weight * push_risk
            + self.far_object_penalty_weight * normalized_distance
            - self.blocking_strength_weight * blocking_strength
        )

        push_preferred = (
            push_cost + self.push_decision_margin < avoid_cost
        )

        return {
            'push_cost': round(push_cost, 4),
            'avoid_cost': round(avoid_cost, 4),
            'push_preferred': bool(push_preferred),
            'blocking_source': blocking_source,
            'blocking_strength': round(blocking_strength, 4),
            'path_blocking_strength': round(path_strength, 4),
            'mission_blocking_strength': round(mission_strength, 4),
            'normalized_distance': round(normalized_distance, 4),
            'alignment_penalty': round(alignment_penalty, 4),
            'visual_uncertainty': round(visual_uncertainty, 4),
            'push_risk': round(push_risk, 4),
            'push_decision_margin': round(self.push_decision_margin, 4),
        }

    def _check_path_blocking(
        self,
        object_x: float,
        object_y: float,
        robot_x: float,
        robot_y: float
    ) -> dict:
        if self._latest_path is None or not self._is_path_fresh():
            return {
                'path_available': False,
                'blocking_path': False,
                'min_distance_to_path_m': None,
                'nearest_path_x': None,
                'nearest_path_y': None,
                'considered_path_points': 0,
            }

        min_dist = float('inf')
        nearest_x = None
        nearest_y = None
        considered = 0

        for pose_stamped in self._latest_path.poses:
            px = pose_stamped.pose.position.x
            py = pose_stamped.pose.position.y

            if math.isfinite(robot_x) and math.isfinite(robot_y):
                dist_from_robot = math.hypot(px - robot_x, py - robot_y)
                if dist_from_robot > self.path_lookahead_distance_m:
                    continue

            considered += 1
            dist = math.hypot(px - object_x, py - object_y)

            if dist < min_dist:
                min_dist = dist
                nearest_x = px
                nearest_y = py

        if considered == 0 or not math.isfinite(min_dist):
            return {
                'path_available': True,
                'blocking_path': False,
                'min_distance_to_path_m': None,
                'nearest_path_x': None,
                'nearest_path_y': None,
                'considered_path_points': considered,
            }

        blocking = min_dist <= self.path_blocking_distance_m

        return {
            'path_available': True,
            'blocking_path': blocking,
            'min_distance_to_path_m': round(min_dist, 4),
            'nearest_path_x': round(nearest_x, 4) if nearest_x is not None else None,
            'nearest_path_y': round(nearest_y, 4) if nearest_y is not None else None,
            'considered_path_points': considered,
        }

    def _decision(
        self,
        decision: str,
        reason: str,
        obstacle: dict,
        path_check: Optional[dict] = None,
        mission_check: Optional[dict] = None,
        score: Optional[dict] = None
    ) -> dict:
        if path_check is None:
            path_check = self._empty_path_check()

        if mission_check is None:
            mission_check = self._empty_mission_check()

        if score is None:
            score = self._empty_score()

        return {
            'decision': decision,
            'reason': reason,

            'object_seen': bool(obstacle.get('object_seen', False)),
            'object_tracked': bool(obstacle.get('object_tracked', False)),
            'confidence': self._get_float(obstacle, 'confidence', 0.0),

            'class_id': obstacle.get('class_id', None),
            'area_ratio': self._get_float(obstacle, 'area_ratio', None),
            'error_x': self._get_float(obstacle, 'error_x', None),
            'object_distance_m': self._get_float(
                obstacle,
                'object_distance_m',
                None
            ),
            'object_x': self._get_float(obstacle, 'object_x', None),
            'object_y': self._get_float(obstacle, 'object_y', None),

            'robot_x': self._get_float(obstacle, 'robot_x', None),
            'robot_y': self._get_float(obstacle, 'robot_y', None),
            'robot_yaw': self._get_float(obstacle, 'robot_yaw', None),

            'path_available': path_check.get('path_available', False),
            'blocking_path': path_check.get('blocking_path', False),
            'min_distance_to_path_m': path_check.get(
                'min_distance_to_path_m',
                None
            ),
            'nearest_path_x': path_check.get('nearest_path_x', None),
            'nearest_path_y': path_check.get('nearest_path_y', None),
            'considered_path_points': path_check.get(
                'considered_path_points',
                0
            ),

            'goal_available': mission_check.get('goal_available', False),
            'mission_corridor_blocking': mission_check.get(
                'mission_corridor_blocking',
                False
            ),
            'object_to_mission_line_distance_m': mission_check.get(
                'object_to_mission_line_distance_m',
                None
            ),
            'mission_projection_ratio': mission_check.get(
                'mission_projection_ratio',
                None
            ),
            'mission_corridor_half_width_m': mission_check.get(
                'mission_corridor_half_width_m',
                None
            ),
            'mission_projection_ok': mission_check.get(
                'mission_projection_ok',
                False
            ),
            'mission_lateral_ok': mission_check.get(
                'mission_lateral_ok',
                False
            ),
            'goal_x': mission_check.get('goal_x', None),
            'goal_y': mission_check.get('goal_y', None),

            'push_cost': score.get('push_cost', None),
            'avoid_cost': score.get('avoid_cost', None),
            'push_preferred': score.get('push_preferred', False),
            'blocking_source': score.get('blocking_source', None),
            'blocking_strength': score.get('blocking_strength', None),
            'path_blocking_strength': score.get('path_blocking_strength', None),
            'mission_blocking_strength': score.get(
                'mission_blocking_strength',
                None
            ),
            'normalized_distance': score.get('normalized_distance', None),
            'alignment_penalty': score.get('alignment_penalty', None),
            'visual_uncertainty': score.get('visual_uncertainty', None),
            'push_risk': score.get('push_risk', None),
        }

    @staticmethod
    def _empty_path_check() -> dict:
        return {
            'path_available': False,
            'blocking_path': False,
            'min_distance_to_path_m': None,
            'nearest_path_x': None,
            'nearest_path_y': None,
            'considered_path_points': 0,
        }

    @staticmethod
    def _empty_mission_check() -> dict:
        return {
            'goal_available': False,
            'mission_corridor_blocking': False,
            'object_to_mission_line_distance_m': None,
            'mission_projection_ratio': None,
            'mission_corridor_half_width_m': None,
            'mission_projection_ok': False,
            'mission_lateral_ok': False,
            'goal_x': None,
            'goal_y': None,
        }

    @staticmethod
    def _empty_score() -> dict:
        return {
            'push_cost': None,
            'avoid_cost': None,
            'push_preferred': False,
            'blocking_source': None,
            'blocking_strength': None,
            'path_blocking_strength': None,
            'mission_blocking_strength': None,
            'normalized_distance': None,
            'alignment_penalty': None,
            'visual_uncertainty': None,
            'push_risk': None,
        }

    def _is_tracked_msg_fresh(self) -> bool:
        return self._is_time_fresh(self._latest_msg_time, self.tracked_timeout_s)

    def _is_path_fresh(self) -> bool:
        return self._is_time_fresh(self._latest_path_time, self.path_timeout_s)

    def _is_goal_fresh(self) -> bool:
        return self._is_time_fresh(self._latest_goal_time, self.goal_timeout_s)

    def _is_time_fresh(self, stamp, timeout_s: float) -> bool:
        if stamp is None:
            return False

        age_s = (
            self.get_clock().now() - stamp
        ).nanoseconds / 1e9

        return age_s <= timeout_s

    @staticmethod
    def _clip(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))

    @staticmethod
    def _get_float(payload: dict, key: str, default):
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
    node = DecisionNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()