"""Finite state machine for the Husky NAMO project.

M10 implementation:
- Reads /husky_namo/detections from color_obstacle_detector.
- Reads /husky_namo/push_status from push_controller.
- Publishes current FSM state on /husky_namo/state.
- Publishes /husky_namo/push_request as Bool.
- Calls Nav2 costmap clear services after a successful push.
- Waits for RViz 2D Pose Estimate after push/recovery/costmap clear.

M10 intervention gate:
- FAR no longer automatically starts approach.
- A purple obstacle must be sufficiently close and reasonably centered
  before NAMO overrides Nav2.
- Pushing starts only if the object is very close and centered.

Detection convention:
- detection.results[0].hypothesis.class_id = FAR or READY_TO_PUSH
- detection.results[0].hypothesis.score = area_ratio
- detection.bbox.center.position.x = normalized image error_x
"""

from enum import Enum
from typing import Optional

import rclpy
from rclpy.node import Node

from geometry_msgs.msg import PoseWithCovarianceStamped
from nav2_msgs.srv import ClearEntireCostmap
from std_msgs.msg import Bool, String
from vision_msgs.msg import Detection3DArray


class State(Enum):
    FREE_NAV = 'free_nav'
    OBSTACLE_DETECTED = 'obstacle_detected'
    APPROACHING_OBSTACLE = 'approaching_obstacle'
    CLASSIFYING = 'classifying'
    PUSHING = 'pushing'
    RECOVERING = 'recovering'
    CLEARING_COSTMAPS = 'clearing_costmaps'
    POST_PUSH_COOLDOWN = 'post_push_cooldown'
    RELOCALIZATION_REQUIRED = 'relocalization_required'
    READY_FOR_GOAL = 'ready_for_goal'


class FsmNode(Node):
    """FSM bridge between perception, push control, costmap clearing and relocalization."""

    def __init__(self):
        super().__init__('fsm_node')

        self.declare_parameter('tick_rate_hz', 10.0)

        self.declare_parameter('detection_topic', '/husky_namo/detections')
        self.declare_parameter('state_topic', '/husky_namo/state')
        self.declare_parameter('push_request_topic', '/husky_namo/push_request')
        self.declare_parameter('push_status_topic', '/husky_namo/push_status')

        self.declare_parameter('detection_timeout_s', 4.0)
        self.declare_parameter('post_push_cooldown_s', 2.5)
        self.declare_parameter('require_rearm_after_push', True)

        self.declare_parameter('ready_class_id', 'READY_TO_PUSH')
        self.declare_parameter('far_class_id', 'FAR')

        self.declare_parameter('push_status_idle', 'idle')
        self.declare_parameter('push_status_approaching', 'approaching')
        self.declare_parameter('push_status_pushing', 'pushing')
        self.declare_parameter(
            'push_status_stopping_after_push',
            'stopping_after_push'
        )
        self.declare_parameter('push_status_recovering', 'recovering')
        self.declare_parameter('push_status_completed', 'completed')
        self.declare_parameter('push_status_failed', 'failed')

        self.declare_parameter('clear_after_push', True)
        self.declare_parameter('clear_timeout_s', 2.0)
        self.declare_parameter(
            'local_clear_service',
            '/a200_0000/local_costmap/clear_entirely_local_costmap'
        )
        self.declare_parameter(
            'global_clear_service',
            '/a200_0000/global_costmap/clear_entirely_global_costmap'
        )

        self.declare_parameter('require_relocalization_after_push', True)
        self.declare_parameter('initial_pose_topic', '/a200_0000/initialpose')
        self.declare_parameter('ready_for_goal_hold_s', 3.0)

        # M10 intervention gate parameters.
        self.declare_parameter('allow_far_to_start_approach', True)

        self.declare_parameter('approach_start_area_ratio', 0.12)
        self.declare_parameter('approach_start_max_abs_error_x', 0.45)

        self.declare_parameter('push_start_area_ratio', 0.34)
        self.declare_parameter('push_start_max_abs_error_x', 0.20)

        # Reserved for goal-manager integration.
        self.declare_parameter('navigate_action', '/navigate_to_pose')

        tick_rate = float(self.get_parameter('tick_rate_hz').value)

        detection_topic = self.get_parameter('detection_topic').value
        state_topic = self.get_parameter('state_topic').value
        push_request_topic = self.get_parameter('push_request_topic').value
        push_status_topic = self.get_parameter('push_status_topic').value
        initial_pose_topic = self.get_parameter('initial_pose_topic').value

        self.detection_timeout_s = float(
            self.get_parameter('detection_timeout_s').value
        )
        self.post_push_cooldown_s = float(
            self.get_parameter('post_push_cooldown_s').value
        )
        self.require_rearm_after_push = bool(
            self.get_parameter('require_rearm_after_push').value
        )

        self.ready_class_id = str(
            self.get_parameter('ready_class_id').value
        )
        self.far_class_id = str(
            self.get_parameter('far_class_id').value
        )

        self.push_status_idle = str(
            self.get_parameter('push_status_idle').value
        )
        self.push_status_approaching = str(
            self.get_parameter('push_status_approaching').value
        )
        self.push_status_pushing = str(
            self.get_parameter('push_status_pushing').value
        )
        self.push_status_stopping_after_push = str(
            self.get_parameter('push_status_stopping_after_push').value
        )
        self.push_status_recovering = str(
            self.get_parameter('push_status_recovering').value
        )
        self.push_status_completed = str(
            self.get_parameter('push_status_completed').value
        )
        self.push_status_failed = str(
            self.get_parameter('push_status_failed').value
        )

        self.clear_after_push = bool(
            self.get_parameter('clear_after_push').value
        )
        self.clear_timeout_s = float(
            self.get_parameter('clear_timeout_s').value
        )
        self.local_clear_service = str(
            self.get_parameter('local_clear_service').value
        )
        self.global_clear_service = str(
            self.get_parameter('global_clear_service').value
        )

        self.require_relocalization_after_push = bool(
            self.get_parameter('require_relocalization_after_push').value
        )
        self.ready_for_goal_hold_s = float(
            self.get_parameter('ready_for_goal_hold_s').value
        )

        self.allow_far_to_start_approach = bool(
            self.get_parameter('allow_far_to_start_approach').value
        )

        self.approach_start_area_ratio = float(
            self.get_parameter('approach_start_area_ratio').value
        )
        self.approach_start_max_abs_error_x = float(
            self.get_parameter('approach_start_max_abs_error_x').value
        )

        self.push_start_area_ratio = float(
            self.get_parameter('push_start_area_ratio').value
        )
        self.push_start_max_abs_error_x = float(
            self.get_parameter('push_start_max_abs_error_x').value
        )

        self._state = State.FREE_NAV

        self._last_detection_class: Optional[str] = None
        self._last_detection_score = 0.0
        self._last_detection_error_x = 0.0
        self._last_detection_time = None

        self._last_push_status = self.push_status_idle

        self._push_sequence_active = False
        self._cooldown_start_time = None

        self._push_armed = True

        self._clearing_active = False
        self._clear_start_time = None
        self._local_clear_future = None
        self._global_clear_future = None

        self._relocalization_required = False
        self._last_initial_pose_time = None
        self._ready_for_goal_start_time = None

        self._state_pub = self.create_publisher(
            String,
            state_topic,
            10
        )
        self._push_request_pub = self.create_publisher(
            Bool,
            push_request_topic,
            10
        )

        self._detection_sub = self.create_subscription(
            Detection3DArray,
            detection_topic,
            self._detection_cb,
            10
        )
        self._push_status_sub = self.create_subscription(
            String,
            push_status_topic,
            self._push_status_cb,
            10
        )
        self._initial_pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            initial_pose_topic,
            self._initial_pose_cb,
            10
        )

        self._local_clear_client = self.create_client(
            ClearEntireCostmap,
            self.local_clear_service
        )
        self._global_clear_client = self.create_client(
            ClearEntireCostmap,
            self.global_clear_service
        )

        self._timer = self.create_timer(
            1.0 / tick_rate,
            self._tick
        )

        self.get_logger().info(
            f'fsm_node started in state={self._state.value}, '
            f'tick_rate={tick_rate} Hz'
        )
        self.get_logger().info(
            f'M10 gates: approach_area>={self.approach_start_area_ratio:.3f}, '
            f'approach_abs_error<={self.approach_start_max_abs_error_x:.3f}, '
            f'push_area>={self.push_start_area_ratio:.3f}, '
            f'push_abs_error<={self.push_start_max_abs_error_x:.3f}, '
            f'allow_far={self.allow_far_to_start_approach}'
        )

    def _detection_cb(self, msg: Detection3DArray) -> None:
        if len(msg.detections) == 0:
            return

        detection = msg.detections[0]

        if len(detection.results) == 0:
            return

        hypothesis = detection.results[0].hypothesis

        self._last_detection_class = hypothesis.class_id
        self._last_detection_score = float(hypothesis.score)
        self._last_detection_error_x = float(
            detection.bbox.center.position.x
        )
        self._last_detection_time = self.get_clock().now()

    def _push_status_cb(self, msg: String) -> None:
        self._last_push_status = msg.data

    def _initial_pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        self._last_initial_pose_time = self.get_clock().now()

        if self._state == State.RELOCALIZATION_REQUIRED:
            self._relocalization_required = False
            self._ready_for_goal_start_time = self.get_clock().now()

            # Initial pose corrects localization. It does not mean that the same
            # purple obstacle should be pushed again immediately.
            self._push_armed = False

            self._state = State.READY_FOR_GOAL

            self.get_logger().info(
                'Initial pose received -> ready_for_goal. '
                'Push remains disarmed until detection disappears.'
            )

    def _tick(self) -> None:
        previous_state = self._state
        previous_armed = self._push_armed
        previous_active = self._push_sequence_active

        self._update_state()

        if (
            self._state != previous_state
            or self._push_armed != previous_armed
            or self._push_sequence_active != previous_active
        ):
            self.get_logger().info(
                f'FSM transition/update: {previous_state.value} -> {self._state.value} '
                f'(detection={self._last_detection_class}, '
                f'score={self._last_detection_score:.3f}, '
                f'error_x={self._last_detection_error_x:.3f}, '
                f'push_status={self._last_push_status}, '
                f'push_active={self._push_sequence_active}, '
                f'push_armed={self._push_armed}, '
                f'relocalization_required={self._relocalization_required})'
            )

        self._publish_state()
        self._publish_push_request()

    def _update_state(self) -> None:
        # 0. If relocalization is required, freeze NAMO push logic until
        # initial pose is received.
        if self._state == State.RELOCALIZATION_REQUIRED:
            self._push_sequence_active = False
            self._push_armed = False
            return

        # 0.1. READY_FOR_GOAL is a short user-facing state.
        if self._state == State.READY_FOR_GOAL:
            if self._is_ready_for_goal_hold_done():
                self._ready_for_goal_start_time = None
                self._state = State.FREE_NAV
            return

        # 1. Successful push completed.
        if (
            self._push_sequence_active
            and self._last_push_status == self.push_status_completed
        ):
            self._push_sequence_active = False

            if self.require_rearm_after_push:
                self._push_armed = False

            if self.clear_after_push:
                self._start_costmap_clearing()
                self._state = State.CLEARING_COSTMAPS
                return

            self._cooldown_start_time = self.get_clock().now()
            self._state = State.POST_PUSH_COOLDOWN
            return

        # 2. Approach or push failed.
        if (
            self._push_sequence_active
            and self._last_push_status == self.push_status_failed
        ):
            self._push_sequence_active = False
            self._push_armed = True
            self._cooldown_start_time = None
            self._stop_costmap_clearing_state()
            self._state = State.OBSTACLE_DETECTED
            return

        # 3. Costmap clearing state.
        if self._state == State.CLEARING_COSTMAPS or self._clearing_active:
            if self._is_costmap_clearing_done():
                self._finish_costmap_clearing()
                self._cooldown_start_time = self.get_clock().now()
                self._state = State.POST_PUSH_COOLDOWN
                return

            self._state = State.CLEARING_COSTMAPS
            return

        # 4. During post-push cooldown, ignore detections.
        if self._is_cooldown_active():
            self._state = State.POST_PUSH_COOLDOWN
            return

        # 5. Cooldown finished.
        if self._cooldown_start_time is not None:
            self._cooldown_start_time = None

            if self.require_relocalization_after_push:
                self._relocalization_required = True
                self._push_sequence_active = False
                self._push_armed = False
                self._state = State.RELOCALIZATION_REQUIRED
                self.get_logger().warn(
                    'Post-push cooldown finished -> relocalization_required.'
                )
                return

        # 6. If sequence is active, state follows push_controller status.
        if self._push_sequence_active:
            if self._last_push_status == self.push_status_approaching:
                self._state = State.APPROACHING_OBSTACLE
            elif self._last_push_status == self.push_status_recovering:
                self._state = State.RECOVERING
            else:
                self._state = State.PUSHING
            return

        # 7. No active sequence: decide from fresh detection and M10 gates.
        detection_fresh = self._is_detection_fresh()

        if not detection_fresh:
            self._last_detection_class = None
            self._last_detection_score = 0.0
            self._last_detection_error_x = 0.0
            self._push_armed = True
            self._state = State.FREE_NAV
            return

        if not self._push_armed:
            self._state = State.OBSTACLE_DETECTED
            return

        if self._last_detection_class == self.ready_class_id:
            if self._can_start_push():
                self._push_sequence_active = True
                self._state = State.PUSHING
                return

            if self._can_start_approach():
                self._push_sequence_active = True
                self._state = State.APPROACHING_OBSTACLE
                return

            self._state = State.OBSTACLE_DETECTED
            return

        if self._last_detection_class == self.far_class_id:
            if self.allow_far_to_start_approach and self._can_start_approach():
                self._push_sequence_active = True
                self._state = State.APPROACHING_OBSTACLE
                return

            self._state = State.OBSTACLE_DETECTED
            return

        self._state = State.CLASSIFYING

    def _can_start_approach(self) -> bool:
        area_ok = self._last_detection_score >= self.approach_start_area_ratio
        center_ok = (
            abs(self._last_detection_error_x)
            <= self.approach_start_max_abs_error_x
        )

        return area_ok and center_ok

    def _can_start_push(self) -> bool:
        area_ok = self._last_detection_score >= self.push_start_area_ratio
        center_ok = (
            abs(self._last_detection_error_x)
            <= self.push_start_max_abs_error_x
        )

        return area_ok and center_ok

    def _start_costmap_clearing(self) -> None:
        if self._clearing_active:
            return

        self._clearing_active = True
        self._clear_start_time = self.get_clock().now()
        self._local_clear_future = None
        self._global_clear_future = None

        local_request = ClearEntireCostmap.Request()
        global_request = ClearEntireCostmap.Request()

        if self._local_clear_client.service_is_ready():
            self._local_clear_future = self._local_clear_client.call_async(
                local_request
            )
            self.get_logger().info(
                f'Called local costmap clear service: {self.local_clear_service}'
            )
        else:
            self.get_logger().warn(
                f'Local costmap clear service not ready: {self.local_clear_service}'
            )

        if self._global_clear_client.service_is_ready():
            self._global_clear_future = self._global_clear_client.call_async(
                global_request
            )
            self.get_logger().info(
                f'Called global costmap clear service: {self.global_clear_service}'
            )
        else:
            self.get_logger().warn(
                f'Global costmap clear service not ready: {self.global_clear_service}'
            )

    def _is_costmap_clearing_done(self) -> bool:
        if not self._clearing_active:
            return True

        if self._clear_start_time is None:
            return True

        elapsed_s = (
            self.get_clock().now() - self._clear_start_time
        ).nanoseconds / 1e9

        if elapsed_s >= self.clear_timeout_s:
            self.get_logger().warn(
                f'Costmap clearing timeout after {elapsed_s:.2f} s'
            )
            return True

        local_done = (
            self._local_clear_future is None
            or self._local_clear_future.done()
        )
        global_done = (
            self._global_clear_future is None
            or self._global_clear_future.done()
        )

        return local_done and global_done

    def _finish_costmap_clearing(self) -> None:
        self._clearing_active = False
        self._clear_start_time = None

        if self._local_clear_future is not None:
            if self._local_clear_future.done():
                self.get_logger().info('Local costmap clear completed.')
            else:
                self.get_logger().warn('Local costmap clear did not finish.')

        if self._global_clear_future is not None:
            if self._global_clear_future.done():
                self.get_logger().info('Global costmap clear completed.')
            else:
                self.get_logger().warn('Global costmap clear did not finish.')

        self._local_clear_future = None
        self._global_clear_future = None

    def _stop_costmap_clearing_state(self) -> None:
        self._clearing_active = False
        self._clear_start_time = None
        self._local_clear_future = None
        self._global_clear_future = None

    def _is_detection_fresh(self) -> bool:
        if self._last_detection_time is None:
            return False

        now = self.get_clock().now()
        age_s = (now - self._last_detection_time).nanoseconds / 1e9

        return age_s <= self.detection_timeout_s

    def _is_cooldown_active(self) -> bool:
        if self._cooldown_start_time is None:
            return False

        now = self.get_clock().now()
        elapsed_s = (now - self._cooldown_start_time).nanoseconds / 1e9

        return elapsed_s < self.post_push_cooldown_s

    def _is_ready_for_goal_hold_done(self) -> bool:
        if self._ready_for_goal_start_time is None:
            return False

        now = self.get_clock().now()
        elapsed_s = (
            now - self._ready_for_goal_start_time
        ).nanoseconds / 1e9

        return elapsed_s >= self.ready_for_goal_hold_s

    def _publish_state(self) -> None:
        msg = String()
        msg.data = self._state.value
        self._state_pub.publish(msg)

    def _publish_push_request(self) -> None:
        msg = Bool()

        if self._state in (
            State.RELOCALIZATION_REQUIRED,
            State.READY_FOR_GOAL,
            State.CLEARING_COSTMAPS,
            State.POST_PUSH_COOLDOWN,
        ):
            msg.data = False
        else:
            msg.data = self._push_sequence_active

        self._push_request_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = FsmNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()