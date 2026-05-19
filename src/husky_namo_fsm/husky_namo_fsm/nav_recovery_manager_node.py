"""Nav2 recovery manager for Husky NAMO.

M9-B implementation:
- Stores the latest RViz 2D Goal Pose from /a200_0000/goal_pose.
- Sends received 2D Goal Pose to NavigateToPose action.
- Stores latest AMCL pose continuously.
- Captures pre-push AMCL pose when FSM enters approaching_obstacle or pushing.
- When FSM enters relocalization_required:
    1. Publishes initial pose using pre-push AMCL pose, not corrupted post-push AMCL.
    2. Optionally applies a forward offset along yaw.
    3. Waits for AMCL/Nav2 settling.
    4. Clears costmaps again.
    5. Resends the last stored goal through NavigateToPose action.

This avoids copying a potentially corrupted post-push AMCL pose back into /initialpose.
"""

import math
from enum import Enum
from typing import Optional

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from std_msgs.msg import String


class RecoveryPhase(Enum):
    IDLE = 'idle'
    WAITING_TO_PUBLISH_INITIAL_POSE = 'waiting_to_publish_initial_pose'
    WAITING_AFTER_INITIAL_POSE = 'waiting_after_initial_pose'
    CLEARING_COSTMAPS = 'clearing_costmaps'
    WAITING_TO_RESEND_GOAL = 'waiting_to_resend_goal'
    DONE = 'done'


class NavRecoveryManagerNode(Node):
    """Automates post-push initial pose refresh and goal resend."""

    def __init__(self):
        super().__init__('nav_recovery_manager')

        self.declare_parameter('state_topic', '/husky_namo/state')

        self.declare_parameter('amcl_pose_topic', '/a200_0000/amcl_pose')
        self.declare_parameter('initial_pose_topic', '/a200_0000/initialpose')
        self.declare_parameter('goal_pose_topic', '/a200_0000/goal_pose')

        self.declare_parameter('navigate_action', '/a200_0000/navigate_to_pose')

        self.declare_parameter('trigger_state', 'relocalization_required')
        self.declare_parameter(
            'pre_push_capture_states',
            ['approaching_obstacle', 'pushing']
        )

        self.declare_parameter('auto_initial_pose_enabled', True)
        self.declare_parameter('auto_goal_resend_enabled', True)
        self.declare_parameter('send_goal_on_goal_pose_received', True)

        self.declare_parameter('use_pre_push_pose_for_initialpose', True)
        self.declare_parameter('apply_push_offset', True)
        self.declare_parameter('estimated_net_push_offset_m', 0.50)

        self.declare_parameter('initial_pose_delay_s', 1.0)
        self.declare_parameter('post_initial_pose_settle_s', 2.0)
        self.declare_parameter('goal_resend_delay_s', 1.0)

        self.declare_parameter('clear_before_goal_resend', True)
        self.declare_parameter('clear_timeout_s', 2.0)
        self.declare_parameter(
            'local_clear_service',
            '/a200_0000/local_costmap/clear_entirely_local_costmap'
        )
        self.declare_parameter(
            'global_clear_service',
            '/a200_0000/global_costmap/clear_entirely_global_costmap'
        )

        self.declare_parameter('default_xy_covariance', 0.25)
        self.declare_parameter('default_yaw_covariance', 0.25)

        self.declare_parameter('debug_log_period_s', 1.0)

        state_topic = self.get_parameter('state_topic').value
        amcl_pose_topic = self.get_parameter('amcl_pose_topic').value
        initial_pose_topic = self.get_parameter('initial_pose_topic').value
        goal_pose_topic = self.get_parameter('goal_pose_topic').value
        navigate_action = self.get_parameter('navigate_action').value

        self.trigger_state = str(
            self.get_parameter('trigger_state').value
        )
        self.pre_push_capture_states = [
            str(item)
            for item in self.get_parameter('pre_push_capture_states').value
        ]

        self.auto_initial_pose_enabled = bool(
            self.get_parameter('auto_initial_pose_enabled').value
        )
        self.auto_goal_resend_enabled = bool(
            self.get_parameter('auto_goal_resend_enabled').value
        )
        self.send_goal_on_goal_pose_received = bool(
            self.get_parameter('send_goal_on_goal_pose_received').value
        )

        self.use_pre_push_pose_for_initialpose = bool(
            self.get_parameter('use_pre_push_pose_for_initialpose').value
        )
        self.apply_push_offset = bool(
            self.get_parameter('apply_push_offset').value
        )
        self.estimated_net_push_offset_m = float(
            self.get_parameter('estimated_net_push_offset_m').value
        )

        self.initial_pose_delay_s = float(
            self.get_parameter('initial_pose_delay_s').value
        )
        self.post_initial_pose_settle_s = float(
            self.get_parameter('post_initial_pose_settle_s').value
        )
        self.goal_resend_delay_s = float(
            self.get_parameter('goal_resend_delay_s').value
        )

        self.clear_before_goal_resend = bool(
            self.get_parameter('clear_before_goal_resend').value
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

        self.default_xy_covariance = float(
            self.get_parameter('default_xy_covariance').value
        )
        self.default_yaw_covariance = float(
            self.get_parameter('default_yaw_covariance').value
        )

        self.debug_log_period_s = float(
            self.get_parameter('debug_log_period_s').value
        )

        self._state_sub = self.create_subscription(
            String,
            state_topic,
            self._state_cb,
            10
        )
        self._amcl_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            amcl_pose_topic,
            self._amcl_pose_cb,
            10
        )
        self._goal_pose_sub = self.create_subscription(
            PoseStamped,
            goal_pose_topic,
            self._goal_pose_cb,
            10
        )

        self._initial_pose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            initial_pose_topic,
            10
        )

        self._navigate_client = ActionClient(
            self,
            NavigateToPose,
            navigate_action
        )

        self._local_clear_client = self.create_client(
            ClearEntireCostmap,
            self.local_clear_service
        )
        self._global_clear_client = self.create_client(
            ClearEntireCostmap,
            self.global_clear_service
        )

        self._timer = self.create_timer(0.1, self._tick)

        self._latest_state = ''
        self._last_state = ''

        self._latest_amcl_pose: Optional[PoseWithCovarianceStamped] = None
        self._pre_push_amcl_pose: Optional[PoseWithCovarianceStamped] = None
        self._pre_push_pose_captured = False

        self._latest_goal_pose: Optional[PoseStamped] = None

        self._phase = RecoveryPhase.IDLE
        self._phase_start_time = None

        self._trigger_latched = False
        self._initial_pose_sent = False
        self._goal_sent = False

        self._local_clear_future = None
        self._global_clear_future = None
        self._clear_start_time = None

        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'nav_recovery_manager started '
            f'(state={state_topic}, amcl={amcl_pose_topic}, '
            f'initialpose={initial_pose_topic}, goal_pose={goal_pose_topic}, '
            f'action={navigate_action})'
        )
        self.get_logger().info(
            f'trigger_state={self.trigger_state}, '
            f'pre_push_capture_states={self.pre_push_capture_states}, '
            f'use_pre_push_pose={self.use_pre_push_pose_for_initialpose}, '
            f'apply_offset={self.apply_push_offset}, '
            f'offset={self.estimated_net_push_offset_m:.2f} m'
        )

    def _state_cb(self, msg: String) -> None:
        self._last_state = self._latest_state
        self._latest_state = msg.data

        self._capture_pre_push_pose_if_needed()

        if self._latest_state == self.trigger_state and not self._trigger_latched:
            self._start_recovery_sequence()

        if self._latest_state != self.trigger_state:
            if self._phase in (RecoveryPhase.DONE, RecoveryPhase.IDLE):
                self._trigger_latched = False
                self._reset_pre_push_capture()

    def _amcl_pose_cb(self, msg: PoseWithCovarianceStamped) -> None:
        self._latest_amcl_pose = msg

    def _goal_pose_cb(self, msg: PoseStamped) -> None:
        self._latest_goal_pose = msg

        self.get_logger().info(
            f'Stored latest goal pose: frame={msg.header.frame_id}, '
            f'x={msg.pose.position.x:.2f}, y={msg.pose.position.y:.2f}'
        )

        if self.send_goal_on_goal_pose_received:
            self._send_navigate_goal(
                msg,
                reason='received goal_pose topic'
            )

    def _capture_pre_push_pose_if_needed(self) -> None:
        if self._pre_push_pose_captured:
            return

        if self._latest_state not in self.pre_push_capture_states:
            return

        if self._latest_amcl_pose is None:
            self.get_logger().warn(
                'FSM entered push-related state, but no AMCL pose is available yet.'
            )
            return

        self._pre_push_amcl_pose = self._copy_pose_with_covariance(
            self._latest_amcl_pose
        )
        self._pre_push_pose_captured = True

        yaw = self._yaw_from_quaternion_msg(
            self._pre_push_amcl_pose.pose.pose.orientation
        )

        self.get_logger().warn(
            'Captured pre-push AMCL pose: '
            f'state={self._latest_state}, '
            f'x={self._pre_push_amcl_pose.pose.pose.position.x:.2f}, '
            f'y={self._pre_push_amcl_pose.pose.pose.position.y:.2f}, '
            f'yaw={yaw:.2f} rad'
        )

    def _reset_pre_push_capture(self) -> None:
        self._pre_push_amcl_pose = None
        self._pre_push_pose_captured = False

    def _start_recovery_sequence(self) -> None:
        self._trigger_latched = True
        self._initial_pose_sent = False
        self._goal_sent = False

        self._local_clear_future = None
        self._global_clear_future = None
        self._clear_start_time = None

        self._set_phase(RecoveryPhase.WAITING_TO_PUBLISH_INITIAL_POSE)

        self.get_logger().warn(
            'FSM entered relocalization_required -> starting automatic '
            'pre-push-pose based recovery sequence.'
        )

    def _tick(self) -> None:
        if self._phase == RecoveryPhase.IDLE:
            return

        elapsed_s = self._elapsed_in_phase_s()

        if self._phase == RecoveryPhase.WAITING_TO_PUBLISH_INITIAL_POSE:
            if elapsed_s >= self.initial_pose_delay_s:
                self._publish_initial_pose_if_possible()
                self._set_phase(RecoveryPhase.WAITING_AFTER_INITIAL_POSE)
            return

        if self._phase == RecoveryPhase.WAITING_AFTER_INITIAL_POSE:
            if elapsed_s >= self.post_initial_pose_settle_s:
                if self.clear_before_goal_resend:
                    self._start_costmap_clearing()
                    self._set_phase(RecoveryPhase.CLEARING_COSTMAPS)
                else:
                    self._set_phase(RecoveryPhase.WAITING_TO_RESEND_GOAL)
            return

        if self._phase == RecoveryPhase.CLEARING_COSTMAPS:
            if self._is_costmap_clearing_done():
                self._finish_costmap_clearing()
                self._set_phase(RecoveryPhase.WAITING_TO_RESEND_GOAL)
            return

        if self._phase == RecoveryPhase.WAITING_TO_RESEND_GOAL:
            if elapsed_s >= self.goal_resend_delay_s:
                self._resend_goal_if_possible()
                self._set_phase(RecoveryPhase.DONE)
            return

        if self._phase == RecoveryPhase.DONE:
            self._log_debug(
                'Recovery sequence done. Waiting for FSM to leave trigger state.'
            )
            return

    def _publish_initial_pose_if_possible(self) -> None:
        if not self.auto_initial_pose_enabled:
            self.get_logger().info('Auto initial pose disabled.')
            return

        source_pose = self._select_initial_pose_source()

        if source_pose is None:
            self.get_logger().warn(
                'No suitable AMCL pose is available. Cannot publish automatic initial pose.'
            )
            return

        initial_pose = self._copy_pose_with_covariance(source_pose)
        initial_pose.header.stamp = self.get_clock().now().to_msg()

        if self.apply_push_offset:
            self._apply_forward_offset(initial_pose)

        self._ensure_reasonable_covariance(initial_pose)

        self._initial_pose_pub.publish(initial_pose)
        self._initial_pose_sent = True

        yaw = self._yaw_from_quaternion_msg(
            initial_pose.pose.pose.orientation
        )

        self.get_logger().warn(
            'Published automatic initial pose: '
            f'frame={initial_pose.header.frame_id}, '
            f'x={initial_pose.pose.pose.position.x:.2f}, '
            f'y={initial_pose.pose.pose.position.y:.2f}, '
            f'yaw={yaw:.2f} rad, '
            f'offset_applied={self.apply_push_offset}'
        )

    def _select_initial_pose_source(
        self
    ) -> Optional[PoseWithCovarianceStamped]:
        if (
            self.use_pre_push_pose_for_initialpose
            and self._pre_push_amcl_pose is not None
        ):
            self.get_logger().info(
                'Using captured pre-push AMCL pose as initial pose source.'
            )
            return self._pre_push_amcl_pose

        if self._latest_amcl_pose is not None:
            self.get_logger().warn(
                'Pre-push AMCL pose unavailable. Falling back to latest AMCL pose.'
            )
            return self._latest_amcl_pose

        return None

    def _apply_forward_offset(
        self,
        pose_msg: PoseWithCovarianceStamped
    ) -> None:
        yaw = self._yaw_from_quaternion_msg(
            pose_msg.pose.pose.orientation
        )

        dx = self.estimated_net_push_offset_m * math.cos(yaw)
        dy = self.estimated_net_push_offset_m * math.sin(yaw)

        pose_msg.pose.pose.position.x += dx
        pose_msg.pose.pose.position.y += dy

        self.get_logger().info(
            f'Applied forward pose offset: distance={self.estimated_net_push_offset_m:.2f} m, '
            f'dx={dx:.2f}, dy={dy:.2f}'
        )

    def _start_costmap_clearing(self) -> None:
        self._local_clear_future = None
        self._global_clear_future = None
        self._clear_start_time = self.get_clock().now()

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
        self._clear_start_time = None

    def _resend_goal_if_possible(self) -> None:
        if not self.auto_goal_resend_enabled:
            self.get_logger().info('Auto goal resend disabled.')
            return

        if self._latest_goal_pose is None:
            self.get_logger().warn(
                'No stored goal pose. Cannot resend Nav2 goal. '
                'Use RViz 2D Goal Pose and confirm /a200_0000/goal_pose is published.'
            )
            return

        self._send_navigate_goal(
            self._latest_goal_pose,
            reason='post-push recovery resend'
        )

    def _send_navigate_goal(self, pose: PoseStamped, reason: str) -> None:
        if not self._navigate_client.server_is_ready():
            self.get_logger().warn(
                'NavigateToPose action server is not ready. Trying wait_for_server once...'
            )
            if not self._navigate_client.wait_for_server(timeout_sec=1.0):
                self.get_logger().error(
                    'NavigateToPose action server not available. Goal not sent.'
                )
                return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = pose
        goal_msg.pose.header.stamp = self.get_clock().now().to_msg()

        send_future = self._navigate_client.send_goal_async(goal_msg)
        send_future.add_done_callback(self._goal_response_cb)

        self._goal_sent = True

        self.get_logger().warn(
            f'Sent NavigateToPose goal ({reason}): '
            f'frame={goal_msg.pose.header.frame_id}, '
            f'x={goal_msg.pose.pose.position.x:.2f}, '
            f'y={goal_msg.pose.pose.position.y:.2f}'
        )

    def _goal_response_cb(self, future) -> None:
        try:
            goal_handle = future.result()
        except Exception as exc:
            self.get_logger().error(
                f'NavigateToPose goal response failed: {exc}'
            )
            return

        if not goal_handle.accepted:
            self.get_logger().error('NavigateToPose goal was rejected.')
            return

        self.get_logger().info('NavigateToPose goal accepted.')
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._goal_result_cb)

    def _goal_result_cb(self, future) -> None:
        try:
            result = future.result()
        except Exception as exc:
            self.get_logger().error(
                f'NavigateToPose result failed: {exc}'
            )
            return

        self.get_logger().warn(
            f'NavigateToPose result status={result.status}'
        )

    def _ensure_reasonable_covariance(
        self,
        pose_msg: PoseWithCovarianceStamped
    ) -> None:
        covariance = list(pose_msg.pose.covariance)

        all_near_zero = all(abs(value) < 1e-9 for value in covariance)

        if all_near_zero:
            covariance = [0.0] * 36
            covariance[0] = self.default_xy_covariance
            covariance[7] = self.default_xy_covariance
            covariance[35] = self.default_yaw_covariance
            pose_msg.pose.covariance = covariance
            return

        if covariance[0] < 1e-6:
            covariance[0] = self.default_xy_covariance
        if covariance[7] < 1e-6:
            covariance[7] = self.default_xy_covariance
        if covariance[35] < 1e-6:
            covariance[35] = self.default_yaw_covariance

        pose_msg.pose.covariance = covariance

    @staticmethod
    def _copy_pose_with_covariance(
        pose_msg: PoseWithCovarianceStamped
    ) -> PoseWithCovarianceStamped:
        copied = PoseWithCovarianceStamped()
        copied.header = pose_msg.header
        copied.pose.pose = pose_msg.pose.pose
        copied.pose.covariance = list(pose_msg.pose.covariance)
        return copied

    def _set_phase(self, new_phase: RecoveryPhase) -> None:
        old_phase = self._phase
        self._phase = new_phase
        self._phase_start_time = self.get_clock().now()

        self.get_logger().info(
            f'nav recovery phase: {old_phase.value} -> {new_phase.value}'
        )

    def _elapsed_in_phase_s(self) -> float:
        if self._phase_start_time is None:
            return 0.0

        return (
            self.get_clock().now() - self._phase_start_time
        ).nanoseconds / 1e9

    def _log_debug(self, text: str) -> None:
        now = self.get_clock().now()
        elapsed_s = (now - self._last_debug_log_time).nanoseconds / 1e9

        if elapsed_s >= self.debug_log_period_s:
            self.get_logger().info(text)
            self._last_debug_log_time = now

    @staticmethod
    def _yaw_from_quaternion_msg(q) -> float:
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)


def main(args=None):
    rclpy.init(args=args)
    node = NavRecoveryManagerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()