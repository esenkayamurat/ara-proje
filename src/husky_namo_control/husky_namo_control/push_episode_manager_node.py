"""Push episode manager for the simplified Husky NAMO architecture.

Current scope:
- Plan cancel sonrası push episode başlatır.
- Movable obstacle detection + TF ile obstacle pozisyonunu yaklaşık hesaplar.
- M20-D: Tek approach pose yerine costmap-feasible approach pose adayı seçer.
- Nav2 ile approach_pose noktasına gider.
- Approach sonrası current TF pose'u /initialpose olarak yayınlar.
- Push öncesi robotu planlanan push yönüne hizalar.
- CONTACT_APPROACH ile kutuya kontrollü yaklaşır.
- Push sırasında yaw lock uygular.
- M20-C: Mesafe tabanlı push uygular.
- Recovery yapar.
- Costmap clear çağırır.
- Original goal'u tekrar Nav2'ye gönderir.
- Resume sonrası plan hâlâ kötüyse tekrar push döngüsüne girer.

This node publishes TwistStamped to Clearpath rc_teleop cmd_vel topic.
"""

import json
import math
from typing import Optional

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, TwistStamped
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String
from vision_msgs.msg import Detection3DArray

from tf2_ros import Buffer, TransformException, TransformListener


class PushEpisodeManagerNode(Node):
    """Push episode FSM with costmap-feasible approach, yaw alignment, push and recovery."""

    def __init__(self):
        super().__init__('push_episode_manager_node')

        self.declare_parameter('simple_stop_state_topic', '/husky_namo/simple_stop_state')
        self.declare_parameter('push_trigger_debug_topic', '/husky_namo/push_trigger_debug')
        self.declare_parameter('goal_pose_topic', '/a200_0000/goal_pose')
        self.declare_parameter('detection_topic', '/husky_namo/detections')

        self.declare_parameter('push_episode_state_topic', '/husky_namo/push_episode_state')
        self.declare_parameter('push_plan_debug_topic', '/husky_namo/push_plan_debug')
        self.declare_parameter('approach_pose_debug_topic', '/husky_namo/approach_pose_debug')

        self.declare_parameter('navigate_action', '/a200_0000/navigate_to_pose')

        self.declare_parameter('map_frame', 'map')
        self.declare_parameter('base_frame', 'base_link')

        self.declare_parameter('state_publish_rate_hz', 5.0)
        self.declare_parameter('debug_log_period_s', 1.0)

        self.declare_parameter('analyze_debug_duration_s', 0.2)

        self.declare_parameter('detection_timeout_s', 4.0)
        self.declare_parameter('ready_class_id', 'READY_TO_PUSH')
        self.declare_parameter('far_class_id', 'FAR')
        self.declare_parameter('min_detection_area_ratio', 0.005)

        self.declare_parameter('analyze_requires_detection', True)
        self.declare_parameter('debug_push_distance_m', 0.60)
        self.declare_parameter('debug_standoff_m', 1.45)

        self.declare_parameter('use_map_based_approach_pose', True)
        self.declare_parameter('camera_horizontal_half_fov_rad', 0.60)
        self.declare_parameter('min_valid_detection_depth_m', 0.30)
        self.declare_parameter('max_valid_detection_depth_m', 8.00)

        self.declare_parameter('max_abs_detection_error_x_for_approach', 1.50)
        self.declare_parameter('min_approach_distance_from_robot_m', 0.10)
        self.declare_parameter('max_approach_distance_from_robot_m', 8.00)
        self.declare_parameter('reject_approach_pose_if_invalid', False)

        # M20-D costmap-feasible approach pose.
        self.declare_parameter('enable_costmap_feasible_approach', True)
        self.declare_parameter('global_costmap_topic', '/a200_0000/global_costmap/costmap')

        self.declare_parameter('approach_standoff_candidates_m', [1.20, 1.45, 1.70, 2.00])
        self.declare_parameter('approach_lateral_candidates_m', [0.00, 0.25, -0.25, 0.45, -0.45])

        self.declare_parameter('approach_costmap_occupied_threshold', 80)
        self.declare_parameter('approach_costmap_unknown_is_blocked', True)
        self.declare_parameter('approach_costmap_safety_radius_m', 0.25)

        self.declare_parameter('fallback_to_geometric_approach_if_no_feasible_candidate', True)

        self.declare_parameter('enable_approach_skeleton', True)
        self.declare_parameter('approach_debug_duration_s', 1.5)
        self.declare_parameter('skip_real_approach_until_map_pose_available', False)

        self.declare_parameter('enable_real_approach_nav2', True)
        self.declare_parameter('approach_goal_timeout_s', 40.0)

        self.declare_parameter('enable_fallback_resume', False)
        self.declare_parameter('fallback_resume_delay_s', 1.0)

        self.declare_parameter('max_push_attempts_per_obstacle', 3)
        self.declare_parameter('max_total_push_attempts', 4)

        # EXECUTE + RECOVER.
        self.declare_parameter('execute_cmd_vel_topic', '/a200_0000/rc_teleop/cmd_vel')

        self.declare_parameter('execute_requires_detection', True)
        self.declare_parameter('execute_detection_timeout_s', 3.0)
        self.declare_parameter('execute_max_abs_error_x', 1.20)
        self.declare_parameter('execute_min_depth_m', 0.10)
        self.declare_parameter('execute_max_depth_m', 4.00)

        self.declare_parameter('execute_push_linear_speed', 0.38)
        self.declare_parameter('execute_push_duration_s', 7.0)
        self.declare_parameter('enable_recovery_after_push', False)

        self.declare_parameter('execute_recovery_linear_speed', -0.30)
        self.declare_parameter('execute_recovery_duration_s', 2.2)

        self.declare_parameter('execute_final_stop_duration_s', 0.6)

        # CONTACT APPROACH.
        self.declare_parameter('enable_contact_approach', True)
        self.declare_parameter('contact_approach_linear_speed', 0.18)
        self.declare_parameter('contact_target_depth_m', 0.25)
        self.declare_parameter('contact_approach_timeout_s', 8.0)
        self.declare_parameter('contact_max_abs_error_x', 1.20)
        self.declare_parameter('contact_angular_kp', 0.25)
        self.declare_parameter('contact_max_angular_speed', 0.20)

        # VERIFY / RESUME.
        self.declare_parameter(
            'local_clear_service',
            '/a200_0000/local_costmap/clear_entirely_local_costmap'
        )
        self.declare_parameter(
            'global_clear_service',
            '/a200_0000/global_costmap/clear_entirely_global_costmap'
        )

        self.declare_parameter('enable_costmap_clear_after_push', True)
        self.declare_parameter('wait_after_costmap_clear_s', 1.0)
        self.declare_parameter('enable_resume_after_verify', True)

        # Repeat push.
        self.declare_parameter('enable_repeat_push_if_resume_plan_bad', True)
        self.declare_parameter('resume_plan_verify_delay_s', 2.5)
        self.declare_parameter('repeat_push_wait_s', 0.5)
        self.declare_parameter('require_movable_detection_for_repeat_push', True)

        # Initialpose reset after approach.
        self.declare_parameter('initialpose_topic', '/a200_0000/initialpose')
        self.declare_parameter('enable_initialpose_reset_after_approach', True)
        self.declare_parameter('wait_after_initialpose_s', 0.7)
        self.declare_parameter('initialpose_covariance_xy', 0.25)
        self.declare_parameter('initialpose_covariance_yaw', 0.10)

        # Align push yaw + yaw lock during push.
        self.declare_parameter('enable_align_push_yaw', True)
        self.declare_parameter('align_push_yaw_tolerance_rad', 0.07)
        self.declare_parameter('align_push_yaw_timeout_s', 4.0)
        self.declare_parameter('align_push_yaw_kp', 1.20)
        self.declare_parameter('align_push_yaw_max_angular_speed', 0.45)

        self.declare_parameter('execute_push_yaw_lock_enabled', True)
        self.declare_parameter('execute_push_yaw_kp', 0.80)
        self.declare_parameter('execute_push_max_angular_speed', 0.35)

        # Distance-based push.
        self.declare_parameter('use_distance_based_push', True)
        self.declare_parameter('execute_push_distance_m', 1.20)
        self.declare_parameter('execute_push_max_duration_s', 7.0)
        self.declare_parameter('execute_push_min_duration_s', 1.0)

        simple_stop_state_topic = self.get_parameter('simple_stop_state_topic').value
        push_trigger_debug_topic = self.get_parameter('push_trigger_debug_topic').value
        goal_pose_topic = self.get_parameter('goal_pose_topic').value
        detection_topic = self.get_parameter('detection_topic').value

        push_episode_state_topic = self.get_parameter('push_episode_state_topic').value
        push_plan_debug_topic = self.get_parameter('push_plan_debug_topic').value
        approach_pose_debug_topic = self.get_parameter('approach_pose_debug_topic').value

        navigate_action = self.get_parameter('navigate_action').value

        self.map_frame = str(self.get_parameter('map_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)

        state_publish_rate_hz = float(self.get_parameter('state_publish_rate_hz').value)
        self.debug_log_period_s = float(self.get_parameter('debug_log_period_s').value)

        self.analyze_debug_duration_s = float(self.get_parameter('analyze_debug_duration_s').value)

        self.detection_timeout_s = float(self.get_parameter('detection_timeout_s').value)
        self.ready_class_id = str(self.get_parameter('ready_class_id').value)
        self.far_class_id = str(self.get_parameter('far_class_id').value)
        self.min_detection_area_ratio = float(self.get_parameter('min_detection_area_ratio').value)

        self.analyze_requires_detection = bool(self.get_parameter('analyze_requires_detection').value)
        self.debug_push_distance_m = float(self.get_parameter('debug_push_distance_m').value)
        self.debug_standoff_m = float(self.get_parameter('debug_standoff_m').value)

        self.use_map_based_approach_pose = bool(self.get_parameter('use_map_based_approach_pose').value)
        self.camera_horizontal_half_fov_rad = float(self.get_parameter('camera_horizontal_half_fov_rad').value)
        self.min_valid_detection_depth_m = float(self.get_parameter('min_valid_detection_depth_m').value)
        self.max_valid_detection_depth_m = float(self.get_parameter('max_valid_detection_depth_m').value)

        self.max_abs_detection_error_x_for_approach = float(
            self.get_parameter('max_abs_detection_error_x_for_approach').value
        )
        self.min_approach_distance_from_robot_m = float(
            self.get_parameter('min_approach_distance_from_robot_m').value
        )
        self.max_approach_distance_from_robot_m = float(
            self.get_parameter('max_approach_distance_from_robot_m').value
        )
        self.reject_approach_pose_if_invalid = bool(
            self.get_parameter('reject_approach_pose_if_invalid').value
        )

        self.enable_costmap_feasible_approach = bool(
            self.get_parameter('enable_costmap_feasible_approach').value
        )
        global_costmap_topic = self.get_parameter('global_costmap_topic').value

        self.approach_standoff_candidates_m = [
            float(x) for x in self.get_parameter('approach_standoff_candidates_m').value
        ]
        self.approach_lateral_candidates_m = [
            float(x) for x in self.get_parameter('approach_lateral_candidates_m').value
        ]

        self.approach_costmap_occupied_threshold = int(
            self.get_parameter('approach_costmap_occupied_threshold').value
        )
        self.approach_costmap_unknown_is_blocked = bool(
            self.get_parameter('approach_costmap_unknown_is_blocked').value
        )
        self.approach_costmap_safety_radius_m = float(
            self.get_parameter('approach_costmap_safety_radius_m').value
        )

        self.fallback_to_geometric_approach_if_no_feasible_candidate = bool(
            self.get_parameter('fallback_to_geometric_approach_if_no_feasible_candidate').value
        )

        self.enable_approach_skeleton = bool(self.get_parameter('enable_approach_skeleton').value)
        self.approach_debug_duration_s = float(self.get_parameter('approach_debug_duration_s').value)
        self.skip_real_approach_until_map_pose_available = bool(
            self.get_parameter('skip_real_approach_until_map_pose_available').value
        )

        self.enable_real_approach_nav2 = bool(self.get_parameter('enable_real_approach_nav2').value)
        self.approach_goal_timeout_s = float(self.get_parameter('approach_goal_timeout_s').value)

        self.enable_fallback_resume = bool(self.get_parameter('enable_fallback_resume').value)
        self.fallback_resume_delay_s = float(self.get_parameter('fallback_resume_delay_s').value)

        self.max_push_attempts_per_obstacle = int(self.get_parameter('max_push_attempts_per_obstacle').value)
        self.max_total_push_attempts = int(self.get_parameter('max_total_push_attempts').value)

        execute_cmd_vel_topic = self.get_parameter('execute_cmd_vel_topic').value

        self.execute_requires_detection = bool(self.get_parameter('execute_requires_detection').value)
        self.execute_detection_timeout_s = float(self.get_parameter('execute_detection_timeout_s').value)
        self.execute_max_abs_error_x = float(self.get_parameter('execute_max_abs_error_x').value)
        self.execute_min_depth_m = float(self.get_parameter('execute_min_depth_m').value)
        self.execute_max_depth_m = float(self.get_parameter('execute_max_depth_m').value)

        self.execute_push_linear_speed = float(self.get_parameter('execute_push_linear_speed').value)
        self.execute_push_duration_s = float(self.get_parameter('execute_push_duration_s').value)

        self.enable_recovery_after_push = bool(
            self.get_parameter('enable_recovery_after_push').value
        )

        self.execute_recovery_linear_speed = float(
            self.get_parameter('execute_recovery_linear_speed').value
        )
        self.execute_recovery_duration_s = float(
            self.get_parameter('execute_recovery_duration_s').value
        )
        self.execute_final_stop_duration_s = float(
            self.get_parameter('execute_final_stop_duration_s').value
        )

        self.enable_contact_approach = bool(
            self.get_parameter('enable_contact_approach').value
        )
        self.contact_approach_linear_speed = float(
            self.get_parameter('contact_approach_linear_speed').value
        )
        self.contact_target_depth_m = float(
            self.get_parameter('contact_target_depth_m').value
        )
        self.contact_approach_timeout_s = float(
            self.get_parameter('contact_approach_timeout_s').value
        )
        self.contact_max_abs_error_x = float(
            self.get_parameter('contact_max_abs_error_x').value
        )
        self.contact_angular_kp = float(
            self.get_parameter('contact_angular_kp').value
        )
        self.contact_max_angular_speed = float(
            self.get_parameter('contact_max_angular_speed').value
        )

        local_clear_service = self.get_parameter('local_clear_service').value
        global_clear_service = self.get_parameter('global_clear_service').value

        self.enable_costmap_clear_after_push = bool(
            self.get_parameter('enable_costmap_clear_after_push').value
        )
        self.wait_after_costmap_clear_s = float(
            self.get_parameter('wait_after_costmap_clear_s').value
        )
        self.enable_resume_after_verify = bool(
            self.get_parameter('enable_resume_after_verify').value
        )

        self.enable_repeat_push_if_resume_plan_bad = bool(
            self.get_parameter('enable_repeat_push_if_resume_plan_bad').value
        )
        self.resume_plan_verify_delay_s = float(
            self.get_parameter('resume_plan_verify_delay_s').value
        )
        self.repeat_push_wait_s = float(
            self.get_parameter('repeat_push_wait_s').value
        )
        self.require_movable_detection_for_repeat_push = bool(
            self.get_parameter('require_movable_detection_for_repeat_push').value
        )

        initialpose_topic = self.get_parameter('initialpose_topic').value

        self.enable_initialpose_reset_after_approach = bool(
            self.get_parameter('enable_initialpose_reset_after_approach').value
        )
        self.wait_after_initialpose_s = float(
            self.get_parameter('wait_after_initialpose_s').value
        )
        self.initialpose_covariance_xy = float(
            self.get_parameter('initialpose_covariance_xy').value
        )
        self.initialpose_covariance_yaw = float(
            self.get_parameter('initialpose_covariance_yaw').value
        )

        self.enable_align_push_yaw = bool(
            self.get_parameter('enable_align_push_yaw').value
        )
        self.align_push_yaw_tolerance_rad = float(
            self.get_parameter('align_push_yaw_tolerance_rad').value
        )
        self.align_push_yaw_timeout_s = float(
            self.get_parameter('align_push_yaw_timeout_s').value
        )
        self.align_push_yaw_kp = float(
            self.get_parameter('align_push_yaw_kp').value
        )
        self.align_push_yaw_max_angular_speed = float(
            self.get_parameter('align_push_yaw_max_angular_speed').value
        )

        self.execute_push_yaw_lock_enabled = bool(
            self.get_parameter('execute_push_yaw_lock_enabled').value
        )
        self.execute_push_yaw_kp = float(
            self.get_parameter('execute_push_yaw_kp').value
        )
        self.execute_push_max_angular_speed = float(
            self.get_parameter('execute_push_max_angular_speed').value
        )

        self.use_distance_based_push = bool(
            self.get_parameter('use_distance_based_push').value
        )
        self.execute_push_distance_m = float(
            self.get_parameter('execute_push_distance_m').value
        )
        self.execute_push_max_duration_s = float(
            self.get_parameter('execute_push_max_duration_s').value
        )
        self.execute_push_min_duration_s = float(
            self.get_parameter('execute_push_min_duration_s').value
        )

        self._stop_state_sub = self.create_subscription(
            String,
            simple_stop_state_topic,
            self._simple_stop_state_cb,
            10
        )
        self._trigger_sub = self.create_subscription(
            String,
            push_trigger_debug_topic,
            self._push_trigger_cb,
            10
        )
        self._goal_sub = self.create_subscription(
            PoseStamped,
            goal_pose_topic,
            self._goal_cb,
            10
        )
        self._detection_sub = self.create_subscription(
            Detection3DArray,
            detection_topic,
            self._detection_cb,
            10
        )
        self._global_costmap_sub = self.create_subscription(
            OccupancyGrid,
            global_costmap_topic,
            self._global_costmap_cb,
            10
        )

        self._state_pub = self.create_publisher(String, push_episode_state_topic, 10)
        self._push_plan_pub = self.create_publisher(String, push_plan_debug_topic, 10)
        self._approach_pose_pub = self.create_publisher(PoseStamped, approach_pose_debug_topic, 10)
        self._cmd_vel_pub = self.create_publisher(TwistStamped, execute_cmd_vel_topic, 10)
        self._initialpose_pub = self.create_publisher(
            PoseWithCovarianceStamped,
            initialpose_topic,
            10
        )

        self._local_clear_client = self.create_client(
            ClearEntireCostmap,
            local_clear_service
        )
        self._global_clear_client = self.create_client(
            ClearEntireCostmap,
            global_clear_service
        )

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._nav_client = ActionClient(self, NavigateToPose, navigate_action)

        self._timer = self.create_timer(1.0 / state_publish_rate_hz, self._tick)

        self._state = 'NORMAL'
        self._last_reason = 'waiting for blocked stopped state'

        self._latest_stop_state: Optional[dict] = None
        self._latest_trigger: Optional[dict] = None

        self._original_goal: Optional[PoseStamped] = None
        self._goal_seen = False
        self._goal_received_time = None

        self._latest_detection_class: Optional[str] = None
        self._latest_detection_area_ratio = 0.0
        self._latest_detection_error_x = 0.0
        self._latest_detection_depth_m = None
        self._latest_detection_time = None

        self._latest_global_costmap: Optional[OccupancyGrid] = None
        self._latest_costmap_time = None

        self._episode_active = False
        self._episode_start_time = None
        self._state_enter_time = self.get_clock().now()

        self._current_obstacle_attempts = 0
        self._total_push_attempts = 0

        self._latest_push_plan: Optional[dict] = None
        self._latest_approach_pose: Optional[PoseStamped] = None
        self._latest_push_yaw: Optional[float] = None

        self._last_approach_candidate_debug = []

        self._push_start_pose: Optional[dict] = None
        self._push_projected_distance_m = 0.0
        self._push_euclidean_distance_m = 0.0

        self._approach_goal_sent = False
        self._approach_goal_handle = None
        self._approach_send_future = None
        self._approach_result_future = None
        self._approach_result_text = None
        self._approach_goal_start_time = None

        self._resume_goal_sent = False
        self._resume_goal_handle = None
        self._resume_send_future = None
        self._resume_result_future = None
        self._resume_result_text = None
        self._resume_goal_start_time = None
        self._resume_cancel_future = None

        self._local_clear_future = None
        self._global_clear_future = None
        self._costmap_clear_requested = False
        self._costmap_clear_result_text = None

        self._initialpose_reset_requested = False
        self._initialpose_reset_result_text = None

        self._last_debug_log_time = self.get_clock().now()

        self.get_logger().info(
            'push_episode_manager_node M20-D started '
            f'(cmd_vel={execute_cmd_vel_topic}, navigate_action={navigate_action}, '
            f'global_costmap={global_costmap_topic}, map_frame={self.map_frame}, '
            f'base_frame={self.base_frame})'
        )

    def _goal_cb(self, msg: PoseStamped) -> None:
        self._original_goal = msg
        self._goal_seen = True
        self._goal_received_time = self.get_clock().now()

        self._episode_active = False
        self._episode_start_time = None
        self._current_obstacle_attempts = 0

        self._latest_push_plan = None
        self._latest_approach_pose = None
        self._latest_push_yaw = None
        self._last_approach_candidate_debug = []

        self._reset_push_execution()
        self._reset_approach_goal()
        self._reset_resume_goal()
        self._reset_costmap_clear()
        self._reset_initialpose_reset()

        self._publish_zero_cmd_vel()

        self._set_state('NORMAL', 'new original goal stored; push episode reset')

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
        self._latest_detection_depth_m = float(detection.bbox.center.position.z)
        self._latest_detection_time = self.get_clock().now()

    def _global_costmap_cb(self, msg: OccupancyGrid) -> None:
        self._latest_global_costmap = msg
        self._latest_costmap_time = self.get_clock().now()

    def _simple_stop_state_cb(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Failed to parse simple stop state JSON: {exc}')
            return

        self._latest_stop_state = payload
        stop_state = payload.get('state', None)

        if stop_state == 'BLOCKED_STOPPED' and self._state == 'NORMAL':
            self._start_episode_from_blocked_stop()

    def _push_trigger_cb(self, msg: String) -> None:
        try:
            self._latest_trigger = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warn(f'Failed to parse push trigger JSON: {exc}')

    def _tick(self) -> None:
        self._step_fsm()
        self._publish_state()
        self._publish_push_plan_debug()
        self._publish_approach_pose_debug()
        self._publish_cmd_for_active_motion_state()

    def _step_fsm(self) -> None:
        if self._state == 'ANALYZE':
            if self._state_elapsed_s() < self.analyze_debug_duration_s:
                return

            if self._push_attempt_limits_exceeded():
                self._set_state('FALLBACK', 'push attempt limit exceeded; fallback required')
                return

            push_plan = self._analyze_v1()
            self._latest_push_plan = push_plan

            if push_plan is not None and bool(push_plan.get('valid', False)):
                self._set_state('PUSH_PLAN_READY', 'ANALYZE v1 produced a valid PushPlan')
                return

            self._latest_approach_pose = None
            self._latest_push_yaw = None
            self._set_state('FALLBACK', 'ANALYZE v1 rejected PushPlan')
            return

        if self._state == 'PUSH_PLAN_READY':
            if not self.enable_approach_skeleton:
                return

            if not self.enable_real_approach_nav2:
                self._set_state(
                    'APPROACH',
                    'APPROACH skeleton started; real Nav2 approach disabled'
                )
                return

            self._send_approach_goal_to_nav2()
            return

        if self._state == 'APPROACH':
            if self._state_elapsed_s() < self.approach_debug_duration_s:
                return

            if self.skip_real_approach_until_map_pose_available:
                self._set_state(
                    'APPROACH_SKIPPED',
                    'real approach skipped; validated debug approach pose is only visualized'
                )
                return

            self._set_state(
                'FALLBACK',
                'real approach requested but enable_real_approach_nav2 is false'
            )
            return

        if self._state == 'APPROACH_REQUESTED':
            self._check_approach_goal_accepted()
            return

        if self._state == 'APPROACH_ACTIVE':
            self._check_approach_timeout()
            self._check_approach_result()
            return

        if self._state == 'APPROACH_SUCCEEDED':
            if self.enable_initialpose_reset_after_approach:
                self._set_state(
                    'INITIALPOSE_RESET',
                    'approach pose reached; publishing current TF pose as initialpose'
                )
            else:
                self._set_state(
                    'ALIGN_PUSH_YAW_READY',
                    'approach pose reached; initialpose reset disabled'
                )
            return

        if self._state == 'INITIALPOSE_RESET':
            self._publish_zero_cmd_vel()
            self._publish_current_tf_as_initialpose()

            self._set_state(
                'WAIT_AFTER_INITIALPOSE',
                'initialpose reset step completed; waiting before push yaw alignment'
            )
            return

        if self._state == 'WAIT_AFTER_INITIALPOSE':
            self._publish_zero_cmd_vel()

            if self._state_elapsed_s() < self.wait_after_initialpose_s:
                return

            self._set_state(
                'ALIGN_PUSH_YAW_READY',
                'wait after initialpose completed; preparing push yaw alignment'
            )
            return

        if self._state == 'ALIGN_PUSH_YAW_READY':
            if self.enable_align_push_yaw:
                self._set_state(
                    'ALIGN_PUSH_YAW',
                    'aligning robot yaw to planned push direction'
                )
            else:
                self._set_state(
                    'CONTACT_APPROACH_READY',
                    'push yaw alignment disabled; preparing contact approach'
                )
            return

        if self._state == 'ALIGN_PUSH_YAW':
            yaw_error = self._get_push_yaw_error()

            if yaw_error is None:
                self._publish_zero_cmd_vel()
                self._set_state(
                    'CONTACT_APPROACH_READY',
                    'push yaw alignment skipped because yaw error is unavailable'
                )
                return

            if abs(yaw_error) <= self.align_push_yaw_tolerance_rad:
                self._publish_zero_cmd_vel()
                self._set_state(
                    'CONTACT_APPROACH_READY',
                    f'push yaw aligned; yaw_error={yaw_error:.3f}'
                )
                return

            if self._state_elapsed_s() >= self.align_push_yaw_timeout_s:
                self._publish_zero_cmd_vel()
                self._set_state(
                    'CONTACT_APPROACH_READY',
                    f'push yaw alignment timeout; yaw_error={yaw_error:.3f}'
                )
                return

            return

        if self._state == 'CONTACT_APPROACH_READY':
            if self.enable_contact_approach:
                self._set_state(
                    'CONTACT_APPROACH',
                    'starting slow contact approach before push'
                )
            else:
                self._set_state(
                    'ALIGN_READY',
                    'contact approach disabled; direct execute mode enabled'
                )
            return

        if self._state == 'CONTACT_APPROACH':
            contact_result = self._contact_approach_status()

            if contact_result == 'REACHED':
                self._publish_zero_cmd_vel()
                self._set_state(
                    'ALIGN_READY',
                    'contact target depth reached; ready to execute push'
                )
                return

            if contact_result == 'BLOCKED':
                self._publish_zero_cmd_vel()
                self._set_state(
                    'EXECUTE_BLOCKED',
                    'contact approach safety check failed'
                )
                return

            if self._state_elapsed_s() >= self.contact_approach_timeout_s:
                self._publish_zero_cmd_vel()
                self._set_state(
                    'ALIGN_READY',
                    'contact approach timeout; continuing to execute with current pose'
                )
                return

            return

        if self._state == 'ALIGN_READY':
            if self._execute_precheck_passed():
                self._current_obstacle_attempts += 1
                self._total_push_attempts += 1

                self._set_state(
                    'EXECUTE_READY',
                    'minimal pre-execute check passed'
                )
            else:
                self._set_state(
                    'EXECUTE_BLOCKED',
                    'minimal pre-execute check failed'
                )
            return

        if self._state == 'EXECUTE_READY':
            self._reset_push_execution()
            self._set_state(
                'EXECUTE_PUSH',
                'starting closed-loop push with yaw lock'
            )
            return

        if self._state == 'EXECUTE_PUSH':
            self._ensure_push_start_pose()
            self._update_push_distance()

            elapsed_s = self._state_elapsed_s()

            if self.use_distance_based_push:
                if (
                    elapsed_s >= self.execute_push_min_duration_s
                    and self._push_projected_distance_m >= self.execute_push_distance_m
                ):
                    self._publish_zero_cmd_vel()

                    if self.enable_recovery_after_push:
                        self._set_state(
                            'RECOVER',
                            'distance-based push target reached; starting recovery'
                        )
                    else:
                        self._set_state(
                            'FINAL_STOP',
                            'distance-based push target reached; recovery disabled'
                        )
                    return

                if elapsed_s >= self.execute_push_max_duration_s:
                    self._publish_zero_cmd_vel()

                    if self.enable_recovery_after_push:
                        self._set_state(
                            'RECOVER',
                            'distance-based push max duration reached; starting recovery'
                        )
                    else:
                        self._set_state(
                            'FINAL_STOP',
                            'distance-based push max duration reached; recovery disabled'
                        )
                    return

            else:
                if elapsed_s >= self.execute_push_duration_s:
                    self._publish_zero_cmd_vel()

                    if self.enable_recovery_after_push:
                        self._set_state(
                            'RECOVER',
                            'duration-based push completed; starting recovery'
                        )
                    else:
                        self._set_state(
                            'FINAL_STOP',
                            'duration-based push completed; recovery disabled'
                        )
                    return

            return

        if self._state == 'RECOVER':
            if self._state_elapsed_s() >= self.execute_recovery_duration_s:
                self._publish_zero_cmd_vel()
                self._set_state(
                    'FINAL_STOP',
                    'recovery completed; final stop'
                )
            return

        if self._state == 'FINAL_STOP':
            self._publish_zero_cmd_vel()

            if self._state_elapsed_s() >= self.execute_final_stop_duration_s:
                self._set_state(
                    'VERIFY_READY',
                    'push and recovery completed; ready for verification'
                )
            return

        if self._state == 'VERIFY_READY':
            self._publish_zero_cmd_vel()

            if self.enable_costmap_clear_after_push:
                self._set_state(
                    'CLEAR_COSTMAPS',
                    'starting costmap clear after push'
                )
            else:
                self._set_state(
                    'WAIT_AFTER_CLEAR',
                    'costmap clear disabled; waiting before resume'
                )
            return

        if self._state == 'CLEAR_COSTMAPS':
            self._publish_zero_cmd_vel()
            self._request_costmap_clear_if_needed()
            self._check_costmap_clear_done()
            return

        if self._state == 'WAIT_AFTER_CLEAR':
            self._publish_zero_cmd_vel()

            if self._state_elapsed_s() < self.wait_after_costmap_clear_s:
                return

            if self.enable_resume_after_verify:
                self._send_original_goal_to_nav2()
            else:
                self._set_state(
                    'VERIFY_DONE',
                    'resume after verify disabled'
                )
            return

        if self._state == 'EXECUTE_BLOCKED':
            self._publish_zero_cmd_vel()
            self._set_state(
                'FALLBACK',
                'execute/contact precheck failed; fallback required'
            )
            return

        if self._state == 'APPROACH_FAILED':
            self._set_state(
                'FALLBACK',
                'approach failed; fallback required'
            )
            return

        if self._state == 'APPROACH_SKIPPED':
            self._set_state(
                'ALIGN_READY',
                'APPROACH skeleton completed; next step is direct execute'
            )
            return

        if self._state == 'RESUME_REQUESTED':
            self._check_resume_goal_accepted()
            return

        if self._state == 'RESUME_ACTIVE':
            self._check_resume_result()
            return

        if self._state == 'RESUME_PLAN_VERIFY':
            self._check_resume_result()

            if self._state != 'RESUME_PLAN_VERIFY':
                return

            self._check_resume_plan_after_delay()
            return

        if self._state == 'REPEAT_PUSH_NEEDED':
            self._publish_zero_cmd_vel()

            if self._state_elapsed_s() < self.repeat_push_wait_s:
                return

            self._reset_approach_goal()
            self._reset_resume_goal()
            self._reset_costmap_clear()
            self._reset_initialpose_reset()
            self._reset_push_execution()

            self._latest_push_plan = None
            self._latest_approach_pose = None
            self._latest_push_yaw = None
            self._last_approach_candidate_debug = []

            self._set_state(
                'ANALYZE',
                'repeat push requested; restarting analyze'
            )
            return

        if self._state == 'RESUME_FAILED':
            if self._can_repeat_push():
                self._set_state(
                    'REPEAT_PUSH_NEEDED',
                    'resume failed and attempts remain; repeat push needed'
                )
            else:
                self._set_state(
                    'FALLBACK',
                    'resume failed and no repeat push attempt remains'
                )
            return

        if self._state == 'FALLBACK':
            self._publish_zero_cmd_vel()

            if not self.enable_fallback_resume:
                return

            if self._state_elapsed_s() < self.fallback_resume_delay_s:
                return

            self._send_original_goal_to_nav2()
            return

    def _reset_push_execution(self) -> None:
        self._push_start_pose = None
        self._push_projected_distance_m = 0.0
        self._push_euclidean_distance_m = 0.0

    def _ensure_push_start_pose(self) -> None:
        if self._push_start_pose is not None:
            return

        robot_pose = self._lookup_robot_pose_in_map()

        if robot_pose is None:
            return

        self._push_start_pose = robot_pose
        self._push_projected_distance_m = 0.0
        self._push_euclidean_distance_m = 0.0

    def _update_push_distance(self) -> None:
        if self._push_start_pose is None:
            return

        robot_pose = self._lookup_robot_pose_in_map()

        if robot_pose is None:
            return

        dx = robot_pose['x'] - self._push_start_pose['x']
        dy = robot_pose['y'] - self._push_start_pose['y']

        self._push_euclidean_distance_m = math.hypot(dx, dy)

        if self._latest_push_yaw is None:
            self._push_projected_distance_m = self._push_euclidean_distance_m
            return

        projected = (
            dx * math.cos(self._latest_push_yaw)
            + dy * math.sin(self._latest_push_yaw)
        )

        self._push_projected_distance_m = max(0.0, projected)

    def _publish_current_tf_as_initialpose(self) -> None:
        if self._initialpose_reset_requested:
            return

        robot_pose = self._lookup_robot_pose_in_map()

        if robot_pose is None:
            self._initialpose_reset_requested = True
            self._initialpose_reset_result_text = 'skipped: robot pose TF lookup failed'
            self.get_logger().warn(self._initialpose_reset_result_text)
            return

        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.map_frame

        msg.pose.pose.position.x = robot_pose['x']
        msg.pose.pose.position.y = robot_pose['y']
        msg.pose.pose.position.z = 0.0

        yaw = robot_pose['yaw']
        msg.pose.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.pose.orientation.w = math.cos(yaw / 2.0)

        msg.pose.covariance[0] = self.initialpose_covariance_xy
        msg.pose.covariance[7] = self.initialpose_covariance_xy
        msg.pose.covariance[35] = self.initialpose_covariance_yaw

        self._initialpose_pub.publish(msg)

        self._initialpose_reset_requested = True
        self._initialpose_reset_result_text = 'published current TF pose as initialpose'

        self.get_logger().warn(
            f'Initialpose published from TF: '
            f'x={robot_pose["x"]:.3f}, y={robot_pose["y"]:.3f}, yaw={yaw:.3f}'
        )

    def _check_resume_plan_after_delay(self) -> None:
        if not self.enable_repeat_push_if_resume_plan_bad:
            self._set_state(
                'RESUME_ACTIVE',
                'repeat push verification disabled; continue normal resume'
            )
            return

        if self._resume_goal_start_time is None:
            return

        elapsed_s = (
            self.get_clock().now() - self._resume_goal_start_time
        ).nanoseconds / 1e9

        if elapsed_s < self.resume_plan_verify_delay_s:
            return

        if not self._is_resume_plan_bad():
            self._set_state(
                'RESUME_ACTIVE',
                'resume plan verification passed; continue to original goal'
            )
            return

        if not self._can_repeat_push():
            self._set_state(
                'RESUME_ACTIVE',
                'resume plan still bad but push attempt limit reached; continue Nav2'
            )
            return

        self._cancel_resume_goal_if_possible()

        self._set_state(
            'REPEAT_PUSH_NEEDED',
            'resume plan still bad; cancelling resume and repeating push'
        )

    def _is_resume_plan_bad(self) -> bool:
        if self._latest_trigger is None:
            return False

        plan_difference_large = bool(
            self._latest_trigger.get('plan_difference_large', False)
        )

        if not plan_difference_large:
            return False

        if self.require_movable_detection_for_repeat_push:
            return self._is_movable_obstacle_seen()

        return True

    def _can_repeat_push(self) -> bool:
        if not self.enable_repeat_push_if_resume_plan_bad:
            return False

        if self._current_obstacle_attempts >= self.max_push_attempts_per_obstacle:
            return False

        if self._total_push_attempts >= self.max_total_push_attempts:
            return False

        return True

    def _cancel_resume_goal_if_possible(self) -> None:
        if self._resume_goal_handle is None:
            return

        try:
            self._resume_cancel_future = self._resume_goal_handle.cancel_goal_async()
            self.get_logger().warn('Resume goal cancel requested before repeat push.')
        except Exception as exc:
            self.get_logger().warn(f'Failed to cancel resume goal: {exc}')

    def _execute_precheck_passed(self) -> bool:
        if not self.execute_requires_detection:
            return True

        if self._latest_detection_time is None:
            self._last_reason = 'execute precheck failed: no detection timestamp'
            return False

        age_s = (
            self.get_clock().now() - self._latest_detection_time
        ).nanoseconds / 1e9

        if age_s > self.execute_detection_timeout_s:
            self._last_reason = f'execute precheck failed: detection stale age={age_s:.2f}s'
            return False

        if self._latest_detection_class not in (self.ready_class_id, self.far_class_id):
            self._last_reason = (
                f'execute precheck failed: invalid class={self._latest_detection_class}'
            )
            return False

        if abs(self._latest_detection_error_x) > self.execute_max_abs_error_x:
            self._last_reason = (
                f'execute precheck failed: error_x={self._latest_detection_error_x:.3f}'
            )
            return False

        if self._latest_detection_depth_m is None:
            self._last_reason = 'execute precheck failed: missing depth'
            return False

        if self._latest_detection_depth_m < self.execute_min_depth_m:
            self._last_reason = (
                f'execute precheck failed: depth too small={self._latest_detection_depth_m:.3f}'
            )
            return False

        if self._latest_detection_depth_m > self.execute_max_depth_m:
            self._last_reason = (
                f'execute precheck failed: depth too large={self._latest_detection_depth_m:.3f}'
            )
            return False

        return True

    def _contact_approach_status(self) -> str:
        if self._latest_detection_time is None:
            self._last_reason = 'contact approach blocked: no detection timestamp'
            return 'BLOCKED'

        age_s = (
            self.get_clock().now() - self._latest_detection_time
        ).nanoseconds / 1e9

        if age_s > self.execute_detection_timeout_s:
            self._last_reason = (
                f'contact approach blocked: detection stale age={age_s:.2f}s'
            )
            return 'BLOCKED'

        if self._latest_detection_class not in (self.ready_class_id, self.far_class_id):
            self._last_reason = (
                f'contact approach blocked: invalid class={self._latest_detection_class}'
            )
            return 'BLOCKED'

        if self._latest_detection_depth_m is None:
            self._last_reason = 'contact approach blocked: missing depth'
            return 'BLOCKED'

        if abs(self._latest_detection_error_x) > self.contact_max_abs_error_x:
            self._last_reason = (
                f'contact approach blocked: error_x={self._latest_detection_error_x:.3f}'
            )
            return 'BLOCKED'

        if self._latest_detection_depth_m <= self.contact_target_depth_m:
            return 'REACHED'

        return 'RUNNING'

    def _publish_cmd_for_active_motion_state(self) -> None:
        if self._state == 'ALIGN_PUSH_YAW':
            self._publish_align_push_yaw_cmd()
            return

        if self._state == 'CONTACT_APPROACH':
            self._publish_contact_approach_cmd()
            return

        if self._state == 'EXECUTE_PUSH':
            self._publish_push_cmd()
            return

        if self._state == 'RECOVER':
            self._publish_twist(linear_x=self.execute_recovery_linear_speed)
            return

        if self._state in (
            'INITIALPOSE_RESET',
            'WAIT_AFTER_INITIALPOSE',
            'ALIGN_PUSH_YAW_READY',
            'FINAL_STOP',
            'VERIFY_READY',
            'CLEAR_COSTMAPS',
            'WAIT_AFTER_CLEAR',
            'REPEAT_PUSH_NEEDED',
            'FALLBACK',
            'EXECUTE_BLOCKED',
        ):
            self._publish_zero_cmd_vel()
            return

    def _publish_align_push_yaw_cmd(self) -> None:
        yaw_error = self._get_push_yaw_error()

        if yaw_error is None:
            self._publish_zero_cmd_vel()
            return

        angular_z = self.align_push_yaw_kp * yaw_error
        angular_z = self._clamp(
            angular_z,
            -self.align_push_yaw_max_angular_speed,
            self.align_push_yaw_max_angular_speed
        )

        self._publish_twist(
            linear_x=0.0,
            angular_z=angular_z
        )

    def _publish_contact_approach_cmd(self) -> None:
        status = self._contact_approach_status()

        if status != 'RUNNING':
            self._publish_zero_cmd_vel()
            return

        angular_z = -self.contact_angular_kp * self._latest_detection_error_x

        angular_z = self._clamp(
            angular_z,
            -self.contact_max_angular_speed,
            self.contact_max_angular_speed
        )

        self._publish_twist(
            linear_x=self.contact_approach_linear_speed,
            angular_z=angular_z
        )

    def _publish_push_cmd(self) -> None:
        angular_z = 0.0

        if self.execute_push_yaw_lock_enabled:
            yaw_error = self._get_push_yaw_error()

            if yaw_error is not None:
                angular_z = self.execute_push_yaw_kp * yaw_error
                angular_z = self._clamp(
                    angular_z,
                    -self.execute_push_max_angular_speed,
                    self.execute_push_max_angular_speed
                )

        self._publish_twist(
            linear_x=self.execute_push_linear_speed,
            angular_z=angular_z
        )

    def _publish_twist(self, linear_x: float, angular_z: float = 0.0) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.base_frame

        msg.twist.linear.x = float(linear_x)
        msg.twist.linear.y = 0.0
        msg.twist.linear.z = 0.0

        msg.twist.angular.x = 0.0
        msg.twist.angular.y = 0.0
        msg.twist.angular.z = float(angular_z)

        self._cmd_vel_pub.publish(msg)

    def _publish_zero_cmd_vel(self) -> None:
        self._publish_twist(linear_x=0.0, angular_z=0.0)

    def _send_approach_goal_to_nav2(self) -> None:
        if self._approach_goal_sent:
            return

        if self._latest_approach_pose is None:
            self._set_state('APPROACH_FAILED', 'cannot approach because approach_pose is missing')
            return

        if not self._nav_client.server_is_ready():
            self.get_logger().warn('NavigateToPose action server is not ready yet. Waiting...')
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self._latest_approach_pose

        self._approach_send_future = self._nav_client.send_goal_async(goal_msg)
        self._approach_goal_sent = True
        self._approach_result_text = None
        self._approach_goal_start_time = self.get_clock().now()

        self._set_state('APPROACH_REQUESTED', 'validated approach pose sent to Nav2')

    def _check_approach_goal_accepted(self) -> None:
        if self._approach_send_future is None:
            return

        if not self._approach_send_future.done():
            return

        goal_handle = self._approach_send_future.result()

        if not goal_handle.accepted:
            self._approach_result_text = 'approach goal rejected by Nav2'
            self._set_state('APPROACH_FAILED', 'approach goal rejected by Nav2')
            return

        self._approach_goal_handle = goal_handle
        self._approach_result_future = goal_handle.get_result_async()

        self._set_state('APPROACH_ACTIVE', 'approach goal accepted by Nav2; waiting for result')

    def _check_approach_timeout(self) -> None:
        if self._state != 'APPROACH_ACTIVE':
            return

        if self._approach_goal_start_time is None:
            return

        elapsed_s = (
            self.get_clock().now() - self._approach_goal_start_time
        ).nanoseconds / 1e9

        if elapsed_s <= self.approach_goal_timeout_s:
            return

        self._approach_result_text = f'approach timeout after {elapsed_s:.2f}s'
        self._set_state('APPROACH_FAILED', self._approach_result_text)

    def _check_approach_result(self) -> None:
        if self._approach_result_future is None:
            return

        if not self._approach_result_future.done():
            return

        result = self._approach_result_future.result()
        status = int(result.status)

        self._approach_result_text = f'Nav2 approach result status={status}'

        if status == 4:
            self._set_state('APPROACH_SUCCEEDED', 'Nav2 reached approach pose')
        else:
            self._set_state(
                'APPROACH_FAILED',
                f'Nav2 approach finished with non-success status={status}'
            )

    def _request_costmap_clear_if_needed(self) -> None:
        if self._costmap_clear_requested:
            return

        if not self._local_clear_client.service_is_ready():
            self.get_logger().warn('Local costmap clear service is not ready yet.')
            return

        if not self._global_clear_client.service_is_ready():
            self.get_logger().warn('Global costmap clear service is not ready yet.')
            return

        request = ClearEntireCostmap.Request()

        self._local_clear_future = self._local_clear_client.call_async(request)
        self._global_clear_future = self._global_clear_client.call_async(request)

        self._costmap_clear_requested = True
        self._costmap_clear_result_text = None

        self.get_logger().warn('Costmap clear requested after push.')

    def _check_costmap_clear_done(self) -> None:
        if not self._costmap_clear_requested:
            return

        if self._local_clear_future is None or self._global_clear_future is None:
            return

        if not self._local_clear_future.done():
            return

        if not self._global_clear_future.done():
            return

        local_ok = True
        global_ok = True

        try:
            self._local_clear_future.result()
        except Exception as exc:
            local_ok = False
            self.get_logger().warn(f'Local costmap clear failed: {exc}')

        try:
            self._global_clear_future.result()
        except Exception as exc:
            global_ok = False
            self.get_logger().warn(f'Global costmap clear failed: {exc}')

        self._costmap_clear_result_text = (
            f'local_ok={local_ok}, global_ok={global_ok}'
        )

        self._set_state(
            'WAIT_AFTER_CLEAR',
            'costmap clear completed; waiting before resume'
        )

    def _send_original_goal_to_nav2(self) -> None:
        if self._resume_goal_sent:
            return

        if self._original_goal is None:
            self._set_state('RESUME_FAILED', 'cannot resume because original goal is missing')
            return

        if not self._nav_client.server_is_ready():
            self.get_logger().warn('NavigateToPose action server is not ready yet. Waiting...')
            return

        goal_msg = NavigateToPose.Goal()
        goal_msg.pose = self._original_goal

        self._resume_send_future = self._nav_client.send_goal_async(goal_msg)
        self._resume_goal_sent = True
        self._resume_result_text = None
        self._resume_goal_start_time = self.get_clock().now()

        self._set_state('RESUME_REQUESTED', 'original goal sent back to Nav2 after verify')

    def _check_resume_goal_accepted(self) -> None:
        if self._resume_send_future is None:
            return

        if not self._resume_send_future.done():
            return

        goal_handle = self._resume_send_future.result()

        if not goal_handle.accepted:
            self._resume_result_text = 'resume goal rejected by Nav2'
            self._set_state('RESUME_FAILED', 'resume goal rejected by Nav2')
            return

        self._resume_goal_handle = goal_handle
        self._resume_result_future = goal_handle.get_result_async()

        if self.enable_repeat_push_if_resume_plan_bad:
            self._set_state(
                'RESUME_PLAN_VERIFY',
                'resume goal accepted; verifying resumed plan before continuing'
            )
        else:
            self._set_state('RESUME_ACTIVE', 'resume goal accepted by Nav2; waiting for result')

    def _check_resume_result(self) -> None:
        if self._resume_result_future is None:
            return

        if not self._resume_result_future.done():
            return

        result = self._resume_result_future.result()
        status = int(result.status)

        self._resume_result_text = f'Nav2 result status={status}'

        if status == 4:
            self._episode_active = False
            self._set_state('RESUME_SUCCEEDED', 'Nav2 reached original goal after push verify')
        else:
            self._set_state('RESUME_FAILED', f'Nav2 resume finished with non-success status={status}')

    def _analyze_v1(self) -> Optional[dict]:
        self._last_approach_candidate_debug = []

        if self.analyze_requires_detection and not self._is_movable_obstacle_seen():
            return self._invalid_push_plan('fresh movable obstacle detection is not available')

        class_id = self._latest_detection_class
        area_ratio = self._latest_detection_area_ratio
        error_x = self._latest_detection_error_x
        depth_m = self._latest_detection_depth_m

        if depth_m is None:
            return self._invalid_push_plan('detection depth is missing')

        if depth_m < self.min_valid_detection_depth_m:
            return self._invalid_push_plan(f'detection depth too small: {depth_m:.3f}')

        if depth_m > self.max_valid_detection_depth_m:
            return self._invalid_push_plan(f'detection depth too large: {depth_m:.3f}')

        if abs(error_x) > self.max_abs_detection_error_x_for_approach:
            return self._invalid_push_plan(
                f'detection lateral error too large for approach: {error_x:.3f}'
            )

        if self._original_goal is None:
            return self._invalid_push_plan('original goal is missing')

        robot_pose = self._lookup_robot_pose_in_map()
        if robot_pose is None:
            return self._invalid_push_plan('robot pose TF lookup failed')

        robot_x = robot_pose['x']
        robot_y = robot_pose['y']
        robot_yaw = robot_pose['yaw']

        bearing = error_x * self.camera_horizontal_half_fov_rad
        object_yaw = robot_yaw + bearing

        object_x = robot_x + depth_m * math.cos(object_yaw)
        object_y = robot_y + depth_m * math.sin(object_yaw)

        goal_x = self._original_goal.pose.position.x
        goal_y = self._original_goal.pose.position.y

        push_dx = goal_x - robot_x
        push_dy = goal_y - robot_y
        push_norm = math.hypot(push_dx, push_dy)

        if push_norm < 1e-6:
            return self._invalid_push_plan('robot-goal direction is degenerate')

        push_dx /= push_norm
        push_dy /= push_norm

        selected_candidate = self._select_approach_candidate(
            object_x=object_x,
            object_y=object_y,
            push_dx=push_dx,
            push_dy=push_dy,
        )

        if selected_candidate is None:
            self._latest_approach_pose = None
            self._latest_push_yaw = None
            return self._invalid_push_plan(
                'no costmap-feasible approach candidate and fallback is disabled'
            )

        approach_x = selected_candidate['x']
        approach_y = selected_candidate['y']
        selected_standoff = selected_candidate['standoff']
        selected_lateral = selected_candidate['lateral']
        selected_costmap_reason = selected_candidate['reason']
        selected_costmap_feasible = selected_candidate['costmap_feasible']

        approach_yaw = math.atan2(
            object_y - approach_y,
            object_x - approach_x
        )
 
        push_yaw = approach_yaw
        self._latest_push_yaw = push_yaw
            
        approach_distance_from_robot = math.hypot(
            approach_x - robot_x,
            approach_y - robot_y
        )

        validation_errors = self._validate_approach_pose(
            approach_distance_from_robot=approach_distance_from_robot,
            error_x=error_x,
            depth_m=depth_m,
        )

        if validation_errors and self.reject_approach_pose_if_invalid:
            self._latest_approach_pose = None
            self._latest_push_yaw = None
            return self._invalid_push_plan(
                'approach pose validation failed: ' + '; '.join(validation_errors)
            )

        approach_pose = self._make_pose_stamped(
            x=approach_x,
            y=approach_y,
            yaw=approach_yaw,
            frame_id=self.map_frame
        )

        self._latest_approach_pose = approach_pose

        estimated_contact_distance_m = max(0.0, depth_m - selected_standoff)

        return {
            'valid': True,
            'version': 'M20-D_COSTMAP_FEASIBLE_APPROACH',
            'reason': 'fresh movable obstacle detection, TF pose and approach candidate selected',
            'class_id': class_id,
            'area_ratio': round(area_ratio, 4),
            'error_x': round(error_x, 4),
            'depth_m': round(depth_m, 4),
            'bearing_rad': round(bearing, 4),

            'robot_x': round(robot_x, 4),
            'robot_y': round(robot_y, 4),
            'robot_yaw': round(robot_yaw, 4),

            'object_x': round(object_x, 4),
            'object_y': round(object_y, 4),

            'goal_x': round(goal_x, 4),
            'goal_y': round(goal_y, 4),

            'push_direction_source': 'ROBOT_TO_GOAL_DEBUG',
            'push_direction_x': round(push_dx, 4),
            'push_direction_y': round(push_dy, 4),
            'push_yaw': round(push_yaw, 4),

            'approach_mode': 'COSTMAP_FEASIBLE_APPROACH_THEN_ALIGN_PUSH_YAW_THEN_DISTANCE_PUSH',
            'approach_pose_available': True,
            'approach_x': round(approach_x, 4),
            'approach_y': round(approach_y, 4),
            'approach_yaw': round(approach_yaw, 4),
            'approach_distance_from_robot_m': round(approach_distance_from_robot, 4),

            'selected_standoff_m': round(selected_standoff, 4),
            'selected_lateral_m': round(selected_lateral, 4),
            'selected_costmap_feasible': selected_costmap_feasible,
            'selected_costmap_reason': selected_costmap_reason,

            'enable_costmap_feasible_approach': self.enable_costmap_feasible_approach,
            'costmap_available': self._latest_global_costmap is not None,
            'costmap_candidate_count': len(self._last_approach_candidate_debug),
            'costmap_candidates': self._last_approach_candidate_debug[:20],

            'target_push_distance_m': round(self.execute_push_distance_m, 4),
            'estimated_contact_distance_m': round(estimated_contact_distance_m, 4),

            'validation_passed': len(validation_errors) == 0,
            'validation_errors': validation_errors,

            'next_expected_state': 'APPROACH_REQUESTED',
        }

    def _select_approach_candidate(
        self,
        object_x: float,
        object_y: float,
        push_dx: float,
        push_dy: float,
    ) -> Optional[dict]:
        lateral_dx = -push_dy
        lateral_dy = push_dx

        geometric_fallback = None

        for standoff in self.approach_standoff_candidates_m:
            for lateral in self.approach_lateral_candidates_m:
                candidate_x = object_x - push_dx * standoff + lateral_dx * lateral
                candidate_y = object_y - push_dy * standoff + lateral_dy * lateral

                reason = 'costmap check disabled'
                feasible = True

                if self.enable_costmap_feasible_approach:
                    feasible, reason = self._is_pose_costmap_feasible(candidate_x, candidate_y)

                debug_item = {
                    'x': round(candidate_x, 4),
                    'y': round(candidate_y, 4),
                    'standoff': round(standoff, 4),
                    'lateral': round(lateral, 4),
                    'feasible': feasible,
                    'reason': reason,
                }
                self._last_approach_candidate_debug.append(debug_item)

                if geometric_fallback is None and lateral == 0.0:
                    geometric_fallback = {
                        'x': candidate_x,
                        'y': candidate_y,
                        'standoff': standoff,
                        'lateral': lateral,
                        'costmap_feasible': feasible,
                        'reason': reason,
                    }

                if feasible:
                    return {
                        'x': candidate_x,
                        'y': candidate_y,
                        'standoff': standoff,
                        'lateral': lateral,
                        'costmap_feasible': True,
                        'reason': reason,
                    }

        if self.fallback_to_geometric_approach_if_no_feasible_candidate:
            if geometric_fallback is not None:
                geometric_fallback['costmap_feasible'] = False
                geometric_fallback['reason'] = 'fallback geometric candidate used; no feasible costmap candidate'
                return geometric_fallback

            first_standoff = self.approach_standoff_candidates_m[0]
            candidate_x = object_x - push_dx * first_standoff
            candidate_y = object_y - push_dy * first_standoff

            return {
                'x': candidate_x,
                'y': candidate_y,
                'standoff': first_standoff,
                'lateral': 0.0,
                'costmap_feasible': False,
                'reason': 'fallback default geometric candidate used; no candidates available'
            }

        return None

    def _is_pose_costmap_feasible(self, x: float, y: float) -> tuple[bool, str]:
        if self._latest_global_costmap is None:
            if self.fallback_to_geometric_approach_if_no_feasible_candidate:
                return True, 'costmap unavailable; optimistic fallback enabled'
            return False, 'costmap unavailable'

        costmap = self._latest_global_costmap
        info = costmap.info

        if info.resolution <= 0.0:
            return False, 'invalid costmap resolution'

        mx = int((x - info.origin.position.x) / info.resolution)
        my = int((y - info.origin.position.y) / info.resolution)

        if mx < 0 or my < 0 or mx >= info.width or my >= info.height:
            return False, 'outside costmap bounds'

        radius_cells = max(
            0,
            int(math.ceil(self.approach_costmap_safety_radius_m / info.resolution))
        )

        for cy in range(my - radius_cells, my + radius_cells + 1):
            for cx in range(mx - radius_cells, mx + radius_cells + 1):
                if cx < 0 or cy < 0 or cx >= info.width or cy >= info.height:
                    return False, 'safety radius outside costmap bounds'

                dx = (cx - mx) * info.resolution
                dy = (cy - my) * info.resolution

                if math.hypot(dx, dy) > self.approach_costmap_safety_radius_m:
                    continue

                index = cy * info.width + cx
                value = int(costmap.data[index])

                if value < 0:
                    if self.approach_costmap_unknown_is_blocked:
                        return False, 'unknown cell inside safety radius'
                    continue

                if value >= self.approach_costmap_occupied_threshold:
                    return False, f'occupied/inflated cell value={value} inside safety radius'

        return True, 'free in global costmap safety radius'

    def _invalid_push_plan(self, reason: str) -> dict:
        return {
            'valid': False,
            'version': 'M20-D_COSTMAP_FEASIBLE_APPROACH',
            'reason': reason,
            'state': self._state,
            'class_id': self._latest_detection_class,
            'area_ratio': round(self._latest_detection_area_ratio, 4),
            'error_x': round(self._latest_detection_error_x, 4),
            'depth_m': (
                round(self._latest_detection_depth_m, 4)
                if self._latest_detection_depth_m is not None
                else None
            ),
            'approach_pose_available': False,
            'validation_passed': False,
            'enable_costmap_feasible_approach': self.enable_costmap_feasible_approach,
            'costmap_available': self._latest_global_costmap is not None,
            'costmap_candidate_count': len(self._last_approach_candidate_debug),
            'costmap_candidates': self._last_approach_candidate_debug[:20],
        }

    def _validate_approach_pose(
        self,
        approach_distance_from_robot: float,
        error_x: float,
        depth_m: float,
    ) -> list[str]:
        errors = []

        if abs(error_x) > self.max_abs_detection_error_x_for_approach:
            errors.append(
                f'abs(error_x)={abs(error_x):.3f} > '
                f'{self.max_abs_detection_error_x_for_approach:.3f}'
            )

        if approach_distance_from_robot < self.min_approach_distance_from_robot_m:
            errors.append(
                f'approach_distance={approach_distance_from_robot:.3f} < '
                f'{self.min_approach_distance_from_robot_m:.3f}'
            )

        if approach_distance_from_robot > self.max_approach_distance_from_robot_m:
            errors.append(
                f'approach_distance={approach_distance_from_robot:.3f} > '
                f'{self.max_approach_distance_from_robot_m:.3f}'
            )

        if depth_m < self.min_valid_detection_depth_m:
            errors.append(
                f'depth={depth_m:.3f} < {self.min_valid_detection_depth_m:.3f}'
            )

        if depth_m > self.max_valid_detection_depth_m:
            errors.append(
                f'depth={depth_m:.3f} > {self.max_valid_detection_depth_m:.3f}'
            )

        return errors

    def _lookup_robot_pose_in_map(self) -> Optional[dict]:
        try:
            transform = self._tf_buffer.lookup_transform(
                self.map_frame,
                self.base_frame,
                rclpy.time.Time()
            )
        except TransformException as exc:
            self.get_logger().warn(
                f'Could not lookup transform {self.map_frame}->{self.base_frame}: {exc}'
            )
            return None

        translation = transform.transform.translation
        rotation = transform.transform.rotation

        yaw = self._yaw_from_quaternion(
            x=rotation.x,
            y=rotation.y,
            z=rotation.z,
            w=rotation.w
        )

        return {
            'x': float(translation.x),
            'y': float(translation.y),
            'yaw': yaw,
        }

    def _get_push_yaw_error(self) -> Optional[float]:
        if self._latest_push_yaw is None:
            return None

        robot_pose = self._lookup_robot_pose_in_map()

        if robot_pose is None:
            return None

        current_yaw = robot_pose['yaw']
        return self._normalize_angle(self._latest_push_yaw - current_yaw)

    @staticmethod
    def _yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    @staticmethod
    def _normalize_angle(angle: float) -> float:
        while angle > math.pi:
            angle -= 2.0 * math.pi

        while angle < -math.pi:
            angle += 2.0 * math.pi

        return angle

    @staticmethod
    def _clamp(value: float, min_value: float, max_value: float) -> float:
        return max(min_value, min(max_value, value))

    def _make_pose_stamped(self, x: float, y: float, yaw: float, frame_id: str) -> PoseStamped:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id

        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = 0.0

        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)

        return msg

    def _start_episode_from_blocked_stop(self) -> None:
        if not self._goal_seen or self._original_goal is None:
            self._set_state('FALLBACK', 'blocked stopped received but original goal is missing')
            return

        self._episode_active = True
        self._episode_start_time = self.get_clock().now()
        self._latest_push_plan = None
        self._latest_approach_pose = None
        self._latest_push_yaw = None
        self._last_approach_candidate_debug = []

        self._reset_push_execution()
        self._reset_approach_goal()
        self._reset_resume_goal()
        self._reset_costmap_clear()
        self._reset_initialpose_reset()

        self._set_state('BLOCKED_STOPPED', 'Nav2 cancelled; push episode can start')
        self._set_state('ANALYZE', 'starting ANALYZE v1 validated map-debug phase')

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

    def _push_attempt_limits_exceeded(self) -> bool:
        if self._current_obstacle_attempts >= self.max_push_attempts_per_obstacle:
            return True

        if self._total_push_attempts >= self.max_total_push_attempts:
            return True

        return False

    def _reset_approach_goal(self) -> None:
        self._approach_goal_sent = False
        self._approach_goal_handle = None
        self._approach_send_future = None
        self._approach_result_future = None
        self._approach_result_text = None
        self._approach_goal_start_time = None

    def _reset_resume_goal(self) -> None:
        self._resume_goal_sent = False
        self._resume_goal_handle = None
        self._resume_send_future = None
        self._resume_result_future = None
        self._resume_result_text = None
        self._resume_goal_start_time = None
        self._resume_cancel_future = None

    def _reset_costmap_clear(self) -> None:
        self._local_clear_future = None
        self._global_clear_future = None
        self._costmap_clear_requested = False
        self._costmap_clear_result_text = None

    def _reset_initialpose_reset(self) -> None:
        self._initialpose_reset_requested = False
        self._initialpose_reset_result_text = None

    def _set_state(self, new_state: str, reason: str) -> None:
        if new_state == self._state and reason == self._last_reason:
            return

        old_state = self._state
        self._state = new_state
        self._last_reason = reason
        self._state_enter_time = self.get_clock().now()

        self.get_logger().warn(
            f'PushEpisode state: {old_state} -> {new_state}. Reason: {reason}'
        )

    def _publish_state(self) -> None:
        current_push_yaw_error = self._get_push_yaw_error()

        payload = {
            'state': self._state,
            'reason': self._last_reason,
            'episode_active': self._episode_active,
            'state_elapsed_s': round(self._state_elapsed_s(), 3),
            'episode_elapsed_s': self._episode_elapsed_s(),

            'goal_seen': self._goal_seen,
            'original_goal_available': self._original_goal is not None,

            'current_obstacle_attempts': self._current_obstacle_attempts,
            'total_push_attempts': self._total_push_attempts,
            'max_push_attempts_per_obstacle': self.max_push_attempts_per_obstacle,
            'max_total_push_attempts': self.max_total_push_attempts,

            'movable_obstacle_seen': self._is_movable_obstacle_seen(),
            'latest_push_plan_valid': (
                self._latest_push_plan is not None
                and bool(self._latest_push_plan.get('valid', False))
            ),
            'approach_pose_available': self._latest_approach_pose is not None,

            'enable_costmap_feasible_approach': self.enable_costmap_feasible_approach,
            'costmap_available': self._latest_global_costmap is not None,
            'costmap_age_s': self._age_from_stamp(self._latest_costmap_time),
            'approach_costmap_safety_radius_m': self.approach_costmap_safety_radius_m,
            'approach_costmap_occupied_threshold': self.approach_costmap_occupied_threshold,
            'approach_costmap_unknown_is_blocked': self.approach_costmap_unknown_is_blocked,
            'last_approach_candidate_count': len(self._last_approach_candidate_debug),

            'enable_real_approach_nav2': self.enable_real_approach_nav2,
            'approach_goal_sent': self._approach_goal_sent,
            'approach_result': self._approach_result_text,

            'enable_initialpose_reset_after_approach': (
                self.enable_initialpose_reset_after_approach
            ),
            'initialpose_reset_requested': self._initialpose_reset_requested,
            'initialpose_reset_result': self._initialpose_reset_result_text,
            'wait_after_initialpose_s': self.wait_after_initialpose_s,

            'enable_align_push_yaw': self.enable_align_push_yaw,
            'align_push_yaw_tolerance_rad': self.align_push_yaw_tolerance_rad,
            'align_push_yaw_timeout_s': self.align_push_yaw_timeout_s,
            'align_push_yaw_kp': self.align_push_yaw_kp,
            'align_push_yaw_max_angular_speed': self.align_push_yaw_max_angular_speed,
            'latest_push_yaw': (
                round(self._latest_push_yaw, 4)
                if self._latest_push_yaw is not None
                else None
            ),
            'current_push_yaw_error': (
                round(current_push_yaw_error, 4)
                if current_push_yaw_error is not None
                else None
            ),

            'enable_contact_approach': self.enable_contact_approach,
            'contact_target_depth_m': self.contact_target_depth_m,
            'contact_approach_timeout_s': self.contact_approach_timeout_s,

            'execute_push_linear_speed': self.execute_push_linear_speed,
            'execute_push_duration_s': self.execute_push_duration_s,
            'execute_push_yaw_lock_enabled': self.execute_push_yaw_lock_enabled,
            'enable_recovery_after_push': self.enable_recovery_after_push,
            'execute_push_yaw_kp': self.execute_push_yaw_kp,
            'execute_push_max_angular_speed': self.execute_push_max_angular_speed,

            'use_distance_based_push': self.use_distance_based_push,
            'execute_push_distance_m': self.execute_push_distance_m,
            'execute_push_max_duration_s': self.execute_push_max_duration_s,
            'execute_push_min_duration_s': self.execute_push_min_duration_s,
            'push_projected_distance_m': round(self._push_projected_distance_m, 4),
            'push_euclidean_distance_m': round(self._push_euclidean_distance_m, 4),
            'push_start_pose_available': self._push_start_pose is not None,

            'execute_recovery_linear_speed': self.execute_recovery_linear_speed,
            'execute_recovery_duration_s': self.execute_recovery_duration_s,

            'enable_costmap_clear_after_push': self.enable_costmap_clear_after_push,
            'costmap_clear_requested': self._costmap_clear_requested,
            'costmap_clear_result': self._costmap_clear_result_text,

            'enable_resume_after_verify': self.enable_resume_after_verify,
            'resume_goal_sent': self._resume_goal_sent,
            'resume_result': self._resume_result_text,

            'enable_repeat_push_if_resume_plan_bad': self.enable_repeat_push_if_resume_plan_bad,
            'resume_plan_verify_delay_s': self.resume_plan_verify_delay_s,
            'repeat_push_wait_s': self.repeat_push_wait_s,
            'require_movable_detection_for_repeat_push': self.require_movable_detection_for_repeat_push,
            'can_repeat_push': self._can_repeat_push(),

            'last_trigger_plan_difference_large': (
                self._latest_trigger.get('plan_difference_large', None)
                if self._latest_trigger is not None
                else None
            ),
        }

        if self._original_goal is not None:
            payload['original_goal_x'] = round(self._original_goal.pose.position.x, 4)
            payload['original_goal_y'] = round(self._original_goal.pose.position.y, 4)

        payload['detection_class'] = self._latest_detection_class
        payload['detection_area_ratio'] = round(self._latest_detection_area_ratio, 4)
        payload['detection_error_x'] = round(self._latest_detection_error_x, 4)
        payload['detection_depth_m'] = (
            round(self._latest_detection_depth_m, 4)
            if self._latest_detection_depth_m is not None
            else None
        )
        payload['detection_fresh'] = self._is_detection_fresh()

        if self._latest_trigger is not None:
            payload['last_trigger_reason'] = self._latest_trigger.get('reason', None)
            payload['length_ratio'] = self._latest_trigger.get('length_ratio', None)
            payload['length_delta_m'] = self._latest_trigger.get('length_delta_m', None)
            payload['mean_deviation_m'] = self._latest_trigger.get('mean_deviation_m', None)

        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._state_pub.publish(msg)

        self._log_debug_periodically(msg.data)

    def _publish_push_plan_debug(self) -> None:
        if self._latest_push_plan is None:
            payload = {
                'valid': False,
                'reason': 'no push plan generated yet',
                'state': self._state,
                'costmap_available': self._latest_global_costmap is not None,
                'costmap_candidate_count': len(self._last_approach_candidate_debug),
                'costmap_candidates': self._last_approach_candidate_debug[:20],
            }
        else:
            payload = {
                **self._latest_push_plan,
                'state': self._state,
                'episode_active': self._episode_active,
            }

        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        self._push_plan_pub.publish(msg)

    def _publish_approach_pose_debug(self) -> None:
        if self._latest_approach_pose is None:
            return

        self._latest_approach_pose.header.stamp = self.get_clock().now().to_msg()
        self._approach_pose_pub.publish(self._latest_approach_pose)

    def _state_elapsed_s(self) -> float:
        elapsed_s = (
            self.get_clock().now() - self._state_enter_time
        ).nanoseconds / 1e9

        return elapsed_s

    def _episode_elapsed_s(self):
        if self._episode_start_time is None:
            return None

        elapsed_s = (
            self.get_clock().now() - self._episode_start_time
        ).nanoseconds / 1e9

        return round(elapsed_s, 3)

    def _age_from_stamp(self, stamp):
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
    node = PushEpisodeManagerNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()