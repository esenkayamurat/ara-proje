"""Execution launch for the simplified Husky NAMO architecture.

This file is reserved for the future execution pipeline.

Planned nodes:
- color_obstacle_detector
- plan_monitor_node
- push_coordinator_node
- push_controller
- nav_recovery_manager or simplified recovery manager

Do not use this launch yet.
"""

from launch import LaunchDescription
from launch.actions import LogInfo


def generate_launch_description():
    return LaunchDescription([
        LogInfo(
            msg=(
                'simple_namo_execution.launch.py is reserved for future use. '
                'Use simple_namo_debug.launch.py for now.'
            )
        )
    ])