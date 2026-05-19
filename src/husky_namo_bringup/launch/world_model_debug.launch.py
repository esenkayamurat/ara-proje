"""Debug-only launch for Husky NAMO world model, decision and pre-push planner.

Starts only:
- color_obstacle_detector
- world_model_node
- decision_node
- pre_push_planner_node

Does not start:
- fsm_node
- push_controller
- nav_recovery_manager
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('husky_namo_bringup')
    params_file = os.path.join(pkg_share, 'config', 'params.yaml')

    color_detector_node = Node(
        package='husky_namo_perception',
        executable='color_obstacle_detector',
        name='color_obstacle_detector',
        output='screen',
        parameters=[params_file],
    )

    world_model_node = Node(
        package='husky_namo_world_model',
        executable='world_model_node',
        name='world_model_node',
        output='screen',
        parameters=[params_file],
    )

    decision_node = Node(
        package='husky_namo_decision',
        executable='decision_node',
        name='decision_node',
        output='screen',
        parameters=[params_file],
    )

    pre_push_planner_node = Node(
        package='husky_namo_decision',
        executable='pre_push_planner_node',
        name='pre_push_planner_node',
        output='screen',
        parameters=[params_file],
    )

    return LaunchDescription([
        color_detector_node,
        world_model_node,
        decision_node,
        pre_push_planner_node,
    ])