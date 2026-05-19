"""Debug launch for the simplified Husky NAMO architecture.

Started nodes:
- color_obstacle_detector
- plan_monitor_node
- simple_nav_cancel_coordinator_node
- push_episode_manager_node

This launch still does not execute physical pushing.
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

    plan_monitor_node = Node(
        package='husky_namo_plan_monitor',
        executable='plan_monitor_node',
        name='plan_monitor_node',
        output='screen',
        parameters=[params_file],
    )

    simple_nav_cancel_coordinator_node = Node(
        package='husky_namo_control',
        executable='simple_nav_cancel_coordinator_node',
        name='simple_nav_cancel_coordinator_node',
        output='screen',
        parameters=[params_file],
    )

    push_episode_manager_node = Node(
        package='husky_namo_control',
        executable='push_episode_manager_node',
        name='push_episode_manager_node',
        output='screen',
        parameters=[params_file],
        remappings=[
            ('/tf', '/a200_0000/tf'),
            ('/tf_static', '/a200_0000/tf_static'),
        ],
    )

    return LaunchDescription([
        color_detector_node,
        plan_monitor_node,
        simple_nav_cancel_coordinator_node,
        push_episode_manager_node,
    ])