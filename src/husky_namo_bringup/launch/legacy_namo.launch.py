"""Top-level launch for the Husky NAMO project.

M9-A launch:
- color_obstacle_detector
- fsm_node
- push_controller
- nav_recovery_manager

This launch does NOT start:
- Gazebo
- Clearpath Nav2
- RViz
- custom NAMO twist_mux

Command flow:
- push_controller publishes to /a200_0000/rc_teleop/cmd_vel
- Clearpath /a200_0000/twist_mux handles priority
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

    fsm_node = Node(
        package='husky_namo_fsm',
        executable='fsm_node',
        name='fsm_node',
        output='screen',
        parameters=[params_file],
    )

    push_controller_node = Node(
        package='husky_namo_control',
        executable='push_controller',
        name='push_controller',
        output='screen',
        parameters=[params_file],
    )

    nav_recovery_manager_node = Node(
        package='husky_namo_fsm',
        executable='nav_recovery_manager',
        name='nav_recovery_manager',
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

    return LaunchDescription([
        color_detector_node,
        fsm_node,
        push_controller_node,
        nav_recovery_manager_node,
        world_model_node,
    ])