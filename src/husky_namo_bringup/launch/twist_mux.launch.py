"""Launches twist_mux for the Husky NAMO project.

Command flow:

    Nav2 / fake nav command
        -> /husky_namo/cmd_vel_nav

    Push controller
        -> /husky_namo/cmd_vel_push

    Our twist_mux
        -> /a200_0000/cmd_vel

The push command has higher priority than navigation.
"""

import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('husky_namo_bringup')
    twist_mux_config = os.path.join(pkg_share, 'config', 'twist_mux.yaml')

    twist_mux_node = Node(
        package='twist_mux',
        executable='twist_mux',
        name='twist_mux',
        output='screen',
        parameters=[twist_mux_config],
        remappings=[
            ('cmd_vel_out', '/a200_0000/cmd_vel'),
        ],
    )

    return LaunchDescription([
        twist_mux_node,
    ])