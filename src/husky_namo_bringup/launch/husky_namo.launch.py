"""Default launch for Husky NAMO.

This file intentionally launches the legacy working demo.
For the new simplified architecture, use:

    ros2 launch husky_namo_bringup simple_namo_debug.launch.py

Legacy demo:

    ros2 launch husky_namo_bringup legacy_namo.launch.py
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource


def generate_launch_description():
    pkg_share = get_package_share_directory('husky_namo_bringup')

    legacy_launch = os.path.join(
        pkg_share,
        'launch',
        'legacy_namo.launch.py'
    )

    return LaunchDescription([
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(legacy_launch)
        )
    ])