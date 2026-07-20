import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def source_or_share_path(*parts):
    repo_root = os.environ.get("FINSSIM_REPO_ROOT")
    if repo_root:
        source_path = Path(repo_root) / "ros2_ws" / "src" / "finsrov_perception" / Path(*parts)
        if source_path.exists():
            return str(source_path)
    return PathJoinSubstitution([FindPackageShare("finsrov_perception"), *parts])


def generate_launch_description():
    params = LaunchConfiguration("params")
    no_gui = LaunchConfiguration("no_gui")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params",
                default_value=source_or_share_path("config", "direct_perception_ir.yaml"),
            ),
            DeclareLaunchArgument("no_gui", default_value="false"),
            Node(
                package="finsrov_perception",
                executable="direct_perception",
                name="direct_perception",
                output="screen",
                parameters=[params],
                condition=UnlessCondition(no_gui),
            ),
            Node(
                package="finsrov_perception",
                executable="direct_perception",
                name="direct_perception",
                output="screen",
                parameters=[params],
                arguments=["--no-gui"],
                condition=IfCondition(no_gui),
            ),
        ]
    )
