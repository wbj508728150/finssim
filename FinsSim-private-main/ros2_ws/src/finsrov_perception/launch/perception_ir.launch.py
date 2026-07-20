import os
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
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
    camera_params = LaunchConfiguration("camera_params")
    tracker_params = LaunchConfiguration("tracker_params")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "camera_params",
                default_value=source_or_share_path("config", "camera_ir.yaml"),
            ),
            DeclareLaunchArgument(
                "tracker_params",
                default_value=source_or_share_path("config", "apriltag_tracker_ir.yaml"),
            ),
            Node(
                package="finsrov_perception",
                executable="camera_capture",
                name="camera_capture",
                output="screen",
                parameters=[camera_params],
            ),
            Node(
                package="finsrov_perception",
                executable="apriltag_tracker",
                name="apriltag_tracker",
                output="screen",
                parameters=[tracker_params],
            ),
        ]
    )
