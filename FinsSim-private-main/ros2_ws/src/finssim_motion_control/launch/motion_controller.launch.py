from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    params_file = LaunchConfiguration("params_file")
    backend_name = LaunchConfiguration("backend_name")
    checkpoint_path = LaunchConfiguration("checkpoint_path")
    vehicle_name = LaunchConfiguration("vehicle_name")
    default_params_file = PathJoinSubstitution(
        [FindPackageShare("finssim_motion_control"), "config", "controller.yaml"]
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=default_params_file,
                description="YAML parameter file for the motion controller.",
            ),
            DeclareLaunchArgument(
                "backend_name",
                default_value="traditional_pid_position",
                description="Backend config name from python/finssim_rl.",
            ),
            DeclareLaunchArgument(
                "checkpoint_path",
                default_value="",
                description="Checkpoint path for RL / hybrid backends.",
            ),
            DeclareLaunchArgument(
                "vehicle_name",
                default_value="FinsROV",
                description="Vehicle name used to derive default topic names.",
            ),
            Node(
                package="finssim_motion_control",
                executable="motion_controller",
                name="motion_controller",
                output="screen",
                parameters=[
                    params_file,
                    {
                        "backend_name": backend_name,
                        "checkpoint_path": checkpoint_path,
                        "vehicle_name": vehicle_name,
                    },
                ],
            ),
        ]
    )
