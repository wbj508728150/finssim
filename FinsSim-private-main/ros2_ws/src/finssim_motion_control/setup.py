import os
from glob import glob

from setuptools import find_packages, setup


package_name = "finssim_motion_control"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(include=[package_name, f"{package_name}.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.md"]),
        (os.path.join("share", package_name, "launch"), glob(os.path.join("launch", "*.launch.py"))),
        (os.path.join("share", package_name, "config"), glob(os.path.join("config", "*.yaml"))),
        (os.path.join("share", package_name, "config", "FinsROV"), glob(os.path.join("config", "FinsROV", "*.yaml"))),
    ],
    install_requires=[
        "setuptools>=68",
        "numpy>=1.24,<2",
    ],
    zip_safe=True,
    maintainer="OpenAI Codex",
    maintainer_email="support@openai.com",
    description="ROS2 control node for sending motion goals to FinsSim vehicles with pluggable controller backends.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "motion_controller = finssim_motion_control.controller_node:main",
            "reset_service = finssim_motion_control.reset_service:main",
            "send_position_goal = finssim_motion_control.goal_sender:main",
            "send_position_yaw_goal = finssim_motion_control.goal_sender:main",
            "send_velocity_command = finssim_motion_control.goal_sender:velocity_main",
            "cancel_goal = finssim_motion_control.goal_sender:cancel_main",
            "cancel_position_goal = finssim_motion_control.goal_sender:cancel_main",
            "reset_vehicle = finssim_motion_control.goal_sender:reset_main",
            "set_control_mode = finssim_motion_control.goal_sender:control_mode_main",
        ],
    },
)
