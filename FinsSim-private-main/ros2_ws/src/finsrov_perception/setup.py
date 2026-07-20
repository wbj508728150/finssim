import os
from glob import glob

from setuptools import find_packages, setup


package_name = "finsrov_perception"


setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(include=[package_name, f"{package_name}.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml", "README.zh-CN.md"]),
        (os.path.join("share", package_name, "config"), glob(os.path.join("config", "*.yaml"))),
        (os.path.join("share", package_name, "calibration"), glob(os.path.join("calibration", "*.yaml"))),
        (os.path.join("share", package_name, "docs"), glob(os.path.join("docs", "*.md"))),
        (os.path.join("share", package_name, "launch"), glob(os.path.join("launch", "*.launch.py"))),
    ],
    install_requires=["setuptools>=68", "numpy>=1.24", "PyYAML>=5.4"],
    zip_safe=True,
    maintainer="OpenAI Codex",
    maintainer_email="support@openai.com",
    description="Camera capture and AprilTag tracking for FinsROV fixed-overhead localization.",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "camera_capture = finsrov_perception.camera_capture_node:main",
            "apriltag_tracker = finsrov_perception.apriltag_tracker_node:main",
            "direct_perception = finsrov_perception.direct_perception_node:main",
            "perception_monitor = finsrov_perception.perception_monitor:main",
            "capture_chessboard_images = finsrov_perception.calibration_tools.capture_chessboard_images:main",
            "calibrate_camera_chessboard = finsrov_perception.calibration_tools.calibrate_camera_chessboard:main",
            "collect_homography_points = finsrov_perception.calibration_tools.collect_homography_points:main",
            "evaluate_homography_yaml = finsrov_perception.calibration_tools.evaluate_homography_yaml:main",
            "scan_fiducial_tags = finsrov_perception.calibration_tools.scan_fiducial_tags:main",
        ],
    },
)
