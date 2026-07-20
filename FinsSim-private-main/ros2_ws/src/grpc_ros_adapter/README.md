# grpc_ros_adapter

## Introduction

This repo includes functionality for interfacing with Marus over gRPC and publish sensor data over ROS such that it is available to other ROS nodes.

Unity package is maintained in [marus-core](https://github.com/MARUSimulator/marus-core) repository.

Proto messages are maintained in [marus-proto](https://github.com/MARUSimulator/marus-proto) repository.

## Getting started
Recommended ROS distribution is Humble for the ROS2 flow in this workspace.

Setup:
* Clone this repository into your ROS workspace and pull submodules:
`git submodule update --init`
* Clone [uuv_sensor_msgs](https://github.com/labust/uuv_sensor_msgs) into the same workspace.
* Install ROS2 system dependencies such as `cv_bridge`, `python3-opencv`, and `rclpy` through apt.

## Workspace uv environment

This package now relies on the workspace-wide `uv` environment defined at:

```text
/home/fins/UnderwaterSim/Code/marus_ros2/pyproject.toml
```

The shared venv lives at:

```text
/home/fins/UnderwaterSim/Code/marus_ros2/.venv
```

Use the workspace-level wrappers from the repository root:

```bash
cd /home/fins/UnderwaterSim/Code/marus_ros2
./scripts/bootstrap_uv_env.sh
./scripts/colcon_build_uv.sh
./scripts/launch_grpc_ros_adapter.sh
```

The local scripts in `src/grpc_ros_adapter/scripts/` are thin wrappers that
forward to those workspace-level commands.

## Usage and documentation

For usage information and examples visit our [marus-example](https://github.com/MARUSimulator/marus-example) project repository.

For other information and documentation visit our [documentation homepage](https://marusimulator.github.io).

## Credits & Acknowledgements


* [gRPC](https://github.com/grpc/grpc)
* [protobuf](https://github.com/protocolbuffers/protobuf)
* [Gemini Unity simulator](https://github.com/Gemini-team/Gemini)


## Contact
Please feel free to provide feedback or ask questions by creating a Github issue. For other inquiries, please email us at labust@fer.hr or visit our web pages below:
* [Laboratory for Underwater Systems and Technologies - LABUST](https://labust.fer.hr/)

* [University of Zagreb, Faculty of Electrical Engineering and Computing](https://www.fer.unizg.hr/en)

## License
This project is released under the Apache 2.0 License. Please review the [License](https://github.com/MARUSimulator/grpc_ros_adapter/blob/dev/LICENSE) file for more details.
