# ROS Third-Party Code

The ROS2 workspace is managed directly by the FinsSim repository. It currently includes code originally imported from these upstream projects:

- `ros2_ws/src/grpc_ros_adapter`
  - Upstream: `https://github.com/MARUSimulator/grpc_ros_adapter`
  - License: Apache-2.0
  - License file: `ros2_ws/src/grpc_ros_adapter/LICENSE`

- `ros2_ws/src/uuv_sensor_msgs`
  - Upstream: `https://github.com/labust/uuv_sensor_msgs`
  - License: BSD 3-Clause / BSD as declared by package metadata
  - License file: `ros2_ws/src/uuv_sensor_msgs/LICENSE`

- `ros2_ws/src/grpc_ros_adapter/grpc_ros_adapter/protobuf`
  - Upstream submodule used by `grpc_ros_adapter`: `git@github.com:labust/labustsim-proto.git`
  - The absorbed checkout only contains generated Python protobuf modules. No separate license file was present in the checked-out submodule.

When modifying absorbed third-party code, preserve existing copyright and license notices.
