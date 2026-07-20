cmake_minimum_required(VERSION 3.16)
project(finsrov_perception_native)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(ament_index_cpp REQUIRED)
find_package(finsrov_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc videoio imgcodecs calib3d)
find_package(yaml-cpp REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(APRILTAG REQUIRED apriltag)

add_executable(direct_apriltag_node src/direct_apriltag_node.cpp)
target_include_directories(direct_apriltag_node PRIVATE
  ${APRILTAG_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
)
target_link_directories(direct_apriltag_node PRIVATE ${APRILTAG_LIBRARY_DIRS})
target_link_libraries(direct_apriltag_node
  ${APRILTAG_LIBRARIES}
  ${OpenCV_LIBRARIES}
  yaml-cpp::yaml-cpp
)
target_compile_options(direct_apriltag_node PRIVATE ${APRILTAG_CFLAGS_OTHER})
ament_target_dependencies(direct_apriltag_node
  ament_index_cpp
  finsrov_msgs
  geometry_msgs
  rclcpp
  sensor_msgs
  std_msgs
)

install(TARGETS direct_apriltag_node
  RUNTIME DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY config launch docs
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
