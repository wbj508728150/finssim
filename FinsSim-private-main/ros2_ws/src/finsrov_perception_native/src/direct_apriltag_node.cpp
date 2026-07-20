#include <apriltag/apriltag.h>
#include <apriltag/tag16h5.h>
#include <apriltag/tag25h9.h>
#include <apriltag/tag36h10.h>
#include <apriltag/tag36h11.h>
#include <apriltag/common/image_u8.h>
#include <apriltag/common/zarray.h>

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <finsrov_msgs/msg/april_tag_detection3_d_array.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <std_msgs/msg/string.hpp>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <cctype>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace std::chrono_literals;

namespace
{
struct Settings
{
  std::string device{"/dev/video0"};
  int width{1280};
  int height{720};
  double fps{30.0};
  std::string fourcc{"MJPG"};
  bool enabled{true};
};

struct DetectionResult
{
  bool detected{false};
  bool target_match{false};
  int tag_id{-1};
  int hamming{0};
  double decision_margin{0.0};
  std::string family{"none"};
  std::vector<int> detected_ids;
  cv::Point2d center{0.0, 0.0};
  std::array<cv::Point2d, 4> corners{};
  cv::Point2d world{0.0, 0.0};
  double yaw_rad{0.0};
  bool pnp_valid{false};
  cv::Point3d camera_xyz{0.0, 0.0, 0.0};
  std::array<double, 4> camera_quat_xyzw{0.0, 0.0, 0.0, 1.0};
  std::array<double, 3> camera_rpy_rad{0.0, 0.0, 0.0};
  std::array<double, 3> camera_rpy_deg{0.0, 0.0, 0.0};
  double pnp_reprojection_error_px{0.0};
  double pnp_mean_edge_px{0.0};
  double pnp_edge_z_estimate_m{0.0};
  double pnp_fx_used{0.0};
  double pnp_fy_used{0.0};
};

struct TagFamilyHandle
{
  std::string name;
  apriltag_family_t * family{nullptr};
};

struct CameraCalibration
{
  bool valid{false};
  cv::Mat camera_matrix;
  cv::Mat distortion_coefficients;
  double marker_length_m{0.0};
  int image_width{0};
  int image_height{0};
  std::string camera_name;
};

std::string json_escape(const std::string & input)
{
  std::ostringstream out;
  for (const char c : input) {
    switch (c) {
      case '"': out << "\\\""; break;
      case '\\': out << "\\\\"; break;
      case '\n': out << "\\n"; break;
      case '\r': out << "\\r"; break;
      case '\t': out << "\\t"; break;
      default: out << c; break;
    }
  }
  return out.str();
}

std::string json_string(const std::string & input)
{
  return "\"" + json_escape(input) + "\"";
}

std::string json_int_array(const std::vector<int> & values)
{
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      out << ",";
    }
    out << values[i];
  }
  out << "]";
  return out.str();
}

std::string json_string_array(const std::vector<std::string> & values)
{
  std::ostringstream out;
  out << "[";
  for (size_t i = 0; i < values.size(); ++i) {
    if (i > 0) {
      out << ",";
    }
    out << json_string(values[i]);
  }
  out << "]";
  return out.str();
}

std::string json_point_or_null(bool valid, const cv::Point2d & point)
{
  if (!valid) {
    return "null";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << "[" << point.x << "," << point.y << "]";
  return out.str();
}

std::string json_world_yaw_or_null(bool valid, const cv::Point2d & point, double yaw)
{
  if (!valid) {
    return "null";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << "[" << point.x << "," << point.y << "," << yaw << "]";
  return out.str();
}

std::string json_point3_or_null(bool valid, const cv::Point3d & point)
{
  if (!valid) {
    return "null";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << "[" << point.x << "," << point.y << "," << point.z << "]";
  return out.str();
}

std::string json_quat_or_null(bool valid, const std::array<double, 4> & quat_xyzw)
{
  if (!valid) {
    return "null";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << "[" << quat_xyzw[0] << "," << quat_xyzw[1] << ","
      << quat_xyzw[2] << "," << quat_xyzw[3] << "]";
  return out.str();
}

std::string json_double3_or_null(bool valid, const std::array<double, 3> & values)
{
  if (!valid) {
    return "null";
  }
  std::ostringstream out;
  out << std::fixed << std::setprecision(6) << "[" << values[0] << "," << values[1] << "," << values[2] << "]";
  return out.str();
}

std::string json_detection_details(const std::vector<DetectionResult> & results)
{
  std::ostringstream out;
  out << std::fixed << std::setprecision(6);
  out << "[";
  for (size_t i = 0; i < results.size(); ++i) {
    const auto & result = results[i];
    if (i > 0) {
      out << ",";
    }
    out << "{";
    out << "\"tag_id\":" << result.tag_id << ",";
    out << "\"target_match\":" << (result.target_match ? "true" : "false") << ",";
    out << "\"family\":" << json_string(result.family) << ",";
    out << "\"hamming\":" << result.hamming << ",";
    out << "\"decision_margin\":" << result.decision_margin << ",";
    out << "\"pixel_xy\":" << json_point_or_null(result.detected, result.center) << ",";
    out << "\"world_xy_yaw\":" << json_world_yaw_or_null(result.detected, result.world, result.yaw_rad) << ",";
    out << "\"pnp_valid\":" << (result.pnp_valid ? "true" : "false") << ",";
    out << "\"pnp_camera_xyz\":" << json_point3_or_null(result.pnp_valid, result.camera_xyz) << ",";
    out << "\"pnp_camera_quat_xyzw\":" << json_quat_or_null(result.pnp_valid, result.camera_quat_xyzw) << ",";
    out << "\"pnp_camera_rpy_deg\":" << json_double3_or_null(result.pnp_valid, result.camera_rpy_deg) << ",";
    out << "\"pnp_reprojection_error_px\":"
        << (result.pnp_valid ? std::to_string(result.pnp_reprojection_error_px) : "null");
    out << "}";
  }
  out << "]";
  return out.str();
}

std::string fourcc_to_string(int value)
{
  std::string out(4, ' ');
  out[0] = static_cast<char>(value & 0xFF);
  out[1] = static_cast<char>((value >> 8) & 0xFF);
  out[2] = static_cast<char>((value >> 16) & 0xFF);
  out[3] = static_cast<char>((value >> 24) & 0xFF);
  while (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }
  return out;
}

std::string canonical_device_path(const std::string & device)
{
  try {
    const fs::path path(device);
    if (fs::exists(path)) {
      return fs::canonical(path).string();
    }
  } catch (const std::exception &) {
  }
  return device;
}

int video_device_index(const std::string & device)
{
  const std::string prefix = "/dev/video";
  if (device.rfind(prefix, 0) != 0 || device.size() <= prefix.size()) {
    return -1;
  }
  const std::string suffix = device.substr(prefix.size());
  if (!std::all_of(suffix.begin(), suffix.end(), [](unsigned char c) { return std::isdigit(c); })) {
    return -1;
  }
  try {
    return std::stoi(suffix);
  } catch (const std::exception &) {
    return -1;
  }
}

bool parse_bool(const YAML::Node & node)
{
  if (node.IsScalar()) {
    const auto text = node.as<std::string>();
    return text == "1" || text == "true" || text == "True" || text == "yes" || text == "on" ||
           text == "enabled";
  }
  return node.as<bool>();
}

fs::path resolve_path(const std::string & value)
{
  fs::path path(value);
  if (path.is_absolute()) {
    return path;
  }

  if (const char * repo_root = std::getenv("FINSSIM_REPO_ROOT")) {
    const fs::path root(repo_root);
    const std::vector<fs::path> candidates = {
      root / "ros2_ws" / "src" / "finsrov_perception_native" / path,
      root / "ros2_ws" / "src" / "finsrov_perception" / path,
    };
    for (const auto & candidate : candidates) {
      if (fs::exists(candidate)) {
        return candidate;
      }
    }
  }

  try {
    const auto share = fs::path(ament_index_cpp::get_package_share_directory("finsrov_perception_native"));
    const auto candidate = share / path;
    if (fs::exists(candidate)) {
      return candidate;
    }
  } catch (const std::exception &) {
  }

  try {
    const auto share = fs::path(ament_index_cpp::get_package_share_directory("finsrov_perception"));
    const auto candidate = share / path;
    if (fs::exists(candidate)) {
      return candidate;
    }
  } catch (const std::exception &) {
  }

  return path;
}

std::vector<std::string> normalize_family_names(std::vector<std::string> names, const std::string & fallback)
{
  if (names.empty()) {
    names.push_back(fallback);
  }
  std::vector<std::string> out;
  for (const auto & name : names) {
    if (name.empty()) {
      continue;
    }
    if (std::find(out.begin(), out.end(), name) == out.end()) {
      out.push_back(name);
    }
  }
  if (out.empty()) {
    out.push_back(fallback);
  }
  return out;
}

std::vector<int> normalize_target_ids(const std::vector<int64_t> & ids, int fallback)
{
  std::vector<int> out;
  if (ids.empty()) {
    out.push_back(fallback);
  }
  for (const auto id : ids) {
    const int normalized = static_cast<int>(id);
    if (std::find(out.begin(), out.end(), normalized) == out.end()) {
      out.push_back(normalized);
    }
  }
  if (out.empty()) {
    out.push_back(-1);
  }
  return out;
}

bool target_matches(const std::vector<int> & target_ids, int id)
{
  if (target_ids.empty()) {
    return true;
  }
  if (std::find(target_ids.begin(), target_ids.end(), -1) != target_ids.end()) {
    return true;
  }
  return std::find(target_ids.begin(), target_ids.end(), id) != target_ids.end();
}

cv::Mat load_homography(const fs::path & path)
{
  const YAML::Node data = YAML::LoadFile(path.string());
  if (data["pixel_to_world_homography"]) {
    const auto values = data["pixel_to_world_homography"].as<std::vector<double>>();
    if (values.size() != 9) {
      throw std::runtime_error("pixel_to_world_homography must contain 9 values");
    }
    return cv::Mat(3, 3, CV_64F, const_cast<double *>(values.data())).clone();
  }

  if (!data["image_points"] || !data["world_points"]) {
    throw std::runtime_error("homography yaml must contain pixel_to_world_homography or image_points/world_points");
  }
  std::vector<cv::Point2d> image_points;
  std::vector<cv::Point2d> world_points;
  for (const auto & node : data["image_points"]) {
    image_points.emplace_back(node[0].as<double>(), node[1].as<double>());
  }
  for (const auto & node : data["world_points"]) {
    world_points.emplace_back(node[0].as<double>(), node[1].as<double>());
  }
  if (image_points.size() < 4 || image_points.size() != world_points.size()) {
    throw std::runtime_error("invalid homography point pairs");
  }
  const cv::Mat h = cv::findHomography(image_points, world_points, 0);
  if (h.empty()) {
    throw std::runtime_error("failed to compute homography");
  }
  return h;
}

cv::Point2d pixel_to_world(const cv::Mat & h, const cv::Point2d & pixel)
{
  const cv::Mat p = (cv::Mat_<double>(3, 1) << pixel.x, pixel.y, 1.0);
  cv::Mat w = h * p;
  const double scale = w.at<double>(2, 0);
  if (std::abs(scale) < 1e-12) {
    throw std::runtime_error("homogeneous world scale is zero");
  }
  return {w.at<double>(0, 0) / scale, w.at<double>(1, 0) / scale};
}

cv::Mat load_matrix_node(const YAML::Node & node, int expected_rows, int expected_cols, const std::string & name)
{
  if (!node || !node["data"]) {
    throw std::runtime_error(name + " missing data");
  }
  const int rows = node["rows"] ? node["rows"].as<int>() : expected_rows;
  const int cols = node["cols"] ? node["cols"].as<int>() : expected_cols;
  const auto values = node["data"].as<std::vector<double>>();
  if (rows <= 0 || cols <= 0 || values.size() != static_cast<size_t>(rows * cols)) {
    throw std::runtime_error(name + " has invalid shape/data length");
  }
  return cv::Mat(rows, cols, CV_64F, const_cast<double *>(values.data())).clone();
}

CameraCalibration load_camera_calibration(const fs::path & path)
{
  const YAML::Node data = YAML::LoadFile(path.string());
  CameraCalibration calibration;
  calibration.camera_matrix = load_matrix_node(data["camera_matrix"], 3, 3, "camera_matrix");
  calibration.distortion_coefficients =
    load_matrix_node(data["distortion_coefficients"], 1, 5, "distortion_coefficients").reshape(1, 1);
  calibration.marker_length_m = data["marker_length_m"] ? data["marker_length_m"].as<double>() : 0.0;
  calibration.image_width = data["image_width"] ? data["image_width"].as<int>() : 0;
  calibration.image_height = data["image_height"] ? data["image_height"].as<int>() : 0;
  calibration.camera_name = data["camera_name"] ? data["camera_name"].as<std::string>() : path.stem().string();
  calibration.valid = true;
  return calibration;
}

std::array<double, 4> rotation_matrix_to_quaternion_xyzw(const cv::Mat & rotation)
{
  const double m00 = rotation.at<double>(0, 0);
  const double m01 = rotation.at<double>(0, 1);
  const double m02 = rotation.at<double>(0, 2);
  const double m10 = rotation.at<double>(1, 0);
  const double m11 = rotation.at<double>(1, 1);
  const double m12 = rotation.at<double>(1, 2);
  const double m20 = rotation.at<double>(2, 0);
  const double m21 = rotation.at<double>(2, 1);
  const double m22 = rotation.at<double>(2, 2);

  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
  double w = 1.0;
  const double trace = m00 + m11 + m22;
  if (trace > 0.0) {
    const double s = std::sqrt(trace + 1.0) * 2.0;
    w = 0.25 * s;
    x = (m21 - m12) / s;
    y = (m02 - m20) / s;
    z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const double s = std::sqrt(1.0 + m00 - m11 - m22) * 2.0;
    w = (m21 - m12) / s;
    x = 0.25 * s;
    y = (m01 + m10) / s;
    z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const double s = std::sqrt(1.0 + m11 - m00 - m22) * 2.0;
    w = (m02 - m20) / s;
    x = (m01 + m10) / s;
    y = 0.25 * s;
    z = (m12 + m21) / s;
  } else {
    const double s = std::sqrt(1.0 + m22 - m00 - m11) * 2.0;
    w = (m10 - m01) / s;
    x = (m02 + m20) / s;
    y = (m12 + m21) / s;
    z = 0.25 * s;
  }

  const double norm = std::sqrt(x * x + y * y + z * z + w * w);
  if (norm > 1e-12) {
    x /= norm;
    y /= norm;
    z /= norm;
    w /= norm;
  }
  return {x, y, z, w};
}

std::array<double, 3> rotation_matrix_to_rpy_rad(const cv::Mat & rotation)
{
  const double r00 = rotation.at<double>(0, 0);
  const double r10 = rotation.at<double>(1, 0);
  const double r20 = rotation.at<double>(2, 0);
  const double r21 = rotation.at<double>(2, 1);
  const double r22 = rotation.at<double>(2, 2);
  const double r01 = rotation.at<double>(0, 1);
  const double r11 = rotation.at<double>(1, 1);

  const double sy = std::sqrt(r00 * r00 + r10 * r10);
  const bool singular = sy < 1e-9;

  double roll = 0.0;
  double pitch = 0.0;
  double yaw = 0.0;
  if (!singular) {
    roll = std::atan2(r21, r22);
    pitch = std::atan2(-r20, sy);
    yaw = std::atan2(r10, r00);
  } else {
    roll = std::atan2(-r01, r11);
    pitch = std::atan2(-r20, sy);
    yaw = 0.0;
  }
  return {roll, pitch, yaw};
}

std::array<double, 3> radians_to_degrees(const std::array<double, 3> & values)
{
  constexpr double kRadToDeg = 180.0 / 3.14159265358979323846;
  return {values[0] * kRadToDeg, values[1] * kRadToDeg, values[2] * kRadToDeg};
}

double point_distance(const cv::Point2d & a, const cv::Point2d & b)
{
  const auto delta = a - b;
  return std::sqrt(delta.x * delta.x + delta.y * delta.y);
}

std::array<cv::Point2d, 4> order_corners_for_opencv_marker(const std::array<cv::Point2d, 4> & corners)
{
  // OpenCV marker pose uses top-left, top-right, bottom-right, bottom-left in image coordinates.
  std::array<cv::Point2d, 4> ordered{};
  std::vector<cv::Point2d> points(corners.begin(), corners.end());
  std::sort(points.begin(), points.end(), [](const cv::Point2d & a, const cv::Point2d & b) {
    return (a.x + a.y) < (b.x + b.y);
  });
  ordered[0] = points.front();
  ordered[2] = points.back();

  std::array<cv::Point2d, 2> middle = {points[1], points[2]};
  if ((middle[0].x - middle[0].y) > (middle[1].x - middle[1].y)) {
    ordered[1] = middle[0];
    ordered[3] = middle[1];
  } else {
    ordered[1] = middle[1];
    ordered[3] = middle[0];
  }
  return ordered;
}

double mean_square_edge_px(const std::array<cv::Point2d, 4> & corners)
{
  return 0.25 * (
    point_distance(corners[0], corners[1]) +
    point_distance(corners[1], corners[2]) +
    point_distance(corners[2], corners[3]) +
    point_distance(corners[3], corners[0]));
}

apriltag_family_t * create_family(const std::string & family)
{
  if (family == "tag16h5" || family == "DICT_APRILTAG_16H5") {
    return tag16h5_create();
  }
  if (family == "tag25h9" || family == "DICT_APRILTAG_25H9") {
    return tag25h9_create();
  }
  if (family == "tag36h10" || family == "DICT_APRILTAG_36H10") {
    return tag36h10_create();
  }
  if (family == "tag36h11" || family == "DICT_APRILTAG_36H11") {
    return tag36h11_create();
  }
  throw std::runtime_error("unsupported AprilTag family: " + family);
}

void destroy_family(const std::string & family, apriltag_family_t * tf)
{
  if (!tf) {
    return;
  }
  if (family == "tag16h5" || family == "DICT_APRILTAG_16H5") {
    tag16h5_destroy(tf);
  } else if (family == "tag25h9" || family == "DICT_APRILTAG_25H9") {
    tag25h9_destroy(tf);
  } else if (family == "tag36h10" || family == "DICT_APRILTAG_36H10") {
    tag36h10_destroy(tf);
  } else {
    tag36h11_destroy(tf);
  }
}
}  // namespace

class DirectAprilTagNode : public rclcpp::Node
{
public:
  DirectAprilTagNode()
  : Node("direct_apriltag_node")
  {
    settings_.device = declare_parameter<std::string>("device", settings_.device);
    settings_.width = declare_parameter<int>("width", settings_.width);
    settings_.height = declare_parameter<int>("height", settings_.height);
    settings_.fps = declare_parameter<double>("fps", settings_.fps);
    settings_.fourcc = declare_parameter<std::string>("fourcc", settings_.fourcc);
    settings_.enabled = declare_parameter<bool>("enabled", true);

    family_name_ = declare_parameter<std::string>("family", "tag36h11");
    const auto tag_family_name = declare_parameter<std::string>("tag_family", family_name_);
    const auto configured_families =
      declare_parameter<std::vector<std::string>>("tag_families", std::vector<std::string>{});
    family_names_ = normalize_family_names(configured_families, tag_family_name.empty() ? family_name_ : tag_family_name);

    target_tag_id_ = declare_parameter<int>("target_tag_id", -1);
    target_tag_ids_ = normalize_target_ids(
      declare_parameter<std::vector<int64_t>>("target_tag_ids", std::vector<int64_t>{}), target_tag_id_);
    max_hamming_ = declare_parameter<int>("max_hamming", 0);
    nthreads_ = declare_parameter<int>("nthreads", 4);
    quad_decimate_ = declare_parameter<double>("quad_decimate", 1.5);
    quad_sigma_ = declare_parameter<double>("quad_sigma", 0.0);
    refine_edges_ = declare_parameter<bool>("refine_edges", true);
    decode_sharpening_ = declare_parameter<double>("decode_sharpening", 0.25);

    frame_id_ = declare_parameter<std::string>("frame_id", "pool_world");
    covariance_xy_ = declare_parameter<double>("covariance_xy", 0.0025);
    homography_file_ = declare_parameter<std::string>("homography_file", "calibration/pool_homography.yaml");
    camera_calibration_file_ = declare_parameter<std::string>("camera_calibration_file", "");
    marker_length_m_ = declare_parameter<double>("marker_length_m", 0.0);
    publish_pnp_pose_ = declare_parameter<bool>("publish_pnp_pose", true);
    pnp_pose_topic_ = declare_parameter<std::string>("pnp_pose_topic", "/finsrov/vision/pose_3d_camera");
    pnp_array_topic_ =
      declare_parameter<std::string>("pnp_array_topic", "/finsrov/vision/tag_poses_3d_camera");
    pnp_frame_id_ = declare_parameter<std::string>("pnp_frame_id", "finsrov_camera");
    pnp_covariance_xyz_ = declare_parameter<double>("pnp_covariance_xyz", 0.0025);

    pose_topic_ = declare_parameter<std::string>("pose_topic", "/finsrov/vision/pose_xy");
    status_topic_ = declare_parameter<std::string>("status_topic", "/finsrov/vision/status");
    camera_status_topic_ = declare_parameter<std::string>("camera_status_topic", "/finsrov/camera/status");
    debug_image_topic_ = declare_parameter<std::string>("debug_image_topic", "/finsrov/camera/debug/compressed");

    debug_image_enabled_ = declare_parameter<bool>("debug_image_enabled", true);
    debug_image_rate_hz_ = declare_parameter<double>("debug_image_rate_hz", 5.0);
    debug_image_width_ = declare_parameter<int>("debug_image_width", 640);
    debug_jpeg_quality_ = declare_parameter<int>("debug_jpeg_quality", 80);
    status_rate_hz_ = declare_parameter<double>("status_rate_hz", 5.0);

    homography_path_ = resolve_path(homography_file_);
    homography_ = load_homography(homography_path_);
    if (!camera_calibration_file_.empty()) {
      camera_calibration_path_ = resolve_path(camera_calibration_file_);
      camera_calibration_ = load_camera_calibration(camera_calibration_path_);
      if (marker_length_m_ <= 0.0) {
        marker_length_m_ = camera_calibration_.marker_length_m;
      }
    }
    pnp_enabled_ = camera_calibration_.valid && marker_length_m_ > 0.0;
    if (!pnp_enabled_) {
      RCLCPP_WARN(
        get_logger(),
        "AprilTag PnP 3D pose disabled: camera_calibration_file=%s, marker_length_m=%.6f",
        camera_calibration_file_.empty() ? "<empty>" : camera_calibration_file_.c_str(), marker_length_m_);
    }

    detector_ = apriltag_detector_create();
    for (const auto & name : family_names_) {
      auto * family = create_family(name);
      tag_families_.push_back({name, family});
      apriltag_detector_add_family_bits(detector_, family, max_hamming_);
    }
    detector_->nthreads = std::max(1, nthreads_);
    detector_->quad_decimate = static_cast<float>(quad_decimate_);
    detector_->quad_sigma = static_cast<float>(quad_sigma_);
    detector_->refine_edges = refine_edges_;
    detector_->decode_sharpening = decode_sharpening_;

    pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(pose_topic_, 10);
    pnp_pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(pnp_pose_topic_, 10);
    pnp_array_pub_ = create_publisher<finsrov_msgs::msg::AprilTagDetection3DArray>(pnp_array_topic_, 10);
    status_pub_ = create_publisher<std_msgs::msg::String>(status_topic_, 10);
    camera_status_pub_ = create_publisher<std_msgs::msg::String>(camera_status_topic_, 10);
    debug_image_pub_ = create_publisher<sensor_msgs::msg::CompressedImage>(debug_image_topic_, 2);
    control_sub_ = create_subscription<std_msgs::msg::String>(
      "/finsrov/camera/control", 10,
      [this](const std_msgs::msg::String::SharedPtr msg) { handle_control(msg->data); });

    last_status_time_ = now();
    last_frame_time_ = now();
    last_debug_frame_time_ = now();

    running_.store(true);
    capture_thread_ = std::thread([this]() { capture_loop(); });
    detection_thread_ = std::thread([this]() { detection_loop(); });

    status_timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / std::max(status_rate_hz_, 0.1)),
      [this]() { publish_camera_status(); });
    debug_timer_ = create_wall_timer(
      std::chrono::duration<double>(1.0 / std::max(debug_image_rate_hz_, 0.1)),
      [this]() { publish_debug_image(); });

    RCLCPP_INFO(
      get_logger(),
      "direct_apriltag_node started: device=%s, size=%dx%d, fps=%.2f, family=%s, "
      "target_tag_ids=%s, nthreads=%d, quad_decimate=%.2f, pnp=%s, image_raw_pub=<disabled>, debug=%s",
      settings_.device.c_str(), settings_.width, settings_.height, settings_.fps,
      json_string_array(family_names_).c_str(), json_int_array(target_tag_ids_).c_str(), nthreads_,
      quad_decimate_, pnp_enabled_ ? pnp_pose_topic_.c_str() : "disabled",
      debug_image_enabled_ ? "compressed" : "disabled");
  }

  ~DirectAprilTagNode() override
  {
    running_.store(false);
    frame_cv_.notify_all();
    if (capture_thread_.joinable()) {
      capture_thread_.join();
    }
    if (detection_thread_.joinable()) {
      detection_thread_.join();
    }
    {
      std::lock_guard<std::mutex> lock(capture_mutex_);
      if (capture_.isOpened()) {
        capture_.release();
      }
    }
    if (detector_) {
      apriltag_detector_destroy(detector_);
      detector_ = nullptr;
    }
    for (auto & item : tag_families_) {
      destroy_family(item.name, item.family);
      item.family = nullptr;
    }
    tag_families_.clear();
  }

private:
  void capture_loop()
  {
    while (running_.load()) {
      Settings local_settings;
      bool reopen = false;
      {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        local_settings = settings_;
        reopen = reopen_requested_;
        reopen_requested_ = false;
      }

      if (!local_settings.enabled) {
        close_capture();
        std::this_thread::sleep_for(100ms);
        continue;
      }

      if (!capture_.isOpened() || reopen) {
        open_capture(local_settings);
      }

      cv::Mat frame;
      {
        std::lock_guard<std::mutex> lock(capture_mutex_);
        if (!capture_.isOpened()) {
          std::this_thread::sleep_for(100ms);
          continue;
        }
        if (!capture_.read(frame) || frame.empty()) {
          last_error_ = "camera read failed; will reopen";
          capture_.release();
          std::this_thread::sleep_for(50ms);
          continue;
        }
      }

      const auto frame_ptr = std::make_shared<cv::Mat>(std::move(frame));
      {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_frame_ = frame_ptr;
        latest_frame_seq_++;
        frame_count_++;
        last_frame_time_ = now();
        const cv::Scalar mean = cv::mean(*frame_ptr);
        last_frame_mean_ = (mean[0] + mean[1] + mean[2]) / 3.0;
        cv::Mat stats_gray;
        if (frame_ptr->channels() == 1) {
          stats_gray = *frame_ptr;
        } else {
          cv::cvtColor(*frame_ptr, stats_gray, cv::COLOR_BGR2GRAY);
        }
        double min_value = 0.0;
        double max_value = 0.0;
        cv::minMaxLoc(stats_gray, &min_value, &max_value);
        last_frame_min_ = min_value;
        last_frame_max_ = max_value;
        last_error_.clear();
      }
      frame_cv_.notify_one();
    }
  }

  void detection_loop()
  {
    uint64_t processed_seq = 0;
    while (running_.load()) {
      std::shared_ptr<cv::Mat> frame;
      uint64_t seq = 0;
      {
        std::unique_lock<std::mutex> lock(frame_mutex_);
        frame_cv_.wait(lock, [&]() { return !running_.load() || latest_frame_seq_ != processed_seq; });
        if (!running_.load()) {
          return;
        }
        frame = latest_frame_;
        seq = latest_frame_seq_;
      }
      if (!frame || frame->empty()) {
        continue;
      }
      processed_seq = seq;
      process_frame(frame);
    }
  }

  void process_frame(const std::shared_ptr<cv::Mat> & frame)
  {
    const auto start = now();
    cv::Mat gray;
    if (frame->channels() == 1) {
      gray = *frame;
    } else {
      cv::cvtColor(*frame, gray, cv::COLOR_BGR2GRAY);
    }
    if (!gray.isContinuous()) {
      gray = gray.clone();
    }

    image_u8_t * image = image_u8_create(static_cast<unsigned int>(gray.cols), static_cast<unsigned int>(gray.rows));
    if (!image) {
      last_error_ = "failed to allocate AprilTag grayscale image";
      return;
    }
    for (int y = 0; y < gray.rows; ++y) {
      std::memcpy(&image->buf[y * image->stride], gray.ptr<uint8_t>(y), static_cast<size_t>(gray.cols));
    }

    zarray_t * detections = apriltag_detector_detect(detector_, image);
    DetectionResult result;
    result.family = family_names_.empty() ? "none" : family_names_.front();
    std::vector<int> detected_ids;
    std::vector<DetectionResult> all_results;
    std::vector<DetectionResult> pnp_results;
    double best_margin = -1.0;
    const int count = zarray_size(detections);
    detected_ids.reserve(static_cast<size_t>(count));
    all_results.reserve(static_cast<size_t>(count));
    pnp_results.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
      apriltag_detection_t * det = nullptr;
      zarray_get(detections, i, &det);
      if (!det) {
        continue;
      }
      detected_ids.push_back(det->id);
      if (det->hamming > max_hamming_) {
        continue;
      }
      DetectionResult candidate;
      candidate.family = result.family;
      fill_detection_result(det, candidate);
      candidate.detected = true;
      candidate.target_match = target_matches(target_tag_ids_, det->id);
      all_results.push_back(candidate);
      if (candidate.target_match && candidate.pnp_valid) {
        pnp_results.push_back(candidate);
      }
      if (candidate.target_match && det->decision_margin > best_margin) {
        result = candidate;
        best_margin = det->decision_margin;
      }
    }

    result.detected_ids = detected_ids;
    if (result.detected) {
      result.detected = true;
      detection_count_++;
      publish_pose(result);
      publish_pnp_pose(result);
    } else {
      miss_count_++;
    }
    publish_pnp_array(pnp_results);
    publish_detection_status(result, all_results);
    update_debug_frame(*frame, all_results);
    apriltag_detections_destroy(detections);
    image_u8_destroy(image);

    const double dt = std::max(1e-9, (now() - start).seconds());
    detection_fps_ = 0.9 * detection_fps_ + 0.1 * (1.0 / dt);
  }

  void fill_detection_result(const apriltag_detection_t * det, DetectionResult & result)
  {
    result.tag_id = det->id;
    result.hamming = det->hamming;
    result.decision_margin = det->decision_margin;
    if (det->family && det->family->name) {
      result.family = det->family->name;
    }
    result.center = {det->c[0], det->c[1]};
    for (int i = 0; i < 4; ++i) {
      result.corners[static_cast<size_t>(i)] = {det->p[i][0], det->p[i][1]};
    }
    result.world = pixel_to_world(homography_, result.center);
    const auto edge = result.corners[1] - result.corners[0];
    result.yaw_rad = std::atan2(edge.y, edge.x);
    fill_pnp_result(result);
  }

  void fill_pnp_result(DetectionResult & result)
  {
    if (!pnp_enabled_) {
      return;
    }

    cv::Mat camera_matrix = camera_calibration_.camera_matrix.clone();
    if (
      camera_calibration_.image_width > 0 && camera_calibration_.image_height > 0 &&
      actual_width_ > 0 && actual_height_ > 0 &&
      (actual_width_ != camera_calibration_.image_width || actual_height_ != camera_calibration_.image_height))
    {
      const double sx = static_cast<double>(actual_width_) / static_cast<double>(camera_calibration_.image_width);
      const double sy = static_cast<double>(actual_height_) / static_cast<double>(camera_calibration_.image_height);
      camera_matrix.at<double>(0, 0) *= sx;
      camera_matrix.at<double>(0, 1) *= sx;
      camera_matrix.at<double>(0, 2) *= sx;
      camera_matrix.at<double>(1, 1) *= sy;
      camera_matrix.at<double>(1, 2) *= sy;
    }
    result.pnp_fx_used = camera_matrix.at<double>(0, 0);
    result.pnp_fy_used = camera_matrix.at<double>(1, 1);

    const double half = marker_length_m_ * 0.5;
    const std::vector<cv::Point3d> object_points = {
      {-half, half, 0.0},
      {half, half, 0.0},
      {half, -half, 0.0},
      {-half, -half, 0.0},
    };
    const auto ordered_corners = order_corners_for_opencv_marker(result.corners);
    std::vector<cv::Point2d> image_points;
    image_points.reserve(4);
    for (const auto & corner : ordered_corners) {
      image_points.push_back(corner);
    }
    result.pnp_mean_edge_px = mean_square_edge_px(ordered_corners);
    const double focal_avg = 0.5 * (result.pnp_fx_used + result.pnp_fy_used);
    if (result.pnp_mean_edge_px > 1e-9) {
      result.pnp_edge_z_estimate_m = focal_avg * marker_length_m_ / result.pnp_mean_edge_px;
    }

    cv::Mat rvec;
    cv::Mat tvec;
    bool ok = cv::solvePnP(
      object_points, image_points, camera_matrix,
      camera_calibration_.distortion_coefficients, rvec, tvec, false, cv::SOLVEPNP_IPPE_SQUARE);
    if (!ok) {
      ok = cv::solvePnP(
        object_points, image_points, camera_matrix,
        camera_calibration_.distortion_coefficients, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
    }
    if (!ok) {
      return;
    }

    result.camera_xyz = {
      tvec.at<double>(0, 0),
      tvec.at<double>(1, 0),
      tvec.at<double>(2, 0),
    };
    cv::Mat rotation;
    cv::Rodrigues(rvec, rotation);
    result.camera_quat_xyzw = rotation_matrix_to_quaternion_xyzw(rotation);
    result.camera_rpy_rad = rotation_matrix_to_rpy_rad(rotation);
    result.camera_rpy_deg = radians_to_degrees(result.camera_rpy_rad);

    std::vector<cv::Point2d> projected;
    cv::projectPoints(
      object_points, rvec, tvec, camera_matrix,
      camera_calibration_.distortion_coefficients, projected);
    double error_sum = 0.0;
    for (size_t i = 0; i < projected.size(); ++i) {
      const auto delta = projected[i] - image_points[i];
      error_sum += std::sqrt(delta.x * delta.x + delta.y * delta.y);
    }
    result.pnp_reprojection_error_px = projected.empty() ? 0.0 : error_sum / static_cast<double>(projected.size());
    result.pnp_valid = true;
  }

  void publish_pose(const DetectionResult & result)
  {
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp = get_clock()->now();
    msg.header.frame_id = frame_id_;
    msg.pose.pose.position.x = result.world.x;
    msg.pose.pose.position.y = result.world.y;
    msg.pose.pose.orientation.w = 1.0;
    msg.pose.covariance[0] = covariance_xy_;
    msg.pose.covariance[7] = covariance_xy_;
    msg.pose.covariance[14] = 1e6;
    msg.pose.covariance[21] = 1e6;
    msg.pose.covariance[28] = 1e6;
    msg.pose.covariance[35] = 1e6;
    pose_pub_->publish(msg);
  }

  void publish_pnp_pose(const DetectionResult & result)
  {
    if (!publish_pnp_pose_ || !result.pnp_valid) {
      return;
    }
    geometry_msgs::msg::PoseWithCovarianceStamped msg;
    msg.header.stamp = get_clock()->now();
    msg.header.frame_id = pnp_frame_id_;
    msg.pose.pose.position.x = result.camera_xyz.x;
    msg.pose.pose.position.y = result.camera_xyz.y;
    msg.pose.pose.position.z = result.camera_xyz.z;
    msg.pose.pose.orientation.x = result.camera_quat_xyzw[0];
    msg.pose.pose.orientation.y = result.camera_quat_xyzw[1];
    msg.pose.pose.orientation.z = result.camera_quat_xyzw[2];
    msg.pose.pose.orientation.w = result.camera_quat_xyzw[3];
    msg.pose.covariance[0] = pnp_covariance_xyz_;
    msg.pose.covariance[7] = pnp_covariance_xyz_;
    msg.pose.covariance[14] = pnp_covariance_xyz_;
    msg.pose.covariance[21] = 1e6;
    msg.pose.covariance[28] = 1e6;
    msg.pose.covariance[35] = 1e6;
    pnp_pose_pub_->publish(msg);
  }

  void publish_pnp_array(const std::vector<DetectionResult> & results)
  {
    if (!publish_pnp_pose_ || !pnp_enabled_) {
      return;
    }
    finsrov_msgs::msg::AprilTagDetection3DArray msg;
    msg.header.stamp = get_clock()->now();
    msg.header.frame_id = pnp_frame_id_;
    msg.detections.reserve(results.size());
    for (const auto & result : results) {
      if (!result.pnp_valid) {
        continue;
      }
      finsrov_msgs::msg::AprilTagDetection3D detection;
      detection.tag_id = result.tag_id;
      detection.pose.pose.position.x = result.camera_xyz.x;
      detection.pose.pose.position.y = result.camera_xyz.y;
      detection.pose.pose.position.z = result.camera_xyz.z;
      detection.pose.pose.orientation.x = result.camera_quat_xyzw[0];
      detection.pose.pose.orientation.y = result.camera_quat_xyzw[1];
      detection.pose.pose.orientation.z = result.camera_quat_xyzw[2];
      detection.pose.pose.orientation.w = result.camera_quat_xyzw[3];
      detection.pose.covariance[0] = pnp_covariance_xyz_;
      detection.pose.covariance[7] = pnp_covariance_xyz_;
      detection.pose.covariance[14] = pnp_covariance_xyz_;
      detection.pose.covariance[21] = 1e6;
      detection.pose.covariance[28] = 1e6;
      detection.pose.covariance[35] = 1e6;
      detection.decision_margin = static_cast<float>(result.decision_margin);
      detection.reprojection_error_px = static_cast<float>(result.pnp_reprojection_error_px);
      msg.detections.push_back(detection);
    }
    pnp_array_pub_->publish(msg);
  }

  void publish_detection_status(const DetectionResult & result, const std::vector<DetectionResult> & all_results)
  {
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "{";
    out << "\"detected\":" << (result.detected ? "true" : "false") << ",";
    out << "\"tag_id\":" << (result.detected ? std::to_string(result.tag_id) : "null") << ",";
    out << "\"detected_family\":" << json_string(result.family) << ",";
    out << "\"detected_ids\":" << json_int_array(result.detected_ids) << ",";
    out << "\"detections_detail\":" << json_detection_details(all_results) << ",";
    out << "\"target_tag_ids\":" << json_int_array(target_tag_ids_) << ",";
    out << "\"pixel_xy\":" << json_point_or_null(result.detected, result.center) << ",";
    out << "\"world_xy_yaw\":" << json_world_yaw_or_null(result.detected, result.world, result.yaw_rad) << ",";
    out << "\"pnp_valid\":" << (result.pnp_valid ? "true" : "false") << ",";
    out << "\"pnp_camera_xyz\":" << json_point3_or_null(result.pnp_valid, result.camera_xyz) << ",";
    out << "\"pnp_camera_quat_xyzw\":" << json_quat_or_null(result.pnp_valid, result.camera_quat_xyzw) << ",";
    out << "\"pnp_camera_rpy_rad\":" << json_double3_or_null(result.pnp_valid, result.camera_rpy_rad) << ",";
    out << "\"pnp_camera_rpy_deg\":" << json_double3_or_null(result.pnp_valid, result.camera_rpy_deg) << ",";
    out << "\"pnp_reprojection_error_px\":"
        << (result.pnp_valid ? std::to_string(result.pnp_reprojection_error_px) : "null") << ",";
    out << "\"pnp_mean_edge_px\":"
        << (result.pnp_mean_edge_px > 0.0 ? std::to_string(result.pnp_mean_edge_px) : "null") << ",";
    out << "\"pnp_edge_z_estimate_m\":"
        << (result.pnp_edge_z_estimate_m > 0.0 ? std::to_string(result.pnp_edge_z_estimate_m) : "null") << ",";
    out << "\"pnp_marker_length_m\":" << marker_length_m_ << ",";
    out << "\"pnp_fx\":" << (result.pnp_fx_used > 0.0 ? result.pnp_fx_used : 0.0) << ",";
    out << "\"pnp_fy\":" << (result.pnp_fy_used > 0.0 ? result.pnp_fy_used : 0.0) << ",";
    out << "\"pnp_calibration_size\":[" << camera_calibration_.image_width << "," << camera_calibration_.image_height
        << "],";
    out << "\"pnp_actual_size\":[" << actual_width_ << "," << actual_height_ << "],";
    out << "\"detections\":" << detection_count_.load() << ",";
    out << "\"misses\":" << miss_count_.load() << ",";
    out << "\"hamming\":" << (result.detected ? std::to_string(result.hamming) : "null") << ",";
    out << "\"decision_margin\":" << (result.detected ? std::to_string(result.decision_margin) : "null") << ",";
    out << "\"detection_fps\":" << detection_fps_ << ",";
    out << "\"image_raw_pub\":false";
    out << "}";
    std_msgs::msg::String msg;
    msg.data = out.str();
    status_pub_->publish(msg);
  }

  void update_debug_frame(const cv::Mat & frame, const std::vector<DetectionResult> & results)
  {
    if (!debug_image_enabled_ || debug_image_pub_->get_subscription_count() == 0) {
      return;
    }
    const auto current = now();
    if ((current - last_debug_frame_time_).seconds() < 1.0 / std::max(debug_image_rate_hz_, 0.1)) {
      return;
    }
    last_debug_frame_time_ = current;

    cv::Mat debug = frame.clone();
    for (const auto & result : results) {
      const cv::Scalar color = result.target_match ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 220, 255);
      for (int i = 0; i < 4; ++i) {
        const auto & p0 = result.corners[static_cast<size_t>(i)];
        const auto & p1 = result.corners[static_cast<size_t>((i + 1) % 4)];
        cv::line(debug, p0, p1, color, result.target_match ? 3 : 2);
      }
      cv::drawMarker(debug, result.center, color, cv::MARKER_CROSS, 32, result.target_match ? 3 : 2);
      std::ostringstream label;
      label << (result.target_match ? "target " : "id=") << result.tag_id << " err=" << std::fixed << std::setprecision(1)
            << result.pnp_reprojection_error_px;
      if (result.pnp_valid) {
        label << " z=" << std::setprecision(2) << result.camera_xyz.z;
      }
      cv::putText(debug, label.str(), result.center + cv::Point2d(12, -12), cv::FONT_HERSHEY_SIMPLEX, 0.7,
        color, 2);
    }
    {
      std::lock_guard<std::mutex> lock(debug_mutex_);
      latest_debug_frame_ = std::make_shared<cv::Mat>(std::move(debug));
    }
  }

  void publish_debug_image()
  {
    if (!debug_image_enabled_ || debug_image_pub_->get_subscription_count() == 0) {
      return;
    }
    std::shared_ptr<cv::Mat> debug;
    {
      std::lock_guard<std::mutex> lock(debug_mutex_);
      debug = latest_debug_frame_;
    }
    if (!debug || debug->empty()) {
      return;
    }

    cv::Mat output = *debug;
    if (debug_image_width_ > 0 && output.cols > debug_image_width_) {
      const double scale = static_cast<double>(debug_image_width_) / static_cast<double>(output.cols);
      cv::resize(output, output, cv::Size(debug_image_width_, static_cast<int>(output.rows * scale)));
    }
    std::vector<uchar> encoded;
    std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, std::clamp(debug_jpeg_quality_, 1, 100)};
    if (!cv::imencode(".jpg", output, encoded, params)) {
      return;
    }
    sensor_msgs::msg::CompressedImage msg;
    msg.header.stamp = get_clock()->now();
    msg.header.frame_id = "finsrov_camera_debug";
    msg.format = "jpeg";
    msg.data.assign(encoded.begin(), encoded.end());
    debug_image_pub_->publish(msg);
  }

  void publish_camera_status()
  {
    const auto current = now();
    const auto frames = frame_count_.load();
    const double elapsed = std::max(1e-9, (current - last_status_time_).seconds());
    const double capture_fps = static_cast<double>(frames - last_status_frame_count_) / elapsed;
    last_status_time_ = current;
    last_status_frame_count_ = frames;

    Settings local_settings;
    {
      std::lock_guard<std::mutex> lock(settings_mutex_);
      local_settings = settings_;
    }
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "{";
    out << "\"enabled\":" << (local_settings.enabled ? "true" : "false") << ",";
    bool opened = false;
    {
      std::lock_guard<std::mutex> lock(capture_mutex_);
      opened = capture_.isOpened();
    }
    out << "\"opened\":" << (opened ? "true" : "false") << ",";
    out << "\"device\":" << json_string(local_settings.device) << ",";
    out << "\"width\":" << local_settings.width << ",";
    out << "\"height\":" << local_settings.height << ",";
    out << "\"fps\":" << local_settings.fps << ",";
    out << "\"fourcc\":" << json_string(local_settings.fourcc) << ",";
    out << "\"actual_width\":" << actual_width_ << ",";
    out << "\"actual_height\":" << actual_height_ << ",";
    out << "\"actual_fps\":" << actual_fps_ << ",";
    out << "\"actual_fourcc\":" << json_string(actual_fourcc_) << ",";
    out << "\"frame_count\":" << frames << ",";
    out << "\"publish_fps\":" << capture_fps << ",";
    out << "\"detection_fps\":" << detection_fps_ << ",";
    out << "\"last_frame_mean\":" << last_frame_mean_ << ",";
    out << "\"last_frame_min\":" << last_frame_min_ << ",";
    out << "\"last_frame_max\":" << last_frame_max_ << ",";
    out << "\"last_error\":" << json_string(last_error_) << ",";
    out << "\"image_raw_pub\":false,";
    out << "\"debug_image_topic\":" << json_string(debug_image_topic_);
    out << "}";
    std_msgs::msg::String msg;
    msg.data = out.str();
    camera_status_pub_->publish(msg);
  }

  void open_capture(const Settings & settings)
  {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (capture_.isOpened()) {
      capture_.release();
    }
    const auto resolved_device = canonical_device_path(settings.device);
    const int device_index = video_device_index(resolved_device);
    if (device_index >= 0) {
      capture_.open(device_index, cv::CAP_V4L2);
    } else {
      capture_.open(resolved_device, cv::CAP_ANY);
    }
    if (!capture_.isOpened()) {
      last_error_ = "failed to open camera " + settings.device + " (resolved " + resolved_device + ")";
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s", last_error_.c_str());
      return;
    }
    if (settings.fourcc.size() >= 4) {
      capture_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc(
        settings.fourcc[0], settings.fourcc[1], settings.fourcc[2], settings.fourcc[3]));
    }
    capture_.set(cv::CAP_PROP_FRAME_WIDTH, settings.width);
    capture_.set(cv::CAP_PROP_FRAME_HEIGHT, settings.height);
    capture_.set(cv::CAP_PROP_FPS, settings.fps);
    actual_width_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_WIDTH));
    actual_height_ = static_cast<int>(capture_.get(cv::CAP_PROP_FRAME_HEIGHT));
    actual_fps_ = capture_.get(cv::CAP_PROP_FPS);
    actual_fourcc_ = fourcc_to_string(static_cast<int>(capture_.get(cv::CAP_PROP_FOURCC)));
    last_error_.clear();
    RCLCPP_INFO(
      get_logger(), "opened camera %s: actual=%dx%d fps=%.2f fourcc=%s",
      (settings.device + " -> " + resolved_device).c_str(), actual_width_, actual_height_, actual_fps_,
      actual_fourcc_.c_str());
  }

  void close_capture()
  {
    std::lock_guard<std::mutex> lock(capture_mutex_);
    if (capture_.isOpened()) {
      capture_.release();
    }
  }

  void handle_control(const std::string & data)
  {
    try {
      const YAML::Node command = YAML::Load(data);
      if (!command.IsMap()) {
        return;
      }
      {
        std::lock_guard<std::mutex> lock(settings_mutex_);
        if (command["device"]) {
          settings_.device = command["device"].as<std::string>();
        }
        if (command["width"]) {
          settings_.width = command["width"].as<int>();
        }
        if (command["height"]) {
          settings_.height = command["height"].as<int>();
        }
        if (command["fps"]) {
          settings_.fps = command["fps"].as<double>();
        }
        if (command["fourcc"]) {
          settings_.fourcc = command["fourcc"].as<std::string>();
        }
        if (command["enabled"]) {
          settings_.enabled = parse_bool(command["enabled"]);
        }
        reopen_requested_ = true;
      }
      RCLCPP_INFO(get_logger(), "camera control applied");
    } catch (const std::exception & exc) {
      last_error_ = std::string("invalid camera control JSON/YAML: ") + exc.what();
      RCLCPP_WARN(get_logger(), "%s", last_error_.c_str());
    }
  }

  rclcpp::Time now()
  {
    return get_clock()->now();
  }

  Settings settings_;
  std::mutex settings_mutex_;
  bool reopen_requested_{true};

  std::string family_name_;
  std::vector<std::string> family_names_;
  int target_tag_id_{-1};
  std::vector<int> target_tag_ids_{-1};
  int max_hamming_{0};
  int nthreads_{4};
  double quad_decimate_{1.5};
  double quad_sigma_{0.0};
  bool refine_edges_{true};
  double decode_sharpening_{0.25};

  std::string frame_id_;
  double covariance_xy_{0.0025};
  std::string homography_file_;
  fs::path homography_path_;
  cv::Mat homography_;
  std::string camera_calibration_file_;
  fs::path camera_calibration_path_;
  CameraCalibration camera_calibration_;
  double marker_length_m_{0.0};
  bool pnp_enabled_{false};
  bool publish_pnp_pose_{true};
  std::string pnp_pose_topic_;
  std::string pnp_array_topic_;
  std::string pnp_frame_id_;
  double pnp_covariance_xyz_{0.0025};

  std::string pose_topic_;
  std::string status_topic_;
  std::string camera_status_topic_;
  std::string debug_image_topic_;
  bool debug_image_enabled_{true};
  double debug_image_rate_hz_{5.0};
  int debug_image_width_{640};
  int debug_jpeg_quality_{80};
  double status_rate_hz_{5.0};

  std::vector<TagFamilyHandle> tag_families_;
  apriltag_detector_t * detector_{nullptr};

  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pnp_pose_pub_;
  rclcpp::Publisher<finsrov_msgs::msg::AprilTagDetection3DArray>::SharedPtr pnp_array_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr camera_status_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CompressedImage>::SharedPtr debug_image_pub_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr control_sub_;
  rclcpp::TimerBase::SharedPtr status_timer_;
  rclcpp::TimerBase::SharedPtr debug_timer_;

  std::atomic<bool> running_{false};
  std::thread capture_thread_;
  std::thread detection_thread_;
  cv::VideoCapture capture_;
  std::mutex capture_mutex_;

  std::mutex frame_mutex_;
  std::condition_variable frame_cv_;
  std::shared_ptr<cv::Mat> latest_frame_;
  uint64_t latest_frame_seq_{0};
  std::atomic<uint64_t> frame_count_{0};
  rclcpp::Time last_frame_time_;

  std::mutex debug_mutex_;
  std::shared_ptr<cv::Mat> latest_debug_frame_;
  rclcpp::Time last_debug_frame_time_;

  int actual_width_{0};
  int actual_height_{0};
  double actual_fps_{0.0};
  std::string actual_fourcc_;
  double last_frame_mean_{0.0};
  double last_frame_min_{0.0};
  double last_frame_max_{0.0};
  std::string last_error_;
  rclcpp::Time last_status_time_;
  uint64_t last_status_frame_count_{0};
  std::atomic<uint64_t> detection_count_{0};
  std::atomic<uint64_t> miss_count_{0};
  double detection_fps_{0.0};
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<DirectAprilTagNode>());
  } catch (const std::exception & exc) {
    std::cerr << "direct_apriltag_node failed: " << exc.what() << std::endl;
  }
  rclcpp::shutdown();
  return 0;
}
