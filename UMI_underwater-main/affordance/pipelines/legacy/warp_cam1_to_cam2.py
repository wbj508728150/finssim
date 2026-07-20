#!/usr/bin/env python3
"""
Warp Camera 1 frames into Camera 2's view by mapping rays through both camera models.

Coordinate conventions and extrinsics:
- Camera rays are built in Camera 2 normalized coordinates (x, y, 1) using
  cv2.undistortPoints with K2 and dist2.
- Extrinsics (R, t) are interpreted as transform from Camera 2 to Camera 1:
    X_cam1 = R * X_cam2 + t
  If you have cam1->cam2 extrinsics instead, pass --extrinsic_direction cam1_to_cam2
  and they will be inverted internally.
- mode="infinite" assumes a far scene; translation is ignored and only rotation is
  applied to rays.
- mode="plane_z" assumes a fronto-parallel plane at depth Z in Camera 2 coordinates;
  points are intersected at Z then transformed into Camera 1 to include translation.

Example (JSON intrinsics/distortion):
  python warp_cam1_to_cam2.py \
    --cam1_video_path cam1.mp4 --out_video_path cam1_in_cam2.mp4 \
    --target_size 1920,1080 \
    --K1 '[[fx1,0,cx1],[0,fy1,cy1],[0,0,1]]' --dist1 '[k1,k2,p1,p2,k3,k4,k5,k6,s1,s2,s3,s4,tx,ty]' \
    --K2 '[[fx2,0,cx2],[0,fy2,cy2],[0,0,1]]' --dist2 '[k1,k2,p1,p2,k3,k4,k5,k6,s1,s2,s3,s4,tx,ty]'

Example (NPZ):
  python warp_cam1_to_cam2.py \
    --cam1_video_path cam1.mp4 --out_video_path cam1_in_cam2.mp4 \
    --target_size [1920,1080] \
    --load_npz calib.npz
"""

import argparse
import json
import sys
from typing import Optional, Tuple

import cv2
import numpy as np


def parse_json_array(text: str, name: str) -> np.ndarray:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{name} must be valid JSON: {exc}") from exc
    return np.asarray(data, dtype=np.float64)


def parse_size(text: Optional[str], name: str) -> Optional[Tuple[int, int]]:
    if text is None:
        return None
    s = text.strip()
    if not s:
        return None
    if s.startswith("[") or s.startswith("("):
        data = json.loads(s)
        if len(data) != 2:
            raise ValueError(f"{name} must have 2 elements")
        return int(data[0]), int(data[1])
    if "x" in s or "X" in s:
        parts = s.lower().split("x")
        if len(parts) != 2:
            raise ValueError(f"{name} must be WxH")
        return int(parts[0]), int(parts[1])
    if "," in s:
        parts = s.split(",")
        if len(parts) != 2:
            raise ValueError(f"{name} must be W,H")
        return int(parts[0]), int(parts[1])
    raise ValueError(f"Unrecognized {name} format: {text}")


def ensure_matrix(arr: np.ndarray, shape: Tuple[int, int], name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {arr.shape}")
    return arr


def ensure_vector(arr: np.ndarray, length: int, name: str) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64).reshape(-1)
    if arr.size != length:
        raise ValueError(f"{name} must have length {length}, got {arr.size}")
    return arr


def normalize_dist(dist: np.ndarray) -> np.ndarray:
    dist = np.asarray(dist, dtype=np.float64).reshape(-1)
    if dist.size != 14:
        print(f"Warning: dist has length {dist.size}, expected 14 for rational model.")
    return dist.reshape(-1, 1)


def scale_intrinsics(K: np.ndarray, from_size: Tuple[int, int], to_size: Tuple[int, int]) -> np.ndarray:
    if from_size == to_size:
        return K.copy()
    sx = to_size[0] / float(from_size[0])
    sy = to_size[1] / float(from_size[1])
    K_scaled = K.copy()
    K_scaled[0, 0] *= sx
    K_scaled[0, 1] *= sx
    K_scaled[0, 2] *= sx
    K_scaled[1, 1] *= sy
    K_scaled[1, 2] *= sy
    return K_scaled


def invert_extrinsics(R: np.ndarray, t: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    R_inv = R.T
    t_inv = -R_inv @ t.reshape(3, 1)
    return R_inv, t_inv.reshape(3)


def resolve_extrinsics(
    R: Optional[np.ndarray],
    t: Optional[np.ndarray],
    direction: str,
) -> Tuple[np.ndarray, np.ndarray]:
    if R is None:
        R = np.eye(3, dtype=np.float64)
    if t is None:
        t = np.zeros(3, dtype=np.float64)
    R = ensure_matrix(R, (3, 3), "R")
    t = np.asarray(t, dtype=np.float64).reshape(3)
    if direction == "cam1_to_cam2":
        R, t = invert_extrinsics(R, t)
    return R, t


def build_remap(
    K1: np.ndarray,
    dist1: np.ndarray,
    K2: np.ndarray,
    dist2: np.ndarray,
    target_size: Tuple[int, int],
    R: Optional[np.ndarray] = None,
    t: Optional[np.ndarray] = None,
    mode: str = "infinite",
    plane_z: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    W2, H2 = target_size
    grid_u, grid_v = np.meshgrid(np.arange(W2), np.arange(H2))
    pts2 = np.stack([grid_u, grid_v], axis=-1).astype(np.float64).reshape(-1, 1, 2)

    undist = cv2.undistortPoints(pts2, K2, dist2)
    x = undist[:, 0, 0]
    y = undist[:, 0, 1]
    rays2 = np.stack([x, y, np.ones_like(x)], axis=1)

    R = np.eye(3, dtype=np.float64) if R is None else R
    t = np.zeros(3, dtype=np.float64) if t is None else t

    if mode == "infinite":
        rays1 = rays2 @ R.T
        obj_pts = rays1.reshape(-1, 1, 3)
    elif mode == "plane_z":
        if plane_z is None:
            raise ValueError("plane_z must be set when mode=plane_z")
        P2 = rays2 * float(plane_z)
        P1 = P2 @ R.T + t.reshape(1, 3)
        obj_pts = P1.reshape(-1, 1, 3)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K1, dist1)
    proj = proj.reshape(H2, W2, 2)
    map_x = proj[:, :, 0].astype(np.float32)
    map_y = proj[:, :, 1].astype(np.float32)
    return map_x, map_y


def load_from_json_calib(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load K and dist from a calibration_intrinsics.json file."""
    with open(path, 'r') as f:
        data = json.load(f)
    if "camera_matrix" not in data:
        raise ValueError(f"Missing 'camera_matrix' in {path}")
    if "dist_coeffs" not in data:
        raise ValueError(f"Missing 'dist_coeffs' in {path}")
    K = np.array(data["camera_matrix"], dtype=np.float64)
    dist = np.array(data["dist_coeffs"], dtype=np.float64).reshape(-1)
    return K, dist


def load_from_npz(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    with np.load(path, allow_pickle=False) as data:
        required = ["K1", "dist1", "K2", "dist2"]
        for key in required:
            if key not in data:
                raise ValueError(f"Missing {key} in {path}")
        K1 = data["K1"]
        dist1 = data["dist1"]
        K2 = data["K2"]
        dist2 = data["dist2"]
        R = data["R"] if "R" in data else None
        t = data["t"] if "t" in data else None
    return K1, dist1, K2, dist2, R, t


def load_from_yaml(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError(f"Failed to open YAML file: {path}")
    K1 = fs.getNode("K1").mat()
    dist1 = fs.getNode("dist1").mat()
    K2 = fs.getNode("K2").mat()
    dist2 = fs.getNode("dist2").mat()
    R = fs.getNode("R").mat()
    t = fs.getNode("t").mat()
    fs.release()
    if K1 is None or dist1 is None or K2 is None or dist2 is None:
        raise ValueError("YAML must contain K1, dist1, K2, dist2 nodes")
    return K1, dist1, K2, dist2, R, t


def format_array(arr: np.ndarray) -> str:
    return np.array2string(arr, precision=6, suppress_small=False)


def print_summary(
    K1: np.ndarray,
    dist1: np.ndarray,
    K2: np.ndarray,
    dist2: np.ndarray,
    target_size: Tuple[int, int],
    mode: str,
    plane_z: Optional[float],
    direction: str,
) -> None:
    print("Calibration summary:")
    print(f"  target_size (W,H): {target_size}")
    print(f"  mode: {mode}")
    if mode == "plane_z":
        print(f"  plane_z: {plane_z}")
    print(f"  extrinsic_direction: {direction}")
    print(f"  K1:\n{format_array(K1)}")
    print(f"  dist1:\n{format_array(dist1.reshape(-1))}")
    print(f"  K2:\n{format_array(K2)}")
    print(f"  dist2:\n{format_array(dist2.reshape(-1))}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Warp Camera 1 video into Camera 2 view.")
    parser.add_argument("--cam1_video_path", required=True, help="Path to input video from Camera 1.")
    parser.add_argument("--out_video_path", required=True, help="Path to output reprojected video.")
    parser.add_argument("--target_size", required=True, help="Target size W,H or WxH or [W,H].")

    parser.add_argument("--load_npz", help="Load K1, dist1, K2, dist2, optional R, t from .npz.")
    parser.add_argument("--load_yaml", help="Load K1, dist1, K2, dist2, optional R, t from YAML.")
    parser.add_argument("--cam1_json", help="Load K1, dist1 from calibration_intrinsics.json file.")
    parser.add_argument("--cam2_json", help="Load K2, dist2 from calibration_intrinsics.json file.")
    parser.add_argument("--K1", help="JSON 3x3 intrinsics for Camera 1.")
    parser.add_argument("--dist1", help="JSON 14-element distortion for Camera 1.")
    parser.add_argument("--K2", help="JSON 3x3 intrinsics for Camera 2.")
    parser.add_argument("--dist2", help="JSON 14-element distortion for Camera 2.")
    parser.add_argument("--R", help="JSON 3x3 rotation.")
    parser.add_argument("--t", help="JSON 3x1 translation.")
    parser.add_argument(
        "--extrinsic_direction",
        choices=["cam2_to_cam1", "cam1_to_cam2"],
        default="cam2_to_cam1",
        help="Direction of provided R,t. Default assumes cam2->cam1.",
    )

    parser.add_argument("--mode", choices=["infinite", "plane_z"], default="infinite")
    parser.add_argument("--plane_z", type=float, help="Plane depth Z for mode=plane_z (Camera 2 coords).")
    parser.add_argument("--calib_size1", help="Calibration size for K1 as W,H or WxH or [W,H].")
    parser.add_argument("--calib_size2", help="Calibration size for K2 as W,H or WxH or [W,H].")
    parser.add_argument("--preview", action="store_true", help="Show preview window; press q to quit.")
    parser.add_argument("--log_every", type=int, default=30, help="Print progress every N frames.")
    parser.add_argument("--max_frames", type=int, help="Optional limit on frames processed.")
    parser.add_argument("--fourcc", default="mp4v", help="FourCC codec for output video.")

    args = parser.parse_args()

    target_size = parse_size(args.target_size, "target_size")
    if target_size is None:
        raise ValueError("target_size is required")

    source_count = sum(bool(x) for x in [args.load_npz, args.load_yaml, args.cam1_json or args.cam2_json, args.K1 or args.dist1 or args.K2 or args.dist2])
    if source_count != 1:
        raise ValueError("Provide either --load_npz, --load_yaml, --cam1_json/--cam2_json, or all of --K1 --dist1 --K2 --dist2")

    if args.load_npz:
        K1, dist1, K2, dist2, R, t = load_from_npz(args.load_npz)
    elif args.load_yaml:
        K1, dist1, K2, dist2, R, t = load_from_yaml(args.load_yaml)
    elif args.cam1_json or args.cam2_json:
        if not (args.cam1_json and args.cam2_json):
            raise ValueError("Both --cam1_json and --cam2_json must be provided")
        K1, dist1 = load_from_json_calib(args.cam1_json)
        K2, dist2 = load_from_json_calib(args.cam2_json)
        R = None
        t = None
    else:
        if not (args.K1 and args.dist1 and args.K2 and args.dist2):
            raise ValueError("Missing K1/dist1/K2/dist2 JSON arguments")
        K1 = parse_json_array(args.K1, "K1")
        dist1 = parse_json_array(args.dist1, "dist1")
        K2 = parse_json_array(args.K2, "K2")
        dist2 = parse_json_array(args.dist2, "dist2")
        R = parse_json_array(args.R, "R") if args.R else None
        t = parse_json_array(args.t, "t") if args.t else None
    if args.R:
        R = parse_json_array(args.R, "R")
    if args.t:
        t = parse_json_array(args.t, "t")

    K1 = ensure_matrix(K1, (3, 3), "K1")
    K2 = ensure_matrix(K2, (3, 3), "K2")
    dist1 = normalize_dist(dist1)
    dist2 = normalize_dist(dist2)

    calib_size1 = parse_size(args.calib_size1, "calib_size1")
    calib_size2 = parse_size(args.calib_size2, "calib_size2")

    cap = cv2.VideoCapture(args.cam1_video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {args.cam1_video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps is None or fps <= 0:
        print("Warning: input FPS invalid; defaulting to 30.")
        fps = 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_size = (src_w, src_h)

    if calib_size1 is not None and calib_size1 != src_size:
        print(f"Warning: cam1 video size {src_size} != calib_size1 {calib_size1}. Scaling K1.")
        K1 = scale_intrinsics(K1, calib_size1, src_size)
    else:
        print(f"Camera 1 input size: {src_size}. If K1 was calibrated at a different size, scale it.")

    if calib_size2 is not None and calib_size2 != target_size:
        print(f"Warning: target_size {target_size} != calib_size2 {calib_size2}. Scaling K2.")
        K2 = scale_intrinsics(K2, calib_size2, target_size)

    R_use, t_use = resolve_extrinsics(R, t, args.extrinsic_direction)

    if args.mode == "plane_z" and args.plane_z is None:
        raise ValueError("plane_z must be provided for mode=plane_z")

    print_summary(K1, dist1, K2, dist2, target_size, args.mode, args.plane_z, args.extrinsic_direction)

    map_x, map_y = build_remap(
        K1=K1,
        dist1=dist1,
        K2=K2,
        dist2=dist2,
        target_size=target_size,
        R=R_use,
        t=t_use,
        mode=args.mode,
        plane_z=args.plane_z,
    )

    fourcc = cv2.VideoWriter_fourcc(*args.fourcc)
    writer = cv2.VideoWriter(args.out_video_path, fourcc, fps, target_size)
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open output video: {args.out_video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        warped = cv2.remap(
            frame,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        writer.write(warped)
        frame_idx += 1

        if args.preview:
            cv2.imshow("cam1_in_cam2", warped)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.log_every > 0 and frame_idx % args.log_every == 0:
            if total_frames > 0:
                print(f"Processed {frame_idx}/{total_frames} frames")
            else:
                print(f"Processed {frame_idx} frames")

        if args.max_frames and frame_idx >= args.max_frames:
            print("Reached max_frames limit.")
            break

    cap.release()
    writer.release()
    if args.preview:
        cv2.destroyAllWindows()
    print(f"Done. Wrote {frame_idx} frames to {args.out_video_path}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
