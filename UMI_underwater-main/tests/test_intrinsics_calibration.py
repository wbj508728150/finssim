from pathlib import Path

import numpy as np

from affordance.tools.camera_calibration import build_umi_intrinsics_payload, run_calibrate_intrinsics


def test_build_umi_intrinsics_payload_schema():
    payload = build_umi_intrinsics_payload(
        camera_matrix=np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]]),
        dist_coeffs=np.array([0.1, -0.05, 0.0, 0.0, 0.0]),
        image_size=(640, 480),
        checkerboard_rows=6,
        checkerboard_cols=9,
        square_size=0.025,
        frames_scanned=400,
        frames_sampled=80,
        detections_used=52,
        rms_reprojection_error=0.43,
        mean_per_view_reprojection_error=0.37,
    )

    assert payload["image_size"] == [640, 480]
    assert "camera_matrix" in payload
    assert "dist_coeffs" in payload
    assert payload["calibration"]["checkerboard"]["rows"] == 6
    assert payload["calibration"]["frames"]["detections_used"] == 52


def test_calibrate_intrinsics_missing_video_fails_fast(tmp_path: Path):
    out = tmp_path / "calib.json"
    rc = run_calibrate_intrinsics(
        video_path=tmp_path / "missing_video.mov",
        checkerboard_rows=6,
        checkerboard_cols=9,
        square_size=0.025,
        frame_stride=5,
        max_frames=100,
        max_detections=50,
        min_detections=15,
        output_path=out,
        opencv_raw_output_path=None,
    )
    assert rc == 2
    assert not out.exists()
