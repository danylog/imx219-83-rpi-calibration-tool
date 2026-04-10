#!/usr/bin/env python3
"""
calibrate_live.py — live stereo (or single-camera) calibration on the Pi.

Captures from both cameras in real time, detects a calibration board,
collects diverse frames, and runs calibration incrementally.
Stops automatically when the RMS reprojection error is acceptable.

Display modes:
  Default  — cv2.imshow  (needs a local display, HDMI or VNC)
  --web    — MJPEG stream at http://<pi-ip>:8080  (headless / SSH)

Usage — stereo (default):
    python calibrate_live.py
    python calibrate_live.py --pattern chessboard --board-w 9 --board-h 6 --square-size 25

Usage — single camera:
    python calibrate_live.py --single --cam 0

Usage — headless Pi over SSH:
    python calibrate_live.py --web 8080
    # then open http://<pi-ip>:8080 in a browser on your laptop

Keyboard shortcuts (when using cv2.imshow display):
    q / Esc  — quit without saving
    s        — force save now (even if RMS not yet acceptable)
    r        — reset all collected frames and start over

Output (saved to vio-v2/calibration/):
    cam0_calib.npz          always
    cam1_calib.npz          stereo only
    stereo_calib.npz        stereo only
    rectify_maps.npz        stereo only

Requirements:
    pip install picamera2   (Pi only; falls back to cv2.VideoCapture)
    pip install opencv-python numpy
"""
import argparse
import os
import sys
import threading
import time

import cv2
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_DIR = os.path.join(BASE_DIR, "calibration")

# ── thresholds ────────────────────────────────────────────────────────────────
RMS_PASS_INTRINSIC   = 0.5   # px — acceptable single-camera RMS
RMS_PASS_STEREO      = 0.8   # px — acceptable stereo RMS
EPIPOLAR_PASS        = 1.0   # px — max mean epipolar row error after rectification
MIN_FRAMES_BEFORE_CALIB = 40   # minimum diverse frames before first attempt
RECALIB_EVERY        = 5        # re-run calibration after every N new frames
STABLE_PASSES_NEEDED = 3        # consecutive passes before auto-saving

# Coverage grid — image is divided into GRID_COLS × GRID_ROWS cells.
# All cells must be touched by detected corners before calibration can pass.
GRID_COLS = 4
GRID_ROWS = 3

# Tilt variety — board must be seen at these many distinct tilt buckets
# (angle of board long-axis, quantised into N_TILT_BUCKETS bins of 180°).
N_TILT_BUCKETS = 6   # 0°, 30°, 60°, 90°, 120°, 150° — need all 6 covered


# ══════════════════════════════════════════════════════════════════════════════
# Camera capture backend  (picamera2 → cv2.VideoCapture fallback)
# ══════════════════════════════════════════════════════════════════════════════

class PiCamera2Backend:
    def __init__(self, cam_ids, width, height, fps):
        from picamera2 import Picamera2
        self.cams = []
        for cid in cam_ids:
            cam = Picamera2(cid)
            cfg = cam.create_preview_configuration(
                main={"size": (width, height), "format": "RGB888"},
                controls={"FrameDurationLimits": (int(1e6 // fps), int(1e6 // fps))},
            )
            cam.configure(cfg)
            cam.start()
            self.cams.append(cam)
        time.sleep(0.5)   # let AGC settle

    def read(self):
        frames = [cam.capture_array() for cam in self.cams]
        # picamera2 returns RGB; convert to BGR for OpenCV
        return [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames]

    def release(self):
        for cam in self.cams:
            cam.stop()


class CV2Backend:
    def __init__(self, cam_ids, width, height, fps):
        self.caps = []
        for cid in cam_ids:
            cap = cv2.VideoCapture(cid)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open camera {cid}")
            self.caps.append(cap)

    def read(self):
        frames = []
        for cap in self.caps:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Camera read failed")
            frames.append(frame)
        return frames

    def release(self):
        for cap in self.caps:
            cap.release()


def open_cameras(cam_ids, width, height, fps):
    try:
        backend = PiCamera2Backend(cam_ids, width, height, fps)
        print("Using picamera2 backend")
        return backend
    except Exception as e:
        print(f"picamera2 unavailable ({e}), falling back to cv2.VideoCapture")
        return CV2Backend(cam_ids, width, height, fps)


# ══════════════════════════════════════════════════════════════════════════════
# Board detection  (same logic as calibrate_from_video.py)
# ══════════════════════════════════════════════════════════════════════════════

def make_board(pattern, board_w, board_h, square_size_mm, marker_size_mm):
    sq = square_size_mm / 1000.0
    mk = marker_size_mm / 1000.0

    if pattern == "chessboard":
        pattern_size = (board_w, board_h)
        obj_pts = np.zeros((board_w * board_h, 3), np.float32)
        obj_pts[:, :2] = np.indices((board_w, board_h)).T.reshape(-1, 2) * sq

        def detect(gray):
            found, corners = cv2.findChessboardCorners(gray, pattern_size)
            if not found:
                return None, None
            term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01)
            cv2.cornerSubPix(gray, corners, (7, 7), (-1, -1), term)
            return obj_pts.astype(np.float32), corners.reshape(-1, 2).astype(np.float32)

        def draw(img, corners, detected):
            vis = img.copy()
            cv2.drawChessboardCorners(vis, pattern_size,
                                      corners.reshape(-1, 1, 2) if corners is not None else None,
                                      detected)
            return vis

    elif pattern == "charuco":
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        board = cv2.aruco.CharucoBoard((board_w, board_h), sq, mk, aruco_dict)
        detector = cv2.aruco.CharucoDetector(board)

        def detect(gray):
            corners, ids, _, _ = detector.detectBoard(gray)
            if corners is None or len(corners) < 6:
                return None, None
            obj_pts2, img_pts = board.matchImagePoints(corners, ids)
            if obj_pts2 is None or len(obj_pts2) < 6:
                return None, None
            return obj_pts2.astype(np.float32), img_pts.reshape(-1, 2).astype(np.float32)

        def draw(img, corners, detected):
            vis = img.copy()
            if detected and corners is not None:
                cv2.aruco.drawDetectedCornersCharuco(
                    vis, corners.reshape(-1, 1, 2).astype(np.float32)
                )
            return vis

    else:
        raise ValueError(f"Unknown pattern: {pattern}")

    return detect, draw


# ══════════════════════════════════════════════════════════════════════════════
# Coverage and tilt tracking
# ══════════════════════════════════════════════════════════════════════════════

class CoverageGrid:
    """Tracks which image regions have been covered by board corners."""

    def __init__(self, img_w, img_h):
        self.img_w = img_w
        self.img_h = img_h
        self.covered = np.zeros((GRID_ROWS, GRID_COLS), bool)

    def update(self, corners):
        for x, y in corners.reshape(-1, 2):
            c = min(int(x / self.img_w * GRID_COLS), GRID_COLS - 1)
            r = min(int(y / self.img_h * GRID_ROWS), GRID_ROWS - 1)
            self.covered[r, c] = True

    @property
    def fill_ratio(self):
        return float(self.covered.sum()) / self.covered.size

    @property
    def all_covered(self):
        return bool(self.covered.all())

    def draw(self, img):
        """Overlay a semi-transparent coverage grid on img (in place)."""
        h, w = img.shape[:2]
        cw = w // GRID_COLS
        ch = h // GRID_ROWS
        overlay = img.copy()
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                color = (0, 140, 0) if self.covered[r, c] else (0, 0, 160)
                cv2.rectangle(overlay, (c*cw, r*ch), (c*cw+cw, r*ch+ch), color, -1)
        cv2.addWeighted(overlay, 0.22, img, 0.78, 0, img)
        for c in range(1, GRID_COLS):
            cv2.line(img, (c*cw, 0), (c*cw, h), (80, 80, 80), 1)
        for r in range(1, GRID_ROWS):
            cv2.line(img, (0, r*ch), (w, r*ch), (80, 80, 80), 1)


def board_tilt_bucket(corners):
    """
    Return which tilt bucket (0..N_TILT_BUCKETS-1) the board is in.
    Uses PCA on the corner cloud: the angle of the first principal component
    gives the board's long-axis orientation in [0°, 180°).
    """
    pts = corners.reshape(-1, 2).astype(np.float32)
    mean = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - mean)
    angle_deg = float(np.degrees(np.arctan2(vt[0, 1], vt[0, 0]))) % 180.0
    bucket = int(angle_deg / 180.0 * N_TILT_BUCKETS) % N_TILT_BUCKETS
    return bucket


def is_diverse_enough(new_corners, collected, min_dist=20.0):
    if not collected:
        return True
    new_mean = new_corners.mean(axis=0)
    for prev in collected:
        if float(np.linalg.norm(new_mean - prev.mean(axis=0))) < min_dist:
            if len(new_corners) == len(prev):
                rms = float(np.sqrt(np.mean(np.sum((new_corners - prev)**2, axis=1))))
                if rms < min_dist:
                    return False
            else:
                return False
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Calibration state
# ══════════════════════════════════════════════════════════════════════════════

class CalibState:
    def __init__(self, stereo, img_size,
                 rms_thresh_intrinsic=RMS_PASS_INTRINSIC,
                 rms_thresh_stereo=RMS_PASS_STEREO):
        self.stereo   = stereo
        self.img_size = img_size
        self.rms_thresh_intrinsic = rms_thresh_intrinsic
        self.rms_thresh_stereo    = rms_thresh_stereo

        self.obj_pts  = []       # shared object points
        self.img_pts0 = []       # cam0 image points
        self.img_pts1 = []       # cam1 image points (stereo only)
        self.corners0_collected = []   # for diversity check
        self.corners1_collected = []

        # Coverage and tilt tracking
        self.coverage = CoverageGrid(img_size[0], img_size[1])
        self.tilt_buckets_seen: set = set()  # which tilt buckets have been collected

        # Results
        self.K0 = self.D0 = None
        self.K1 = self.D1 = None
        self.R  = self.T  = None
        self.R0 = self.R1 = self.P0 = self.P1 = self.Q = None
        self.map0x = self.map0y = self.map1x = self.map1y = None

        self.rms0         = float("inf")
        self.rms1         = float("inf")
        self.rms_stereo   = float("inf")
        self.epipolar_mean = float("inf")

        self.stable_count = 0    # consecutive calibrations that passed
        self.saved        = False
        self.status_msg   = "Collecting frames..."
        self.last_calib_n = 0    # frame count at last calibration

    # ── frame ingestion ───────────────────────────────────────────────────────

    def try_add(self, obj_pts, corners0, corners1=None):
        """
        Add frame pair if diverse enough in BOTH cameras (stereo) or just cam0.
        Returns True if the frame was accepted.
        """
        if not is_diverse_enough(corners0, self.corners0_collected):
            return False
        if self.stereo and corners1 is not None:
            if not is_diverse_enough(corners1, self.corners1_collected):
                return False

        self.obj_pts.append(obj_pts)
        self.img_pts0.append(corners0)
        self.corners0_collected.append(corners0.copy())
        if self.stereo and corners1 is not None:
            self.img_pts1.append(corners1)
            self.corners1_collected.append(corners1.copy())

        self.coverage.update(corners0)
        self.tilt_buckets_seen.add(board_tilt_bucket(corners0))
        return True

    @property
    def n(self):
        return len(self.obj_pts)

    def apply_result(self, result):
        """Apply a CalibResult produced by CalibWorker (called from main thread)."""
        self.rms0          = result.rms0
        self.K0            = result.K0
        self.D0            = result.D0
        self.rms1          = result.rms1
        self.K1            = result.K1
        self.D1            = result.D1
        self.rms_stereo    = result.rms_stereo
        self.R             = result.R
        self.T             = result.T
        self.R0            = result.R0
        self.R1            = result.R1
        self.P0            = result.P0
        self.P1            = result.P1
        self.Q             = result.Q
        self.map0x         = result.map0x
        self.map0y         = result.map0y
        self.map1x         = result.map1x
        self.map1y         = result.map1y
        self.epipolar_mean = result.epipolar_mean
        self._update_stable()

    def _update_stable(self):
        coverage_ok = self.coverage.all_covered
        tilt_ok     = len(self.tilt_buckets_seen) >= N_TILT_BUCKETS

        if self.stereo:
            passing = (self.rms_stereo  < self.rms_thresh_stereo and
                       self.rms0        < self.rms_thresh_intrinsic and
                       self.epipolar_mean < EPIPOLAR_PASS and
                       coverage_ok and tilt_ok)
        else:
            passing = (self.rms0 < self.rms_thresh_intrinsic and
                       coverage_ok and tilt_ok)

        if passing:
            self.stable_count += 1
        else:
            self.stable_count = 0

    def is_acceptable(self):
        return self.stable_count >= STABLE_PASSES_NEEDED

    # ── saving ────────────────────────────────────────────────────────────────

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)

        def _save(path, **kw):
            np.savez(path, **kw)
            print(f"  Saved → {path}")

        _save(os.path.join(out_dir, "cam0_calib.npz"),
              camera_matrix=self.K0, dist_coeffs=self.D0, dist_coefs=self.D0,
              rms=self.rms0, image_size=self.img_size)

        if self.stereo and self.K1 is not None:
            _save(os.path.join(out_dir, "cam1_calib.npz"),
                  camera_matrix=self.K1, dist_coeffs=self.D1, dist_coefs=self.D1,
                  rms=self.rms1, image_size=self.img_size)
            _save(os.path.join(out_dir, "stereo_calib.npz"),
                  K0=self.K0, D0=self.D0, K1=self.K1, D1=self.D1,
                  R=self.R, T=self.T,
                  R0=self.R0, R1=self.R1, P0=self.P0, P1=self.P1, Q=self.Q,
                  rms=self.rms_stereo)
            _save(os.path.join(out_dir, "rectify_maps.npz"),
                  map0x=self.map0x, map0y=self.map0y,
                  map1x=self.map1x, map1y=self.map1y)

        self.saved = True
        print(f"\nCalibration saved to {out_dir}")
        if self.stereo:
            print(f"  cam0 RMS     : {self.rms0:.4f} px")
            print(f"  cam1 RMS     : {self.rms1:.4f} px")
            print(f"  stereo RMS   : {self.rms_stereo:.4f} px")
            print(f"  epipolar |Δy|: {self.epipolar_mean:.3f} px")
            print(f"  baseline     : {np.linalg.norm(self.T)*1000:.1f} mm")
        else:
            print(f"  cam0 RMS: {self.rms0:.4f} px")


# ══════════════════════════════════════════════════════════════════════════════
# Background calibration worker
# ══════════════════════════════════════════════════════════════════════════════

class _CalibResult:
    """Plain data container for results coming back from the worker thread."""
    def __init__(self):
        self.rms0 = self.rms1 = self.rms_stereo = float("inf")
        self.K0 = self.D0 = self.K1 = self.D1 = None
        self.R  = self.T  = None
        self.R0 = self.R1 = self.P0 = self.P1 = self.Q = None
        self.map0x = self.map0y = self.map1x = self.map1y = None
        self.epipolar_mean = float("inf")


class CalibWorker:
    """
    Runs cv2.calibrateCamera / cv2.stereoCalibrate in a daemon thread so the
    capture loop never blocks.  Call trigger() to start a new run; poll done
    to check completion; consume result with take_result().
    """

    def __init__(self):
        self._thread   = None
        self._result   = None   # set by worker thread when finished
        self._lock     = threading.Lock()

    @property
    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def trigger(self, state):
        """
        Snapshot the current frame data from state and kick off calibration.
        Does nothing if a calibration is already running.
        """
        if self.busy:
            return

        # Snapshot — deep-copy so the main thread can keep adding frames
        obj_pts  = [p.copy() for p in state.obj_pts]
        img_pts0 = [p.copy() for p in state.img_pts0]
        img_pts1 = [p.copy() for p in state.img_pts1] if state.stereo else []
        stereo   = state.stereo
        img_size = state.img_size

        state.last_calib_n = state.n   # record snapshot size

        def _run():
            r = _CalibResult()
            CRIT = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-5)

            try:
                r.rms0, r.K0, r.D0, _, _ = cv2.calibrateCamera(
                    obj_pts, img_pts0, img_size, None, None,
                    criteria=CRIT,
                )
            except cv2.error:
                with self._lock:
                    self._result = r
                return

            if stereo and len(img_pts1) == len(obj_pts):
                try:
                    r.rms1, r.K1, r.D1, _, _ = cv2.calibrateCamera(
                        obj_pts, img_pts1, img_size, None, None,
                        criteria=CRIT,
                    )
                    r.rms_stereo, K0s, D0s, K1s, D1s, R, T, _, _ = cv2.stereoCalibrate(
                        obj_pts, img_pts0, img_pts1,
                        r.K0, r.D0, r.K1, r.D1,
                        img_size,
                        flags=cv2.CALIB_FIX_INTRINSIC,
                        criteria=CRIT,
                    )
                    r.K0, r.D0, r.K1, r.D1 = K0s, D0s, K1s, D1s
                    r.R, r.T = R, T
                    r.R0, r.R1, r.P0, r.P1, r.Q, _, _ = cv2.stereoRectify(
                        K0s, D0s, K1s, D1s, img_size, R, T,
                        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0,
                    )
                    r.map0x, r.map0y = cv2.initUndistortRectifyMap(
                        K0s, D0s, r.R0, r.P0, img_size, cv2.CV_32FC1)
                    r.map1x, r.map1y = cv2.initUndistortRectifyMap(
                        K1s, D1s, r.R1, r.P1, img_size, cv2.CV_32FC1)

                    res = []
                    for p0, p1 in zip(img_pts0, img_pts1):
                        u0 = cv2.undistortPoints(p0.reshape(-1,1,2), K0s, D0s, R=r.R0, P=r.P0)
                        u1 = cv2.undistortPoints(p1.reshape(-1,1,2), K1s, D1s, R=r.R1, P=r.P1)
                        res.extend(np.abs(u0[:,0,1] - u1[:,0,1]).tolist())
                    r.epipolar_mean = float(np.mean(res)) if res else float("inf")

                except cv2.error:
                    pass

            with self._lock:
                self._result = r

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def take_result(self):
        """Return the finished CalibResult and clear it, or None if not ready."""
        with self._lock:
            r = self._result
            self._result = None
        return r


# ══════════════════════════════════════════════════════════════════════════════
# Overlay rendering
# ══════════════════════════════════════════════════════════════════════════════

# Colours (BGR)
C_GREEN  = (0, 220, 0)
C_YELLOW = (0, 200, 220)
C_RED    = (0, 60, 220)
C_BLUE   = (220, 100, 0)
C_WHITE  = (255, 255, 255)
C_BLACK  = (0, 0, 0)
C_DARK   = (30, 30, 30)


def _bar(img, y, h, color, alpha=0.6):
    """Draw a semi-transparent horizontal band."""
    roi = img[y:y+h, :]
    overlay = roi.copy()
    overlay[:] = color
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def _text(img, txt, x, y, scale=0.55, color=C_WHITE, thickness=1, shadow=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    if shadow:
        cv2.putText(img, txt, (x+1, y+1), font, scale, C_BLACK, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, txt, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def _rms_color(rms, threshold):
    if rms == float("inf"):
        return C_YELLOW
    return C_GREEN if rms < threshold else C_RED


def draw_overlay(frames, state, detect_results, stereo, countdown=None, calibrating=False):
    """
    Compose the combined display frame with status overlay.

    frames:         list of BGR images [cam0] or [cam0, cam1]
    state:          CalibState
    detect_results: list of (obj_pts, corners) per camera — None if not detected
    countdown:      int seconds remaining before auto-save, or None
    Returns: single BGR image
    """
    annotated = []
    for i, (frame, result) in enumerate(zip(frames, detect_results)):
        vis = frame.copy()
        detected = result is not None
        corners  = result[1] if detected else None
        label    = f"cam{i}"

        # Coverage grid overlay on cam0 only
        if i == 0:
            state.coverage.draw(vis)

        # Detection indicator border
        border_color = C_GREEN if detected else C_RED
        cv2.rectangle(vis, (0, 0), (vis.shape[1]-1, vis.shape[0]-1), border_color, 3)

        # Draw detected corners
        if detected and corners is not None:
            for pt in corners.reshape(-1, 2).astype(int):
                cv2.circle(vis, tuple(pt), 3, C_GREEN, -1)

        # Camera label
        _text(vis, label, 8, 22, scale=0.6, color=C_WHITE, thickness=2)

        annotated.append(vis)

    combined = np.hstack(annotated)
    H, W = combined.shape[:2]
    bar_h = 70

    coverage_ok = state.coverage.all_covered
    tilt_ok     = len(state.tilt_buckets_seen) >= N_TILT_BUCKETS

    # ── bottom status bar ─────────────────────────────────────────────────────
    if state.is_acceptable() or countdown is not None:
        bar_color = (0, 80, 0)
    elif state.n >= MIN_FRAMES_BEFORE_CALIB and state.rms0 < float("inf"):
        bar_color = (0, 60, 100)
    else:
        bar_color = C_DARK

    _bar(combined, H - bar_h, bar_h, bar_color, alpha=0.75)

    # ── row 1: frame count + RMS ───────────────────────────────────────────────
    _text(combined, f"Frames: {state.n}/{MIN_FRAMES_BEFORE_CALIB}", 10, H - bar_h + 18,
          scale=0.55, color=C_WHITE, thickness=1)

    if state.rms0 < float("inf"):
        c0 = _rms_color(state.rms0, state.rms_thresh_intrinsic)
        _text(combined, f"cam0 RMS:{state.rms0:.3f}px", 160, H - bar_h + 18,
              scale=0.55, color=c0, thickness=1)

    if stereo and state.rms_stereo < float("inf"):
        cs = _rms_color(state.rms_stereo, state.rms_thresh_stereo)
        _text(combined, f"stereo RMS:{state.rms_stereo:.3f}px", 340, H - bar_h + 18,
              scale=0.55, color=cs, thickness=1)
        epi_color = C_GREEN if state.epipolar_mean < EPIPOLAR_PASS else C_RED
        _text(combined, f"epi:|Δy|={state.epipolar_mean:.2f}px", 530, H - bar_h + 18,
              scale=0.55, color=epi_color, thickness=1)

    # ── row 2: coverage + tilt indicators ─────────────────────────────────────
    cov_pct  = int(state.coverage.fill_ratio * 100)
    cov_col  = C_GREEN if coverage_ok else C_YELLOW
    tilt_col = C_GREEN if tilt_ok else C_YELLOW
    tilt_n   = len(state.tilt_buckets_seen)
    _text(combined, f"Coverage:{cov_pct}%", 10, H - bar_h + 38,
          scale=0.55, color=cov_col, thickness=1)
    _text(combined, f"Tilts:{tilt_n}/{N_TILT_BUCKETS}", 160, H - bar_h + 38,
          scale=0.55, color=tilt_col, thickness=1)

    # ── row 3: guidance / countdown ───────────────────────────────────────────
    if countdown is not None:
        _text(combined, f"PASS!  Saving in {countdown}s...  (s=save now)",
              W // 2 - 200, H - bar_h + 58, scale=0.65, color=C_GREEN, thickness=2)
    elif state.is_acceptable():
        _text(combined, "PASS — press s to save",
              W // 2 - 140, H - bar_h + 58, scale=0.65, color=C_GREEN, thickness=2)
    elif calibrating:
        _text(combined, "Calibrating...",
              W // 2 - 80, H - bar_h + 58, scale=0.65, color=C_YELLOW, thickness=2)
    elif state.n < MIN_FRAMES_BEFORE_CALIB:
        need = MIN_FRAMES_BEFORE_CALIB - state.n
        _text(combined, f"Need {need} more frames",
              10, H - bar_h + 58, scale=0.55, color=C_YELLOW, thickness=1)
    else:
        # Tell user specifically what's still blocking acceptance
        hints = []
        if not coverage_ok:
            hints.append("cover dark grid cells")
        if not tilt_ok:
            hints.append(f"rotate board more ({N_TILT_BUCKETS - tilt_n} tilt angles missing)")
        if stereo and state.epipolar_mean >= EPIPOLAR_PASS:
            hints.append(f"epi error too high ({state.epipolar_mean:.1f}px > {EPIPOLAR_PASS}px)")
        if state.rms0 >= state.rms_thresh_intrinsic:
            hints.append(f"cam0 RMS too high")
        if stereo and state.rms_stereo >= state.rms_thresh_stereo:
            hints.append(f"stereo RMS too high")
        msg = "  |  ".join(hints) if hints else "Keep collecting..."
        _text(combined, msg, 10, H - bar_h + 58, scale=0.5, color=C_YELLOW, thickness=1)

    # ── top info bar ──────────────────────────────────────────────────────────
    _bar(combined, 0, 28, C_DARK, alpha=0.7)
    hint = "q=quit  s=save  r=reset  |  cam0: coverage grid (green=covered)"
    _text(combined, hint, W - 500, 18, scale=0.45, color=C_WHITE, thickness=1)
    mode = "STEREO" if stereo else "SINGLE"
    _text(combined, f"LIVE CALIBRATION  [{mode}]", 8, 18, scale=0.55, color=C_BLUE, thickness=2)

    return combined


# ══════════════════════════════════════════════════════════════════════════════
# MJPEG web server (headless mode)
# ══════════════════════════════════════════════════════════════════════════════

_web_frame      = None
_web_frame_lock = threading.Lock()


def _start_mjpeg_server(port):
    from http.server import HTTPServer, BaseHTTPRequestHandler

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass  # suppress per-request logs

        def do_GET(self):
            if self.path == "/":
                self.send_response(200)
                self.send_header("Content-type", "text/html")
                self.end_headers()
                self.wfile.write(
                    b"<html><body style='background:#000;margin:0'>"
                    b"<img src='/stream' style='width:100%'></body></html>"
                )
            elif self.path == "/stream":
                self.send_response(200)
                self.send_header("Content-type",
                                  "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while True:
                        with _web_frame_lock:
                            f = _web_frame
                        if f is None:
                            time.sleep(0.033)
                            continue
                        _, jpeg = cv2.imencode(".jpg", f,
                                               [cv2.IMWRITE_JPEG_QUALITY, 75])
                        data = jpeg.tobytes()
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                            + data + b"\r\n"
                        )
                except (BrokenPipeError, ConnectionResetError):
                    pass

    server = HTTPServer(("0.0.0.0", port), Handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    print(f"MJPEG stream → http://0.0.0.0:{port}  (open in browser)")
    return server


# ══════════════════════════════════════════════════════════════════════════════
# Main loop
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--single", action="store_true",
                    help="Single-camera mode (intrinsics only)")
    ap.add_argument("--cam", type=int, default=0,
                    help="Camera index for single-camera mode [default: 0]")
    ap.add_argument("--pattern", choices=["chessboard", "charuco"], default="chessboard")
    ap.add_argument("--board-w",     type=int,   default=9)
    ap.add_argument("--board-h",     type=int,   default=6)
    ap.add_argument("--square-size", type=float, default=20.6,
                    help="Square side in mm [default: 25]")
    ap.add_argument("--marker-size", type=float, default=18.0,
                    help="ArUco marker side in mm — charuco only [default: 18]")
    ap.add_argument("--width",  type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--fps",    type=int, default=20)
    ap.add_argument("--min-dist", type=float, default=25.0,
                    help="Min corner displacement (px) to accept a new frame [default: 25]")
    ap.add_argument("--rms-intrinsic", type=float, default=RMS_PASS_INTRINSIC,
                    help=f"Acceptable single-camera RMS [default: {RMS_PASS_INTRINSIC}]")
    ap.add_argument("--rms-stereo",    type=float, default=RMS_PASS_STEREO,
                    help=f"Acceptable stereo RMS [default: {RMS_PASS_STEREO}]")
    ap.add_argument("--web", type=int, default=None, metavar="PORT",
                    help="Stream display to browser instead of cv2.imshow")
    ap.add_argument("--outdir", default=CALIB_DIR)
    ap.add_argument("--countdown", type=int, default=5,
                    help="Seconds to count down before auto-saving [default: 5]")
    args = ap.parse_args()

    rms_thresh_intrinsic = args.rms_intrinsic
    rms_thresh_stereo    = args.rms_stereo

    stereo   = not args.single
    cam_ids  = [0, 1] if stereo else [args.cam]
    img_size = (args.width, args.height)

    print(f"Mode: {'STEREO' if stereo else 'SINGLE'}  |  "
          f"Pattern: {args.pattern} {args.board_w}x{args.board_h}  |  "
          f"Square: {args.square_size} mm")
    print(f"Thresholds: intrinsic RMS < {RMS_PASS_INTRINSIC} px  |  "
          f"stereo RMS < {RMS_PASS_STEREO} px")
    print(f"Output → {args.outdir}")

    # ── open cameras ──────────────────────────────────────────────────────────
    cameras = open_cameras(cam_ids, args.width, args.height, args.fps)

    # ── board ─────────────────────────────────────────────────────────────────
    detect_fn, draw_fn = make_board(
        args.pattern, args.board_w, args.board_h,
        args.square_size, args.marker_size,
    )

    # ── state + background worker ─────────────────────────────────────────────
    state  = CalibState(stereo, img_size,
                        rms_thresh_intrinsic, rms_thresh_stereo)
    worker = CalibWorker()

    # ── display ───────────────────────────────────────────────────────────────
    use_web = args.web is not None
    if use_web:
        _start_mjpeg_server(args.web)
    else:
        cv2.namedWindow("Calibration", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Calibration", args.width * (2 if stereo else 1) + 4, args.height + 80)

    # ── countdown state ───────────────────────────────────────────────────────
    pass_time = None   # time when we first hit acceptable RMS

    print("\nPress  q/Esc = quit   s = save now   r = reset\n")

    while True:
        # ── capture ───────────────────────────────────────────────────────────
        try:
            frames = cameras.read()
        except RuntimeError as e:
            print(f"Capture error: {e}")
            break

        # ── detect ────────────────────────────────────────────────────────────
        results = []
        grays   = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        for gray in grays:
            obj_pts, corners = detect_fn(gray)
            results.append((obj_pts, corners) if obj_pts is not None else None)

        # ── accumulate diverse frames ─────────────────────────────────────────
        all_detected = all(r is not None for r in results)
        if all_detected:
            obj_pts  = results[0][0]
            corners0 = results[0][1]
            corners1 = results[1][1] if stereo else None
            added = state.try_add(obj_pts, corners0, corners1)

            # Draw accepted corners green, rejected corners dimmer
            for i, (frame, result) in enumerate(zip(frames, results)):
                if result is not None:
                    corners = result[1]
                    frames[i] = draw_fn(frame, corners, True)
        else:
            for i, (frame, result) in enumerate(zip(frames, results)):
                if result is not None:
                    frames[i] = draw_fn(frame, result[1], True)

        # ── apply finished calibration result (non-blocking) ─────────────────
        result = worker.take_result()
        if result is not None:
            state.apply_result(result)

        # ── trigger background calibration if enough new frames ───────────────
        if (state.n >= MIN_FRAMES_BEFORE_CALIB and
                state.n - state.last_calib_n >= RECALIB_EVERY and
                not worker.busy):
            worker.trigger(state)

        # ── countdown logic ───────────────────────────────────────────────────
        countdown_display = None
        if state.is_acceptable():
            if pass_time is None:
                pass_time = time.time()
            elapsed = time.time() - pass_time
            remaining = max(0, args.countdown - int(elapsed))
            countdown_display = remaining
            if elapsed >= args.countdown:
                state.save(args.outdir)
                break
        else:
            pass_time = None   # reset if it drops back below threshold

        # ── render ────────────────────────────────────────────────────────────
        display = draw_overlay(frames, state, results, stereo,
                               countdown_display, calibrating=worker.busy)

        if use_web:
            with _web_frame_lock:
                global _web_frame
                _web_frame = display.copy()
        else:
            cv2.imshow("Calibration", display)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):   # q or Esc
                print("Quit — calibration not saved")
                break
            elif key == ord("s"):       # force save
                if state.K0 is not None:
                    state.save(args.outdir)
                else:
                    print("Nothing to save yet — need at least one calibration run")
                break
            elif key == ord("r"):       # reset
                state     = CalibState(stereo, img_size,
                                       rms_thresh_intrinsic, rms_thresh_stereo)
                worker    = CalibWorker()
                pass_time = None
                print("Reset — starting over")

    cameras.release()
    if not use_web:
        cv2.destroyAllWindows()

    if not state.saved:
        print("Exited without saving.")


if __name__ == "__main__":
    main()
