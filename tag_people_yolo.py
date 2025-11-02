import argparse
import os
import sys
from typing import List, Tuple, Dict
import csv
from datetime import datetime, timedelta
import time

import cv2
import numpy as np
from ultralytics import YOLO


# Global configuration: target detection frames per minute (0 disables)
frames_per_min: float = 0.0

fps_max = 30
frames_per_min = 10

def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Compute IoU between two boxes in xyxy format.

    Args:
        box_a: numpy array [x1, y1, x2, y2]
        box_b: numpy array [x1, y1, x2, y2]

    Returns:
        IoU float value in [0, 1].
    """
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)

    union = area_a + area_b - inter_area
    if union <= 0.0:
        return 0.0
    return float(inter_area / union)


def id_to_color(track_id: int) -> Tuple[int, int, int]:
    """Deterministically map a track ID to a distinct BGR color.

    Uses HSV hue bucketing to generate visually distinct colors.
    """
    # Hue in [0, 179] for OpenCV; step through hues based on ID
    hue = int((track_id * 35) % 180)
    hsv = np.uint8([[[hue, 200, 255]]])  # S, V tuned for vivid colors
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def parse_line_arg(arg: str) -> Tuple[float, float, float, float]:
    """Parse a line string "x1,y1,x2,y2" into floats."""
    parts = [p.strip() for p in arg.split(',')]
    if len(parts) != 4:
        raise ValueError("--fence_line must be 'x1,y1,x2,y2'")
    x1, y1, x2, y2 = map(float, parts)
    return x1, y1, x2, y2


def parse_polygon_arg(arg: str) -> np.ndarray:
    """Parse a polygon string "x1,y1;x2,y2;..." into an Nx2 numpy array of floats."""
    pts: List[Tuple[float, float]] = []
    for token in arg.split(';'):
        token = token.strip()
        if not token:
            continue
        xy = [p.strip() for p in token.split(',')]
        if len(xy) != 2:
            raise ValueError("Each polygon point must be 'x,y'")
        pts.append((float(xy[0]), float(xy[1])))
    if len(pts) < 3:
        raise ValueError("--fence_polygon needs at least 3 points")
    return np.array(pts, dtype=np.float32)


def point_side_of_line(px: float, py: float, line_xyxy: Tuple[float, float, float, float]) -> float:
    """Signed side of a point relative to a directed line (x1,y1)->(x2,y2).

    Positive => left side; Negative => right side; 0 => on the line.
    """
    x1, y1, x2, y2 = line_xyxy
    return (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)


class Track:
    """Represents a single tracked person with state for simple IoU tracking."""

    def __init__(self, track_id: int, bbox_xyxy: np.ndarray):
        self.id = track_id
        self.bbox = bbox_xyxy.astype(float)
        self.misses = 0
        self.hits = 1
        self.color = id_to_color(track_id)
        # Intrusion state
        self.last_line_side: int = 0  # -1, 0, +1 (0 unknown)
        self.last_polygon_inside: int = -1  # -1 unknown, 0 outside, 1 inside
        self.alert_until_frame: int = -1  # frame index until which to keep tagging

    def update(self, new_bbox_xyxy: np.ndarray) -> None:
        self.bbox = new_bbox_xyxy.astype(float)
        self.misses = 0
        self.hits += 1


class IoUTracker:
    """A minimal IoU-based multi-object tracker.

    - Greedy matching by IoU between previous tracks and current detections
    - New tracks created for unmatched detections
    - Tracks are removed if they have not been matched for `max_age` frames
    """

    def __init__(self, iou_threshold: float, max_age: int):
        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.tracks: List[Track] = []
        self.next_id: int = 1

    def update(self, detections_xyxy: List[np.ndarray]) -> List[Track]:
        # If no tracks exist, initialize all detections as new tracks
        if len(self.tracks) == 0:
            for det in detections_xyxy:
                self.tracks.append(Track(self.next_id, det))
                self.next_id += 1
            return list(self.tracks)

        # Build IoU matrix between existing tracks and current detections
        num_tracks = len(self.tracks)
        num_dets = len(detections_xyxy)

        if num_dets == 0:
            # No detections: age all tracks and drop those exceeding max_age
            alive_tracks: List[Track] = []
            for t in self.tracks:
                t.misses += 1
                if t.misses <= self.max_age:
                    alive_tracks.append(t)
            self.tracks = alive_tracks
            return list(self.tracks)

        iou_matrix = np.zeros((num_tracks, num_dets), dtype=np.float32)
        for i, tr in enumerate(self.tracks):
            for j, det in enumerate(detections_xyxy):
                iou_matrix[i, j] = compute_iou(tr.bbox, det)

        # Greedy matching: repeatedly pick the highest IoU above threshold
        unmatched_tracks = set(range(num_tracks))
        unmatched_dets = set(range(num_dets))
        matches: List[Tuple[int, int]] = []  # (track_idx, det_idx)

        while True:
            if len(unmatched_tracks) == 0 or len(unmatched_dets) == 0:
                break

            # Find best match among remaining
            best_iou = self.iou_threshold
            best_pair = None
            for ti in list(unmatched_tracks):
                # Quick skip: if max remaining IoU for track below threshold
                det_candidates = [j for j in unmatched_dets]
                if not det_candidates:
                    continue
                j_best = int(np.argmax(iou_matrix[ti, det_candidates]))
                iou_value = float(iou_matrix[ti, det_candidates[j_best]])
                if iou_value > best_iou:
                    best_iou = iou_value
                    best_pair = (ti, det_candidates[j_best])

            if best_pair is None:
                break

            ti, dj = best_pair
            matches.append((ti, dj))
            unmatched_tracks.remove(ti)
            unmatched_dets.remove(dj)

        # Update matched tracks
        for ti, dj in matches:
            self.tracks[ti].update(detections_xyxy[dj])

        # Age unmatched tracks
        alive_tracks: List[Track] = []
        for ti in list(unmatched_tracks):
            tr = self.tracks[ti]
            tr.misses += 1
            if tr.misses <= self.max_age:
                alive_tracks.append(tr)
        # Keep matched tracks too
        for ti, _ in matches:
            alive_tracks.append(self.tracks[ti])
        self.tracks = alive_tracks

        # Add new tracks for unmatched detections
        for dj in list(unmatched_dets):
            self.tracks.append(Track(self.next_id, detections_xyxy[dj]))
            self.next_id += 1

        return list(self.tracks)


def get_writer_fourcc_from_input(cap: cv2.VideoCapture, output_path: str) -> int:
    """Attempt to preserve input codec; fall back based on output extension if unavailable."""
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    if fourcc != 0:
        return fourcc

    ext = os.path.splitext(output_path)[1].lower()
    if ext in (".mp4", ".m4v", ".mov"):
        return cv2.VideoWriter_fourcc(*"mp4v")
    if ext in (".avi",):
        return cv2.VideoWriter_fourcc(*"XVID")
    # Generic fallback
    return cv2.VideoWriter_fourcc(*"mp4v")


def draw_labelled_box(frame: np.ndarray, bbox_xyxy: np.ndarray, label: str, color: Tuple[int, int, int]) -> None:
    """Draw a rectangle and a text label on the frame for a given bbox."""
    x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness=2)

    # Draw filled label background for readability
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)
    # Ensure the label box stays within the frame
    y_text_top = max(0, y1 - text_h - baseline - 4)
    cv2.rectangle(
        frame,
        (x1, y_text_top),
        (x1 + text_w + 6, y_text_top + text_h + baseline + 4),
        color,
        thickness=cv2.FILLED,
    )
    cv2.putText(frame, label, (x1 + 3, y_text_top + text_h + 1), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)


def detect_fire_color(frame_bgr: np.ndarray, area_min: int, area_max: int, morph_k: int) -> List[np.ndarray]:
    """Detect potential fire regions using HSV color thresholding and contour grouping.

    Returns a list of bounding boxes in xyxy format.
    """
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

    # Fire-like hues: reds/oranges/yellows. Two ranges to capture red wrap-around.
    lower1 = np.array([0, 120, 120], dtype=np.uint8)
    upper1 = np.array([35, 255, 255], dtype=np.uint8)
    lower2 = np.array([160, 120, 120], dtype=np.uint8)
    upper2 = np.array([179, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower1, upper1)
    mask2 = cv2.inRange(hsv, lower2, upper2)
    mask = cv2.bitwise_or(mask1, mask2)

    if morph_k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_k, morph_k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=1)

    # Find contours and filter by area
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[np.ndarray] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < float(area_min):
            continue
        if area_max > 0 and area > float(area_max):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        boxes.append(np.array([x, y, x + w, y + h], dtype=float))
    return boxes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect and track people in a video using YOLOv8 and a simple IoU tracker.\n"
            "Example: python tag_people_yolo.py input.mp4 output_tagged.mp4"
        )
    )
    parser.add_argument("input_video", type=str, help="Path to input video (e.g., input.mp4)")
    parser.add_argument("output_video", type=str, help="Path to output video (e.g., output_tagged.mp4)")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="YOLOv8 weights file (default: yolov8n.pt)")
    parser.add_argument("--conf", type=float, default=0.4, help="Confidence threshold for detection (default: 0.4)")
    parser.add_argument("--iou_match", type=float, default=0.3, help="IoU threshold for tracker matching (default: 0.3)")
    parser.add_argument("--max_age_s", type=float, default=1.0, help="Max age in seconds before a lost track is removed (default: 1.0)")
    parser.add_argument("--fps_max", type=float, default=0.0, help="Max detection FPS (0=unlimited; detection will run every N frames)")
    parser.add_argument("--fpm_max", type=float, default=0.0, help="Max detection frames-per-minute (0=unlimited)")
    parser.add_argument("--frames_per_min", type=float, default=0.0, help="Target detection frames-per-minute; overrides fps_max/fpm_max if > 0")
    parser.add_argument("--fence_line", type=str, default="", help="Fence line as 'x1,y1,x2,y2' in pixels")
    parser.add_argument("--fence_polygon", type=str, default="", help="Fence area polygon as 'x1,y1;x2,y2;...;xn,yn'")
    parser.add_argument("--alert_csv", type=str, default="", help="Optional CSV path to log intrusion events")
    parser.add_argument("--draw_all_tracks", action="store_true", help="Draw all tracks (default tags only intrusions)")
    parser.add_argument("--alert_window_s", type=float, default=2.0, help="Seconds to keep tag visible after an intrusion event")
    # Fire detection options
    parser.add_argument("--fire_enable", action="store_true", help="Enable fire detection and tagging")
    parser.add_argument("--fire_method", type=str, default="color", choices=["color", "yolo"], help="Fire detection method: color or yolo (default: color)")
    parser.add_argument("--fire_area_min", type=int, default=800, help="Minimum contour area for color-based fire (pixels)")
    parser.add_argument("--fire_area_max", type=int, default=0, help="Maximum contour area (0 = no limit)")
    parser.add_argument("--fire_morph_k", type=int, default=5, help="Morphology kernel size for color-based fire")
    parser.add_argument("--fire_weights", type=str, default="", help="YOLO weights for fire model if using --fire_method yolo")
    parser.add_argument("--fire_class_idx", type=int, default=0, help="Class index to treat as fire for YOLO-based fire model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Set global frames_per_min from CLI
    global frames_per_min
    frames_per_min = float(args.frames_per_min)

    if not os.path.isfile(args.input_video):
        print(f"[ERROR] Input video not found: {args.input_video}")
        sys.exit(1)

    # Load YOLOv8 model (downloads weights automatically if needed).
    # We will filter to person class (COCO class 0) after inference.
    try:
        model = YOLO(args.weights)
    except Exception as exc:
        print(f"[ERROR] Failed to load YOLO model '{args.weights}': {exc}")
        sys.exit(1)

    # Optional: load YOLO fire model if requested
    fire_model = None
    if args.fire_enable and args.fire_method == "yolo":
        if not args.fire_weights:
            print("[ERROR] --fire_method yolo requires --fire_weights to be provided")
            sys.exit(1)
        try:
            fire_model = YOLO(args.fire_weights)
        except Exception as exc:
            print(f"[ERROR] Failed to load fire YOLO model '{args.fire_weights}': {exc}")
            sys.exit(1)

    # Open input video
    cap = cv2.VideoCapture(args.input_video)
    if not cap.isOpened():
        print(f"[ERROR] Could not open input video: {args.input_video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0  # reasonable default if FPS cannot be read
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Create output writer with same resolution, fps, and (best-effort) codec
    out_fourcc = get_writer_fourcc_from_input(cap, args.output_video)
    writer = cv2.VideoWriter(args.output_video, out_fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"[ERROR] Could not open output video for writing: {args.output_video}")
        cap.release()
        sys.exit(1)

    # Initialize tracker with age threshold based on FPS
    max_age_frames = max(1, int(args.max_age_s * fps))
    tracker = IoUTracker(iou_threshold=args.iou_match, max_age=max_age_frames)
    fire_tracker = IoUTracker(iou_threshold=0.3, max_age=max_age_frames)

    # Determine detection cadence based on frames_per_min (primary), then fps_max/fpm_max
    detect_every_n = 1
    # Collect desired detection rates in Hz (per second)
    detection_rate_hz = 0.0
    if frames_per_min and frames_per_min > 0:
        detection_rate_hz = float(frames_per_min) / 60.0
    else:
        target_rates_hz = []
        if args.fps_max and args.fps_max > 0:
            target_rates_hz.append(float(args.fps_max))
        if args.fpm_max and args.fpm_max > 0:
            target_rates_hz.append(float(args.fpm_max) / 60.0)
        if len(target_rates_hz) > 0:
            detection_rate_hz = min(target_rates_hz)

    if fps > detection_rate_hz and detection_rate_hz > 0:
        detect_every_n = max(1, int(round(fps / detection_rate_hz)))

    # Parse fence configuration
    fence_line = None
    fence_polygon = None
    if args.fence_line:
        try:
            fence_line = parse_line_arg(args.fence_line)
        except Exception as e:
            print(f"[ERROR] Invalid --fence_line: {e}")
            cap.release()
            writer.release()
            sys.exit(1)
    if args.fence_polygon:
        try:
            fence_polygon = parse_polygon_arg(args.fence_polygon)
        except Exception as e:
            print(f"[ERROR] Invalid --fence_polygon: {e}")
            cap.release()
            writer.release()
            sys.exit(1)

    # Prepare alert CSV if requested
    alert_csv_writer = None
    alert_csv_file = None
    if args.alert_csv:
        try:
            alert_csv_file = open(args.alert_csv, 'w', newline='')
            alert_csv_writer = csv.writer(alert_csv_file)
            alert_csv_writer.writerow(["frame", "time_s", "track_id", "event", "details"])
        except Exception as e:
            print(f"[ERROR] Cannot open alert CSV '{args.alert_csv}': {e}")
            cap.release()
            writer.release()
            sys.exit(1)

    # If no fence configuration is provided, draw all tracks by default for visibility
    if fence_line is None and fence_polygon is None and not getattr(args, 'draw_all_tracks', False):
        print("[INFO] No fence_line or fence_polygon provided; drawing all tracks for visibility. Use --draw_all_tracks to keep this behavior explicit.")
        args.draw_all_tracks = True

    # Timing: record start
    start_wall = datetime.now()
    start_perf = time.perf_counter()

    print(f"[INFO] Processing '{args.input_video}' -> '{args.output_video}'")
    print(f"[INFO] FPS={fps:.2f}, size={width}x{height}, frames={total_frames if total_frames>0 else 'unknown'}")
    print(f"[INFO] Using model='{args.weights}', conf={args.conf}, iou_match={args.iou_match}, max_age_frames={max_age_frames}")
    if detect_every_n > 1:
        eff_hz = fps / detect_every_n
        eff_fpm = eff_hz * 60.0
        if frames_per_min and frames_per_min > 0:
            print(f"[INFO] Target frames_per_min={frames_per_min:.0f} -> ~{eff_hz:.2f} FPS ({eff_fpm:.0f} FPM), every {detect_every_n} frame(s)")
        else:
            print(f"[INFO] Limiting detection to ~{eff_hz:.2f} FPS ({eff_fpm:.0f} FPM), every {detect_every_n} frame(s)")
    print(f"[INFO] Start time: {start_wall.strftime('%Y-%m-%d %H:%M:%S')}")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Determine if we should run detection on this frame (cap detection FPS)
            should_detect = (frame_idx % detect_every_n == 0)
            if should_detect:
                # Run YOLOv8 inference on the current frame
                # We turn off verbose logging per frame for cleaner console output
                results = model.predict(source=frame, conf=args.conf, verbose=False)
                boxes_xyxy: List[np.ndarray] = []

                if len(results) > 0 and results[0].boxes is not None:
                    det = results[0].boxes
                    # det.cls: class indices; det.xyxy: bounding boxes
                    cls = det.cls.cpu().numpy().astype(int)
                    xyxy = det.xyxy.cpu().numpy()
                    # Filter only 'person' class (COCO class 0)
                    for c, b in zip(cls, xyxy):
                        if c == 0:
                            # Clip to frame bounds to avoid drawing outside
                            x1, y1, x2, y2 = b.tolist()
                            x1 = max(0, min(x1, width - 1))
                            y1 = max(0, min(y1, height - 1))
                            x2 = max(0, min(x2, width - 1))
                            y2 = max(0, min(y2, height - 1))
                            if x2 > x1 and y2 > y1:
                                boxes_xyxy.append(np.array([x1, y1, x2, y2], dtype=float))

                # Update person tracker with current detections
                active_tracks = tracker.update(boxes_xyxy)

                # Fire detection (if enabled)
                fire_boxes: List[np.ndarray] = []
                if args.fire_enable:
                    if args.fire_method == "color":
                        fire_boxes = detect_fire_color(frame, args.fire_area_min, args.fire_area_max, args.fire_morph_k)
                    else:
                        # YOLO fire model
                        fr = fire_model.predict(source=frame, conf=args.conf, verbose=False)
                        if len(fr) > 0 and fr[0].boxes is not None:
                            detf = fr[0].boxes
                            clsf = detf.cls.cpu().numpy().astype(int)
                            xyxyf = detf.xyxy.cpu().numpy()
                            for c, b in zip(clsf, xyxyf):
                                if c == int(args.fire_class_idx):
                                    x1, y1, x2, y2 = b.tolist()
                                    x1 = max(0, min(x1, width - 1))
                                    y1 = max(0, min(y1, height - 1))
                                    x2 = max(0, min(x2, width - 1))
                                    y2 = max(0, min(y2, height - 1))
                                    if x2 > x1 and y2 > y1:
                                        fire_boxes.append(np.array([x1, y1, x2, y2], dtype=float))
                active_fire_tracks = fire_tracker.update(fire_boxes) if args.fire_enable else fire_tracker.tracks
            else:
                # Skip detection to satisfy fps_max; keep current tracks
                active_tracks = tracker.tracks
                active_fire_tracks = fire_tracker.tracks if args.fire_enable else []

            # Intrusion detection and overlay preparation
            alert_ids = set()
            video_time_s = frame_idx / fps if fps > 0 else 0.0
            line_eps = 1e-6

            if fence_line is not None or fence_polygon is not None:
                for tr in active_tracks:
                    x1, y1, x2, y2 = tr.bbox
                    foot_x = 0.5 * (x1 + x2)
                    foot_y = y2

                    # Line crossing: detect side changes
                    if fence_line is not None:
                        val = point_side_of_line(foot_x, foot_y, fence_line)
                        side = 0
                        if val > line_eps:
                            side = 1
                        elif val < -line_eps:
                            side = -1
                        # Trigger if we have a valid previous side and it flips
                        if tr.last_line_side != 0 and side != 0 and side != tr.last_line_side:
                            alert_ids.add(tr.id)
                            msg = f"[ALERT] Frame {frame_idx} t={video_time_s:.2f}s Track {tr.id}: crossed fence line"
                            print("\n" + msg)
                            if alert_csv_writer is not None:
                                alert_csv_writer.writerow([frame_idx, f"{video_time_s:.2f}", tr.id, "line_cross", "fence_line"])
                            # Keep tag visible for a configured window
                            tr.alert_until_frame = max(tr.alert_until_frame, frame_idx + max(1, int(args.alert_window_s * fps)))
                        if side != 0:
                            tr.last_line_side = side

                    # Polygon entry: outside -> inside
                    if fence_polygon is not None:
                        inside = cv2.pointPolygonTest(fence_polygon, (float(foot_x), float(foot_y)), False) >= 0
                        if tr.last_polygon_inside != -1:
                            if tr.last_polygon_inside == 0 and inside:
                                alert_ids.add(tr.id)
                                msg = f"[ALERT] Frame {frame_idx} t={video_time_s:.2f}s Track {tr.id}: entered restricted area"
                                print("\n" + msg)
                                if alert_csv_writer is not None:
                                    alert_csv_writer.writerow([frame_idx, f"{video_time_s:.2f}", tr.id, "polygon_enter", "fence_polygon"])
                                tr.alert_until_frame = max(tr.alert_until_frame, frame_idx + max(1, int(args.alert_window_s * fps)))
                        tr.last_polygon_inside = 1 if inside else 0

            # Draw fence overlays
            if fence_line is not None:
                fx1, fy1, fx2, fy2 = fence_line
                cv2.line(frame, (int(fx1), int(fy1)), (int(fx2), int(fy2)), (255, 255, 0), 2)
            if fence_polygon is not None:
                poly_int = fence_polygon.astype(np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [poly_int], isClosed=True, color=(0, 255, 255), thickness=2)

            # Draw boxes and labels (only tag intrusions by default)
            for tr in active_tracks:
                should_draw = True if args.draw_all_tracks else (frame_idx <= tr.alert_until_frame)
                if not should_draw:
                    continue
                is_alert_now = (tr.id in alert_ids) or (frame_idx <= tr.alert_until_frame)
                label = f"Person {tr.id}" + (" ALERT" if is_alert_now else "")
                color = (0, 0, 255) if is_alert_now else tr.color
                draw_labelled_box(frame, tr.bbox, label, color)

            # Draw fire tracks (always draw when enabled)
            if args.fire_enable:
                for ftr in active_fire_tracks:
                    draw_labelled_box(frame, ftr.bbox, f"Fire {ftr.id}", (0, 165, 255))  # Orange

            # Fire alert on new tracks
            if args.fire_enable and should_detect:
                for ftr in active_fire_tracks:
                    if ftr.hits == 1:  # just created
                        msgf = f"[ALERT] Frame {frame_idx} t={video_time_s:.2f}s Fire detected (Track {ftr.id})"
                        print("\n" + msgf)
                        if alert_csv_writer is not None:
                            alert_csv_writer.writerow([frame_idx, f"{video_time_s:.2f}", ftr.id, "fire_detect", "fire"])

            # Write frame to output
            writer.write(frame)

            # Progress output
            frame_idx += 1
            if total_frames > 0:
                if frame_idx % 10 == 0 or frame_idx == total_frames:
                    pct = (frame_idx / total_frames) * 100.0
                    print(f"[INFO] Frame {frame_idx}/{total_frames} ({pct:.1f}%)", end="\r")
            else:
                if frame_idx % 10 == 0:
                    print(f"[INFO] Processed {frame_idx} frames", end="\r")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        # Ensure resources are released even if an error occurs
        cap.release()
        writer.release()
        if 'alert_csv_file' in locals() and alert_csv_file is not None:
            try:
                alert_csv_file.close()
            except Exception:
                pass

    # End timing and report
    end_wall = datetime.now()
    elapsed_s = time.perf_counter() - start_perf
    elapsed_td = timedelta(seconds=int(round(elapsed_s)))
    print(f"\n[INFO] End time: {end_wall.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"[INFO] Elapsed: {elapsed_td} ({elapsed_s:.2f}s)")
    print("[INFO] Done. Output saved to:", args.output_video)


if __name__ == "__main__":
    """Entry point: parse arguments and run processing."""
    main()


