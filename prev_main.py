
from ultralytics import YOLO
from collections import deque
import numpy as np
import math
import cv2
import json
import argparse
from pathlib import Path

# ==========================================
# MODEL & VIDEO
# ==========================================

parser = argparse.ArgumentParser()
parser.add_argument("--video", default="dataset/videos/traffic.mp4")
args = parser.parse_args()
video_path = Path(args.video)
config_path = Path("config") / f"{video_path.stem}.json"
cap = cv2.VideoCapture(str(video_path))
if not cap.isOpened():
    cap.release()
    raise SystemExit(f"Cannot open video: {video_path}")

class_mapping = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# ==========================================
# CONFIGURATION
# ==========================================

vehicle_history = {}
frame_index = 0

fps = cap.get(cv2.CAP_PROP_FPS)

if not math.isfinite(fps) or fps <= 0:
    fps = 30

delta_time = 1 / fps

ttl_seconds = 3
ttl_frames = int(fps * ttl_seconds)

# Motion Configuration
motion_window = 1.0
motion_window_frames = max(1, round(fps * motion_window))

stop_speed_threshold = 3.0
crawl_speed_threshold = 20.0

stop_duration = 1.5
stop_frames = max(1, math.ceil(fps * stop_duration))

# ==========================================
# REGION OF INTEREST
# ==========================================

try:
    data = json.loads(config_path.read_text(encoding="utf-8"))
    frame_size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                  int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    if data["frame_size"] != frame_size:
        raise ValueError("Video resolution differs from configuration")
    lane_rois = {name: np.asarray(poly, dtype=np.int32)
                 for name, poly in data["lanes"].items()}
    if not lane_rois:
        raise ValueError("No lanes configured")
    for polygon in lane_rois.values():
        if (polygon.ndim != 2 or polygon.shape[1] != 2
                or len(polygon) < 3 or cv2.contourArea(polygon) == 0):
            raise ValueError("Invalid polygon")
except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
    cap.release()
    raise SystemExit(f"Invalid configuration: {error}\nRun: python configure.py --video \"{video_path}\"")

model = YOLO("yolo11n.pt")

# ==========================================
# HELPER FUNCTIONS
# ==========================================

def get_lane(position):

    for lane_name, polygon in lane_rois.items():

        inside = cv2.pointPolygonTest(
            polygon,
            (float(position[0]), float(position[1])),
            False
        )

        if inside >= 0:
            return lane_name

    return None


def estimate_speed(position_history):

    if len(position_history) < motion_window_frames + 1:
        return None

    old_frame, old_x, old_y = position_history[0]
    new_frame, new_x, new_y = position_history[-1]

    elapsed_time = (new_frame - old_frame) / fps

    if elapsed_time <= 0:
        return None

    distance = math.hypot(
        new_x - old_x,
        new_y - old_y
    )

    return distance / elapsed_time


def classify_motion(speed):

    if speed is None:
        return "UNKNOWN"

    if speed <= stop_speed_threshold:
        return "STOPPED"

    if speed <= crawl_speed_threshold:
        return "CRAWLING"

    return "MOVING"


# ==========================================
# MAIN LOOP
# ==========================================

while cap.isOpened():

    success, frame = cap.read()

    if not success:
        break

    frame_index += 1

    # ======================================
    # VEHICLE DETECTION & TRACKING
    # ======================================

    results = model.track(
        frame,
        conf=0.4,
        persist=True,
        tracker="bytetrack.yaml",
        classes=list(class_mapping.keys()),
        verbose=False
    )

    boxes = results[0].boxes

    vehicle_counts = {
        vehicle: 0
        for vehicle in class_mapping.values()
    }

    lane_statistics = {
        lane: {
            "vehicles": 0,
            "stopped": 0,
            "crawling": 0,
            "moving": 0,
            "queue_candidates": 0,
            "total_waiting_time": 0.0
        }
        for lane in lane_rois
    }

    # ======================================
    # VEHICLE HISTORY
    # ======================================

    if boxes.id is not None:

        track_ids = boxes.id.int().cpu().tolist()

        for box, track_id in zip(boxes, track_ids):

            class_id = int(box.cls[0])

            if class_id not in class_mapping:
                continue

            vehicle = class_mapping[class_id]
            vehicle_counts[vehicle] += 1

            # Vehicle Position
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()

            center_x = (x1 + x2) / 2
            bottom_y = y2

            position = (center_x, bottom_y)

            lane = get_lane(position)

            # ==================================
            # NEW VEHICLE
            # ==================================

            if track_id not in vehicle_history:

                vehicle_history[track_id] = {
                    "vehicle": vehicle,
                    "first_seen": frame_index,
                    "last_seen": frame_index,
                    "position": position,

                    "position_history": deque(
                        [(frame_index, center_x, bottom_y)],
                        maxlen=motion_window_frames + 1
                    ),

                    "speed": None,
                    "motion_status": "UNKNOWN",
                    "stationary_frames": 0,
                    "is_stopped": False,

                    "lane": lane,
                    "in_roi": lane is not None,
                    "is_queue_candidate": False,

                    "waiting_time": 0.0,
                    "total_waiting_time": 0.0
                }

            # ==================================
            # EXISTING VEHICLE
            # ==================================

            else:

                data = vehicle_history[track_id]

                consecutive = (
                    frame_index - data["last_seen"] == 1
                )

                same_lane = data["lane"] == lane

                was_stopped = data["is_stopped"]

                # Reset motion history after tracking loss
                if not consecutive:

                    data["position_history"].clear()
                    data["stationary_frames"] = 0
                    data["waiting_time"] = 0.0
                    data["is_stopped"] = False

                    was_stopped = False

                # Store position history
                data["position_history"].append(
                    (frame_index, center_x, bottom_y)
                )

                # ==================================
                # TEMPORAL MOTION ESTIMATION
                # ==================================

                speed = estimate_speed(
                    data["position_history"]
                )

                motion_status = classify_motion(speed)

                data["speed"] = speed
                data["motion_status"] = motion_status

                # ==================================
                # STATIONARY DETECTION
                # ==================================

                if (
                    consecutive
                    and same_lane
                    and lane is not None
                    and motion_status == "STOPPED"
                ):

                    data["stationary_frames"] += 1

                else:

                    data["stationary_frames"] = 0

                data["is_stopped"] = (
                    data["stationary_frames"] >= stop_frames
                )

                # ==================================
                # WAITING TIME ESTIMATION
                # ==================================

                if data["is_stopped"]:

                    data["waiting_time"] = (
                        data["stationary_frames"] / fps
                    )

                    if not was_stopped:

                        data["total_waiting_time"] += (
                            data["waiting_time"]
                        )

                    else:

                        data["total_waiting_time"] += (
                            delta_time
                        )

                else:

                    data["waiting_time"] = 0.0

                # ==================================
                # QUEUE CANDIDATE DETECTION
                # ==================================

                data["is_queue_candidate"] = (
                    lane is not None
                    and (
                        data["is_stopped"]
                        or motion_status == "CRAWLING"
                    )
                )

                # Update Vehicle History
                data["lane"] = lane
                data["in_roi"] = lane is not None
                data["position"] = position
                data["last_seen"] = frame_index

            # ==================================
            # LANE STATISTICS
            # ==================================

            data = vehicle_history[track_id]

            if lane is not None:

                stats = lane_statistics[lane]

                stats["vehicles"] += 1

                if data["is_stopped"]:
                    stats["stopped"] += 1

                elif data["motion_status"] == "CRAWLING":
                    stats["crawling"] += 1

                elif data["motion_status"] == "MOVING":
                    stats["moving"] += 1

                if data["is_queue_candidate"]:

                    stats["queue_candidates"] += 1

                    stats["total_waiting_time"] += (
                        data["waiting_time"]
                    )

    # ======================================
    # REMOVE EXPIRED HISTORY
    # ======================================

    for track_id in list(vehicle_history.keys()):

        last_seen = vehicle_history[track_id]["last_seen"]

        if frame_index - last_seen > ttl_frames:

            del vehicle_history[track_id]

    # ======================================
    # VISUALIZATION
    # ======================================

    annotated = results[0].plot()

    # Draw ROI
    for lane_name, polygon in lane_rois.items():

        cv2.polylines(
            annotated,
            [polygon],
            True,
            (255, 255, 0),
            2
        )

        label_x, label_y = polygon[0]

        cv2.putText(
            annotated,
            lane_name,
            (int(label_x), int(label_y) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2
        )

    # Draw Vehicle Information
    for track_id, data in vehicle_history.items():

        if data["last_seen"] != frame_index:
            continue

        x, y = map(int, data["position"])

        status = data["motion_status"]

        if not data["in_roi"]:

            color = (150, 150, 150)
            status = "OUTSIDE ROI"

        elif data["is_stopped"]:

            color = (0, 0, 255)
            status = "STOPPED"

        elif status == "STOPPED":

            color = (0, 165, 255)
            status = "STOP PENDING"

        elif status == "CRAWLING":

            color = (0, 255, 255)

        elif status == "MOVING":

            color = (0, 255, 0)

        else:

            color = (255, 255, 255)

        speed = data["speed"]
        waiting = data["waiting_time"]
        total_waiting = data["total_waiting_time"]
        lane = data["lane"] or "None"

        speed_text = (
            f"{speed:.2f} px/s"
            if speed is not None
            else "Estimating..."
        )

        labels = [
            f"ID {track_id} | {status}",
            f"Lane: {lane}",
            f"Speed: {speed_text}",
            f"Wait: {waiting:.2f}s",
            f"Total: {total_waiting:.2f}s"
        ]

        cv2.circle(
            annotated,
            (x, y),
            5,
            color,
            -1
        )

        for index, label in enumerate(labels):

            cv2.putText(
                annotated,
                label,
                (x, y - 65 + index * 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1
            )

    # ======================================
    # LANE STATISTICS OVERLAY
    # ======================================

    overlay_y = 25

    for lane_name, stats in lane_statistics.items():

        labels = [
            f"{lane_name}",
            f"Vehicles: {stats['vehicles']}",
            f"Stopped: {stats['stopped']}",
            f"Crawling: {stats['crawling']}",
            f"Moving: {stats['moving']}",
            f"Candidates: {stats['queue_candidates']}",
            f"Current Wait Sum: {stats['total_waiting_time']:.2f}s"
        ]

        for label in labels:

            cv2.putText(
                annotated,
                label,
                (15, overlay_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )

            overlay_y += 20

        overlay_y += 15

    print("Vehicle Counts:", vehicle_counts)
    print("Lane Statistics:", lane_statistics)

    cv2.imshow("Adaptive Traffic Monitoring", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()