"""Multimodal Transformer inference + publisher node (FR-04, FR-06).

Subscribes:
    ``lidar_topic``       sensor_msgs/PointCloud2       raw scan
    ``candidates_topic``  vision_msgs/Detection3DArray  OBBs from roi_extraction_node
    ``image_topic``       sensor_msgs/Image             RGB or IR camera
Publishes:
    ``detections_topic``  vision_msgs/Detection3DArray  boxes with class + score
    ``markers_topic``     visualization_msgs/MarkerArray  boxes + labels for RViz2

Scan and candidates carry the same stamp and are paired exactly. Camera frames arrive
at a different rate, so the latest frames are buffered and the one closest in time to
the scan is used. If it is further than ``max_sync_dt`` away (camera stalled, sync
lost) or too dark, the objects are classified from LiDAR alone instead of being dropped
(NFR-05), and the event is counted and reported.

With ``image_candidates`` a 2D detector finds people in the camera frame and the points
inside each detection become one more candidate (clustering merges a person with the
wall or pole next to them, see ``data_pipeline/image_candidates.py``). The detector runs
here and not in the ROI node, so that it is paid only for the scans that are classified
and shares the GPU context with the classifier. Of such a candidate and a cluster
covering one object, one is kept after classification.

With ``track`` the objects are linked between frames, their
class probabilities are averaged along the track and a label is published once the
track is confirmed. Tracking is done in ``tracking_frame`` (TF), so that the motion of
the vehicle does not move static objects; without that transform, in the sensor frame.

Scan and candidate subscriptions keep only the newest message: when inference is slower
than the sensor, stale scans are skipped instead of queued, so latency stays bounded.
Camera frames are received in their own callback group on a multi-threaded executor, so
the image buffer keeps filling while a frame is being classified; otherwise the camera
queue overflows during inference and the frame matching the scan is lost.

Run::

    python3 -m multimodal_transformer.ros2_nodes.inference_node \\
        --ros-args --params-file config/ros2_pipeline.yaml
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import message_filters
import numpy as np
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image, PointCloud2
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection3DArray
from visualization_msgs.msg import MarkerArray

from multimodal_transformer.data_pipeline.image_candidates import (
    PersonDetector,
    frustum_candidates,
    ground_from_boxes,
)
from multimodal_transformer.data_pipeline.roi_extraction import ObjectCandidate, Scene
from multimodal_transformer.model.frame_pipeline import CandidateClassifier, resolve_detections
from multimodal_transformer.ros2_nodes.conversions import (
    ImageBuffer,
    detection_to_box,
    detections_to_markers,
    make_detection,
    pointcloud2_to_array,
    sensor_qos,
    stamp_to_sec,
    transform_to_matrix,
)
from multimodal_transformer.utils.calibration import Calibration
from multimodal_transformer.utils.detection_log import (
    AsyncDetectionJournal,
    DetectionJournal,
    DetectionRecord,
)
from multimodal_transformer.utils.tracking import ClassVotingTracker

PARAMETERS = {
    "lidar_topic": "/lidar/points",
    "image_topic": "/camera/image_raw",
    "candidates_topic": "/roi/candidates",
    "detections_topic": "/detected_objects",
    "markers_topic": "/detected_objects/markers",
    "calibration_file": "config/calibration_example.yaml",
    "use_camera": True,
    "max_sync_dt": 0.05,
    "image_buffer_size": 10,
    "sync_queue_size": 10,
    "reliable_input": False,
    "image_padding": 5,
    "min_image_brightness": 15.0,
    "class_names": ["Car", "Pedestrian", "Cyclist"],
    "reject_classes": ["Background"],
    "num_points": 1024,
    "intensity_scale": 1.0,
    "min_points": 5,
    "min_confidence": 0.5,
    "backend": "torch",
    "checkpoint": "runs/default/best.pth",
    "onnx": "model.onnx",
    "engine": "model.engine",
    "device": "cuda",
    "fp16": True,
    "max_batch": 32,
    "image_candidates": False,
    "person_score": 0.3,
    "track": False,
    "track_min_hits": 2,
    "track_window": 5,
    "track_gate": 2.0,
    "track_instant_confidence": 0.0,
    "tracking_frame": "world",
    "journal_db": "",
    "session_location": "",
}


class InferenceNode(Node):
    def __init__(self) -> None:
        super().__init__("multimodal_inference")
        for name, default in PARAMETERS.items():
            self.declare_parameter(name, default)
        p = {name: self.get_parameter(name).value for name in PARAMETERS}
        self.p = p

        # Cropping and batched classification are shared with the offline replay.
        self.candidates = CandidateClassifier(p, Calibration.from_yaml(p["calibration_file"]))
        self.class_names: List[str] = self.candidates.class_names
        self.rejected = tuple(p["reject_classes"])

        self.detector: Optional[PersonDetector] = None
        if p["image_candidates"] and p["use_camera"]:
            self.detector = PersonDetector(p["device"], p["person_score"])
        self.tracker: Optional[ClassVotingTracker] = None
        self.tf_buffer: Optional[Buffer] = None
        if p["track"]:
            self.tracker = ClassVotingTracker(
                gate=p["track_gate"],
                window=p["track_window"],
                min_hits=p["track_min_hits"],
                instant_confidence=p["track_instant_confidence"] or None,
            )
            if p["tracking_frame"]:
                self.tf_buffer = Buffer()
                self.tf_listener = TransformListener(self.tf_buffer, self)

        self.journal: Optional[AsyncDetectionJournal] = None
        if p["journal_db"]:
            journal = DetectionJournal(p["journal_db"], p["session_location"] or None)
            self.journal = AsyncDetectionJournal(journal)
            self.get_logger().info(f"Journal session {journal.session_id} in {p['journal_db']}")

        self.det_pub = self.create_publisher(Detection3DArray, p["detections_topic"], 10)
        self.marker_pub = self.create_publisher(MarkerArray, p["markers_topic"], 10)

        self.images = ImageBuffer(p["image_buffer_size"], p["max_sync_dt"])
        if p["use_camera"]:
            self.create_subscription(
                Image,
                p["image_topic"],
                self.images.push,
                sensor_qos(5, p["reliable_input"]),
                callback_group=MutuallyExclusiveCallbackGroup(),
            )
        latest_only = sensor_qos(1, p["reliable_input"])
        scan_sub = message_filters.Subscriber(
            self, PointCloud2, p["lidar_topic"], qos_profile=latest_only
        )
        cand_sub = message_filters.Subscriber(
            self, Detection3DArray, p["candidates_topic"], qos_profile=latest_only
        )
        self.sync = message_filters.TimeSynchronizer(
            [scan_sub, cand_sub], queue_size=p["sync_queue_size"]
        )
        self.sync.registerCallback(self.on_frame)

        self.stats = {
            "frames": 0,
            "lidar_only_frames": 0,
            "no_pose_frames": 0,
            "errors": 0,
            "busy_s": 0.0,
        }
        self.create_timer(5.0, self.report_stats)
        self.get_logger().info(f"Inference ready (backend={p['backend']})")

    # ---------------------------------------------------------------- callbacks
    def closest_image(self, stamp: float) -> Tuple[Optional[np.ndarray], Optional[float]]:
        """Camera frame closest to ``stamp`` as RGB, or (None, None) if out of sync."""
        image, camera_ts, problem = self.images.closest(stamp)
        if problem:
            self.get_logger().warn(f"{problem}, using LiDAR only", throttle_duration_sec=5.0)
        return image, camera_ts

    def sensor_pose(self, scan_msg: PointCloud2) -> Optional[np.ndarray]:
        """Pose of the sensor in the tracking frame at the time of the scan, if known."""
        if self.tf_buffer is None:
            return None
        try:
            tf = self.tf_buffer.lookup_transform(
                self.p["tracking_frame"],
                scan_msg.header.frame_id,
                Time.from_msg(scan_msg.header.stamp),
            )
        except TransformException:
            self.stats["no_pose_frames"] += 1
            return None
        return transform_to_matrix(tf.transform)

    def on_frame(self, scan_msg: PointCloud2, candidates: Detection3DArray) -> None:
        start = time.perf_counter()
        lidar_ts = stamp_to_sec(scan_msg.header.stamp)
        output = Detection3DArray(header=candidates.header)
        try:
            if candidates.detections:
                output.detections, records, camera_ts = self.classify(
                    scan_msg, candidates, lidar_ts
                )
                if self.journal is not None:
                    self.journal.submit(lidar_ts, camera_ts, records)
        except Exception as exc:  # noqa: BLE001 - inference failure must not stop the node
            self.stats["errors"] += 1
            self.get_logger().error(f"Inference failed: {exc}", throttle_duration_sec=2.0)
            return
        self.det_pub.publish(output)
        self.marker_pub.publish(detections_to_markers(output))
        self.stats["frames"] += 1
        self.stats["busy_s"] += time.perf_counter() - start

    # ------------------------------------------------------------------- logic
    def classify(self, scan_msg: PointCloud2, candidates: Detection3DArray, lidar_ts: float):
        scan = pointcloud2_to_array(scan_msg)
        image, camera_ts = self.closest_image(lidar_ts) if self.p["use_camera"] else (None, None)
        if image is None:
            self.stats["lidar_only_frames"] += 1

        found = [
            ObjectCandidate(box=box, yaw=yaw, size_lwh=size, region=scan[:0])
            for box, yaw, size in map(detection_to_box, candidates.detections)
        ]
        if self.detector is not None and image is not None:
            # The ground plane is not sent by the ROI node; it is recovered from the
            # bottoms of its boxes.
            scene = Scene(scan, ground_from_boxes([cand.box for cand in found]), found)
            found = found + frustum_candidates(
                scene, self.detector(image), self.candidates.calibration
            )
        kept, predictions, _ = self.candidates.classify(scan, [c.box for c in found], image)
        classified = [found[i] for i in kept]
        pose = self.sensor_pose(scan_msg) if self.tracker is not None else None
        resolved = resolve_detections(
            classified, predictions, self.class_names, self.rejected, self.tracker, pose
        )

        detections, records = [], []
        for det in resolved:
            if not det.published(self.p["min_confidence"], self.rejected):
                continue
            cand, pred = classified[det.index], det.pred
            detections.append(
                make_detection(
                    candidates.header, cand.box.center, cand.size_lwh, cand.yaw,
                    pred.class_name, pred.confidence,
                    det_id=str(det.track_id if det.track_id is not None else len(detections)),
                )  # fmt: skip
            )
            records.append(
                DetectionRecord(
                    pred.class_name, pred.confidence, cand.box.center, cand.size_lwh, cand.yaw
                )
            )
        return detections, records, camera_ts

    def report_stats(self) -> None:
        s = self.stats
        if s["frames"] == 0:
            return
        ms = 1000 * s["busy_s"] / s["frames"]
        dropped = self.journal.dropped_frames if self.journal else 0
        self.get_logger().info(
            f"{s['frames'] / 5.0:.1f} FPS in, {ms:.1f} ms/frame (max {1000 / ms:.0f} FPS), "
            f"LiDAR-only {s['lidar_only_frames']}, no pose {s['no_pose_frames']}, "
            f"errors {s['errors']}, "
            f"journal dropped {dropped}"
        )
        self.stats = {key: 0 if key != "busy_s" else 0.0 for key in s}

    def destroy_node(self) -> None:
        if self.journal is not None:
            self.journal.close()
        super().destroy_node()


def main() -> None:
    rclpy.init()
    node = InferenceNode()
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
