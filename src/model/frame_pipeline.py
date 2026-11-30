"""The whole pipeline for one frame, without ROS: scan + image -> classified objects.

One implementation of the frame logic for every non-ROS entry point (replay of KITTI raw
drives, live demos): candidate extraction, optional image-guided candidates, cropping,
batched classification, removal of duplicates and optional tracking with class voting.

    pipeline = FramePipeline(params, calibration, image_candidates=True, tracker=tracker)
    objects, times = pipeline.run(scan, image_rgb, pose)

``params`` are the node parameters of ``config/ros2_pipeline.yaml`` (sections
``roi_extraction`` and ``multimodal_inference``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from multimodal_transformer.data_pipeline.image_candidates import (
    PersonDetector,
    duplicate_losers,
    frustum_candidates,
)
from multimodal_transformer.data_pipeline.image_cropper import box_to_image_roi, crop_image
from multimodal_transformer.data_pipeline.lidar_cropper import crop_points_in_boxes
from multimodal_transformer.data_pipeline.normalization import PointCloudNormalizer
from multimodal_transformer.data_pipeline.roi_extraction import (
    ObjectCandidate,
    RoiConfig,
    RoiExtractor,
)
from multimodal_transformer.data_pipeline.sample_builder import (
    MultimodalSampleBuilder,
    build_image_transform,
)
from multimodal_transformer.model.inference_engine import (
    ObjectClassifier,
    Prediction,
    create_backend,
)
from multimodal_transformer.utils.calibration import Calibration
from multimodal_transformer.utils.geometry import OrientedBox
from multimodal_transformer.utils.tracking import ClassVotingTracker

DEFAULT_IMAGE_SHAPE = (375, 1242)  # KITTI; used for the field-of-view test without a camera


@dataclass
class Detection:
    """One classified candidate of the current frame."""

    box: OrientedBox
    pred: Prediction
    in_camera: bool
    source: str = "cluster"  # "image": candidate found through a 2D detection
    confirmed: bool = True  # False while its track is not confirmed by the tracker
    track_id: Optional[int] = None
    index: int = -1  # position of its candidate among the classified ones

    def published(self, min_confidence: float, rejected: Sequence[str] = ("Background",)) -> bool:
        return (
            self.confirmed
            and self.pred.confidence >= min_confidence
            and self.pred.class_name not in rejected
        )


class CandidateClassifier:
    """Crops the points and the image patch of every box and classifies them in batches."""

    def __init__(
        self,
        params: Dict,
        calibration: Calibration,
        classifier: Optional[ObjectClassifier] = None,
    ) -> None:
        self.p = params
        self.calibration = calibration
        self.builder = MultimodalSampleBuilder(
            normalizer=PointCloudNormalizer(params["num_points"], params["intensity_scale"]),
            image_transform=build_image_transform(),
            min_image_brightness=params["min_image_brightness"],
        )
        names = list(params["class_names"])
        self.classifier = classifier or ObjectClassifier(create_backend(params, len(names)), names)

    @property
    def class_names(self) -> List[str]:
        return list(self.classifier.class_names)

    def classify(
        self, scan: np.ndarray, boxes: Sequence[OrientedBox], image_rgb: Optional[np.ndarray]
    ) -> Tuple[List[int], List[Prediction], Dict[str, float]]:
        """Classifies ``boxes``.

        Returns:
            The indices of the boxes that hold at least ``min_points`` points, one
            prediction per such box, and the time (s) of sample building and of the model.
        """
        start = time.perf_counter()
        kept: List[int] = []
        patches, clouds = [], []
        for index, (box, points) in enumerate(zip(boxes, crop_points_in_boxes(scan, boxes))):
            if points.shape[0] < self.p["min_points"]:
                continue
            patch = None
            if image_rgb is not None:
                roi = box_to_image_roi(
                    self.calibration.lidar_to_rect(box.corners()),
                    self.calibration,
                    image_rgb.shape[:2],
                    self.p["image_padding"],
                )
                patch = crop_image(image_rgb, roi) if roi else None
            kept.append(index)
            patches.append(patch)
            clouds.append(points)

        predictions: List[Prediction] = []
        model_s = 0.0
        step = self.p["max_batch"]
        for i in range(0, len(clouds), step):
            batch = self.builder.build_batch(patches[i : i + step], clouds[i : i + step])
            t0 = time.perf_counter()
            predictions += self.classifier.predict(batch)
            model_s += time.perf_counter() - t0
        total_s = time.perf_counter() - start
        return kept, predictions, {"prep_s": total_s - model_s, "model_s": model_s}


def resolve_detections(
    candidates: Sequence[ObjectCandidate],
    predictions: Sequence[Prediction],
    class_names: Sequence[str],
    rejected: Sequence[str] = ("Background",),
    tracker: Optional[ClassVotingTracker] = None,
    pose: Optional[np.ndarray] = None,
) -> List[Detection]:
    """Turns classified candidates into the detections of the frame.

    Of an image-guided candidate and a cluster that cover one object, one is kept. With
    a tracker, the per-frame probabilities are replaced by the vote of the track and
    ``confirmed`` tells whether the track may be shown. Shared by the offline pipeline
    and the ROS 2 inference node.

    Args:
        candidates: Classified candidates.
        predictions: One prediction per candidate.
        class_names: Class names in the order of the probabilities.
        rejected: Classes that are not objects.
        tracker: Optional tracker, updated with this frame.
        pose: Sensor pose [4, 4] in a fixed frame for the tracker (optional).
    """
    detections = [
        Detection(cand.box, pred, True, source=cand.source, index=i)
        for i, (cand, pred) in enumerate(zip(candidates, predictions))
    ]
    if any(cand.source == "image" for cand in candidates):
        losers = set(
            duplicate_losers(candidates, [pred.class_name for pred in predictions], rejected)
        )
        detections = [d for d in detections if d.index not in losers]
    if tracker is not None:
        centers = np.array([d.box.center for d in detections]).reshape(-1, 3)
        probabilities = np.array([d.pred.probabilities for d in detections])
        for det, state in zip(detections, tracker.update(centers, probabilities, pose)):
            best = int(np.argmax(state.probabilities))
            det.pred = Prediction(
                best, class_names[best], float(state.probabilities[best]), state.probabilities
            )
            det.confirmed = state.confirmed
            det.track_id = state.track_id
    return detections


class FramePipeline:
    """Candidate extraction, classification and optional tracking for one frame.

    Args:
        params: ``{"roi_extraction": {...}, "multimodal_inference": {...}}``.
        calibration: LiDAR-camera calibration.
        image_candidates: Also look for people in the image (clustering merges a person
            with the wall or pole next to them).
        person_score: Score threshold of the person detector.
        tracker: Links objects between frames and averages their class probabilities.
        classifier: Ready classifier (tests); by default it is built from ``params``.
        detector: Ready 2D detector, a callable ``image_rgb -> boxes [K, 5]``.
    """

    def __init__(
        self,
        params: Dict,
        calibration: Calibration,
        image_candidates: bool = False,
        person_score: float = 0.3,
        tracker: Optional[ClassVotingTracker] = None,
        classifier: Optional[ObjectClassifier] = None,
        detector=None,
    ) -> None:
        roi = {k: v for k, v in params["roi_extraction"].items() if hasattr(RoiConfig, k)}
        roi = {k: tuple(v) if isinstance(v, list) else v for k, v in roi.items()}
        self.extractor = RoiExtractor(RoiConfig(**roi))
        self.p = params["multimodal_inference"]
        self.calibration = calibration
        self.candidates = CandidateClassifier(self.p, calibration, classifier)
        self.class_names = self.candidates.class_names
        self.rejected = tuple(self.p.get("reject_classes", ["Background"]))
        if detector is None and image_candidates:
            detector = PersonDetector(self.p.get("device", "cuda"), person_score)
        self.detector = detector
        self.tracker = tracker

    def in_camera(self, box: OrientedBox, image_shape: Tuple[int, int]) -> bool:
        center = self.calibration.lidar_to_rect(box.center[None])
        if center[0, 2] <= 0.5:
            return False
        uv, _ = self.calibration.rect_to_image(center)
        u, v = uv[0]
        return 0 <= u < image_shape[1] and 0 <= v < image_shape[0]

    def run(
        self,
        scan: np.ndarray,
        image_rgb: Optional[np.ndarray],
        pose: Optional[np.ndarray] = None,
    ) -> Tuple[List[Detection], Dict[str, float]]:
        """Processes one frame.

        Args:
            scan: LiDAR points [N, 4] (x, y, z, intensity).
            image_rgb: Camera frame, or None to classify from LiDAR alone.
            pose: Sensor pose [4, 4] in a fixed frame for the tracker (optional).

        Returns:
            All classified candidates, including Background and low-confidence ones (use
            :meth:`Detection.published` to select what to show), and stage times in ms.
        """
        t0 = time.perf_counter()
        scene = self.extractor.analyse(scan)
        candidates = scene.candidates
        t1 = time.perf_counter()
        if self.detector is not None and image_rgb is not None:
            people = self.detector(image_rgb)
            candidates = candidates + frustum_candidates(scene, people, self.calibration)
        image_s = time.perf_counter() - t1

        kept, predictions, spent = self.candidates.classify(
            scan, [cand.box for cand in candidates], image_rgb
        )
        shape = image_rgb.shape[:2] if image_rgb is not None else DEFAULT_IMAGE_SHAPE
        detections = resolve_detections(
            [candidates[i] for i in kept],
            predictions,
            self.class_names,
            self.rejected,
            self.tracker,
            pose,
        )
        for det in detections:
            det.in_camera = self.in_camera(det.box, shape)
        total_s = time.perf_counter() - t0
        times = {
            "roi_ms": 1000 * (t1 - t0),
            "image_ms": 1000 * image_s,
            "prep_ms": 1000 * (total_s - (t1 - t0) - image_s - spent["model_s"]),
            "model_ms": 1000 * spent["model_s"],
            "total_ms": 1000 * total_s,
        }
        return detections, times
