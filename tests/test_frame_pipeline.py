"""Whole frame without ROS: extraction, image-guided candidates, classification, tracking."""

import numpy as np

from multimodal_transformer.data_pipeline.roi_extraction import ObjectCandidate
from multimodal_transformer.model.frame_pipeline import FramePipeline, resolve_detections
from multimodal_transformer.model.inference_engine import (
    InferenceBackend,
    ObjectClassifier,
    Prediction,
)
from multimodal_transformer.utils.geometry import OrientedBox
from multimodal_transformer.utils.tracking import ClassVotingTracker
from test_image_candidates import box_in_image, person_by_wall

NAMES = ["Car", "Pedestrian", "Cyclist", "Background"]
PARAMS = {
    "roi_extraction": {"lidar_topic": "/ignored", "x_range": [0.0, 40.0]},
    "multimodal_inference": {
        "class_names": NAMES,
        "num_points": 64,
        "intensity_scale": 1.0,
        "min_image_brightness": 15.0,
        "min_points": 5,
        "image_padding": 5,
        "max_batch": 4,
    },
}


class SizeBackend(InferenceBackend):
    """Stands in for the model: a narrow object is a pedestrian, anything else is clutter."""

    def logits(self, batch):
        xy = batch["points"][:, :, :2].numpy()
        narrow = (xy.max(axis=1) - xy.min(axis=1)).max(axis=1) < 1.2
        out = np.zeros((len(narrow), len(NAMES)), dtype=np.float32)
        out[np.arange(len(narrow)), np.where(narrow, 1, 3)] = 10.0
        return out


def make_pipeline(calibration, person, tracker=None, with_detector=True):
    boxes = box_in_image(person, calibration)
    return FramePipeline(
        PARAMS,
        calibration,
        tracker=tracker,
        classifier=ObjectClassifier(SizeBackend(), NAMES),
        detector=(lambda image: boxes) if with_detector else None,
    )


def test_person_by_a_wall_is_published_only_with_image_candidates(kitti_calibration):
    scan, person = person_by_wall(np.random.default_rng(0))
    image = np.full((375, 1242, 3), 128, np.uint8)

    clusters_only = make_pipeline(kitti_calibration, person, with_detector=False)
    detections, _ = clusters_only.run(scan, image)
    assert detections and not [d for d in detections if d.published(0.5)]

    pipeline = make_pipeline(kitti_calibration, person)
    detections, times = pipeline.run(scan, image)
    (shown,) = [d for d in detections if d.published(0.5)]
    assert shown.source == "image" and shown.pred.class_name == "Pedestrian" and shown.in_camera
    np.testing.assert_allclose(shown.box.center[:2], person.center[:2], atol=0.15)
    # The wall cluster that swallowed the person lost to the image-guided candidate.
    assert all(np.linalg.norm(d.box.center[:2] - person.center[:2]) > 0.6 for d in detections[:-1])
    assert set(times) == {"roi_ms", "image_ms", "prep_ms", "model_ms", "total_ms"}
    assert abs(sum(v for k, v in times.items() if k != "total_ms") - times["total_ms"]) < 1e-6

    # Without a camera frame there are no image-guided candidates and no failure.
    detections, _ = pipeline.run(scan, None)
    assert all(d.source == "cluster" for d in detections)


def test_tracker_confirms_the_person_on_the_second_frame(kitti_calibration):
    scan, person = person_by_wall(np.random.default_rng(0))
    image = np.full((375, 1242, 3), 128, np.uint8)
    pipeline = make_pipeline(kitti_calibration, person, ClassVotingTracker(min_hits=2))

    first, _ = pipeline.run(scan, image, np.eye(4))
    assert not [d for d in first if d.published(0.5)]
    second, _ = pipeline.run(scan, image, np.eye(4))
    (shown,) = [d for d in second if d.published(0.5)]
    assert shown.pred.class_name == "Pedestrian"
    assert shown.track_id == next(d.track_id for d in first if d.source == "image")
    assert pipeline.run(np.zeros((0, 4), np.float32), None)[0] == []  # empty scan


def test_resolve_detections_as_in_the_ros_node():
    """Classified candidates arrive as plain boxes (the inference node has no scene)."""

    def candidate(x, y, size, source="cluster"):
        box = OrientedBox.from_lidar((x, y, 0.0), size, 0.0)
        return ObjectCandidate(box, 0.0, np.array(size), np.zeros((0, 4)), source)

    def prediction(name, confidence=0.9):
        probabilities = np.full(len(NAMES), (1 - confidence) / (len(NAMES) - 1))
        probabilities[NAMES.index(name)] = confidence
        return Prediction(NAMES.index(name), name, confidence, probabilities)

    candidates = [
        candidate(10.0, 0.0, (6.0, 0.4, 2.0)),  # wall that swallowed a person
        candidate(20.0, 5.0, (4.0, 1.8, 1.5)),  # car
        candidate(10.2, 0.1, (0.6, 0.6, 1.8), "image"),  # the person, from the image
    ]
    predictions = [prediction("Background"), prediction("Car"), prediction("Pedestrian")]

    resolved = resolve_detections(candidates, predictions, NAMES)
    assert [d.index for d in resolved] == [1, 2]  # the Background cluster lost
    assert all(d.published(0.5) for d in resolved)

    # With a tracker the labels appear on the second frame and keep their track ids; the
    # sensor moved 1 m forward, which the pose compensates.
    tracker = ClassVotingTracker(min_hits=2)
    first = resolve_detections(candidates, predictions, NAMES, tracker=tracker, pose=np.eye(4))
    assert not any(d.published(0.5) for d in first)
    pose = np.eye(4)
    pose[0, 3] = 1.0
    moved = [
        candidate(c.box.center[0] - 1.0, c.box.center[1], c.size_lwh, c.source) for c in candidates
    ]
    second = resolve_detections(moved, predictions, NAMES, tracker=tracker, pose=pose)
    assert [d.pred.class_name for d in second if d.published(0.5)] == ["Car", "Pedestrian"]
    assert [d.track_id for d in second] == [d.track_id for d in first]
