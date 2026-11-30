"""Offline replay of a KITTI raw drive through the real-time pipeline.

Runs, frame by frame, the same steps as the ROS 2 nodes (``roi_extraction`` ->
``multimodal_inference``) with the parameters of ``config/ros2_pipeline.yaml``, but without
ROS, so it works on any machine with the project installed (the frame logic itself is in
``model/frame_pipeline.py``). It measures

* the time of every stage (candidate extraction, sample building, model),
* how many annotated objects (KITTI tracklets) the clustering finds,
* how the found objects are classified, and how many confident labels are given to
  clutter (poles, walls, bushes) that is not an annotated object,

and renders a video: camera view with projected boxes on top, bird's-eye view below
(annotations as thin white boxes, predictions in class colours).

    python -m multimodal_transformer.training.drive_demo \\
        --drive data/kitti_raw/2011_09_26/2011_09_26_drive_0005_sync
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import yaml

from multimodal_transformer.data_pipeline.kitti_raw import KittiRawDrive, Tracklet
from multimodal_transformer.model.frame_pipeline import Detection, FramePipeline
from multimodal_transformer.utils.geometry import OrientedBox, box_edges
from multimodal_transformer.utils.tracking import ClassVotingTracker

CLASSES = ("Car", "Pedestrian", "Cyclist")
# Annotated types the classifier was not trained on; a prediction on them is neither
# right nor a false alarm (e.g. a Van called "Car").
IGNORED_TYPES = ("Van", "Truck", "Tram", "Misc", "Person_sitting")
COLORS_BGR = {"Car": (255, 153, 25), "Pedestrian": (51, 77, 255), "Cyclist": (25, 230, 255)}
WARMUP_FRAMES = 3


@dataclass
class GroundTruth:
    box: OrientedBox
    object_type: str
    num_points: int
    in_camera: bool
    found: bool = False


def ground_truth(
    tracklets: List[Tracklet], frame: int, scan: np.ndarray, pipe: FramePipeline, shape
) -> List[GroundTruth]:
    cfg = pipe.extractor.cfg
    out = []
    for track in tracklets:
        pose = track.pose_at(frame)
        if pose is None:
            continue
        (tx, ty, tz), yaw = pose
        h, w, length = track.size
        box = OrientedBox.from_lidar((tx, ty, tz + h / 2.0), (length, w, h), yaw)
        if not (cfg.x_range[0] <= tx <= cfg.x_range[1] and cfg.y_range[0] <= ty <= cfg.y_range[1]):
            continue
        n = int(box.contains(scan[:, :3]).sum())
        out.append(GroundTruth(box, track.object_type, n, pipe.in_camera(box, shape)))
    return out


def match(detections: List[Detection], gts: List[GroundTruth]) -> List[Optional[str]]:
    """Greedy nearest-centre matching in the ground plane (one detection per object).

    Returns the annotated type of the object matched to every detection (or None) and
    marks the matched objects as found.
    """
    gt_types: List[Optional[str]] = [None] * len(detections)
    pairs = []
    for di, det in enumerate(detections):
        for gi, gt in enumerate(gts):
            dist = np.linalg.norm(det.box.center[:2] - gt.box.center[:2])
            # PCA boxes of half-seen cars are offset from the annotated centre.
            if dist <= max(1.0, gt.box.half_extents[0]):
                pairs.append((dist, di, gi))
    used_d, used_g = set(), set()
    for _, di, gi in sorted(pairs):
        if di in used_d or gi in used_g:
            continue
        used_d.add(di)
        used_g.add(gi)
        gt_types[di] = gts[gi].object_type
        gts[gi].found = True
    return gt_types


# ------------------------------------------------------------------------------ drawing
def draw_camera(image_bgr, detections, calibration, min_conf):
    out = image_bgr.copy()
    for det in detections:
        if not det.published(min_conf) or not det.in_camera:
            continue
        color = COLORS_BGR[det.pred.class_name]
        uv, depth = calibration.lidar_to_image(det.box.corners())
        if np.any(depth <= 0.1):
            continue
        pts = uv.astype(int)
        for a, b in box_edges():
            cv2.line(out, tuple(pts[a]), tuple(pts[b]), color, 2, cv2.LINE_AA)
        x, y = pts[:, 0].min(), max(pts[:, 1].min() - 6, 14)
        label = f"{det.pred.class_name} {det.pred.confidence:.2f}"
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return out


def draw_bev(scan, detections, gts, size, x_max, min_conf):
    w, h = size
    scale = h / x_max  # px per metre
    canvas = np.full((h, w, 3), 18, np.uint8)

    def to_px(xy):
        return np.stack([w / 2 - xy[:, 1] * scale, h - xy[:, 0] * scale], 1).astype(int)

    for r in range(10, int(x_max) + 1, 10):  # range rings
        cv2.circle(canvas, (w // 2, h), int(r * scale), (50, 50, 50), 1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{r} m",
            (w // 2 + 4, h - int(r * scale) - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (90, 90, 90),
            1,
        )
    keep = (scan[:, 0] > 0) & (scan[:, 0] < x_max) & (np.abs(scan[:, 1]) < w / 2 / scale)
    px = to_px(scan[keep, :2])
    shade = np.clip(110 + 60 * scan[keep, 2], 60, 230).astype(np.uint8)
    canvas[np.clip(px[:, 1], 0, h - 1), np.clip(px[:, 0], 0, w - 1)] = shade[:, None]

    for gt in gts:
        poly = to_px(gt.box.corners()[[0, 3, 7, 4], :2])
        cv2.polylines(canvas, [poly], True, (220, 220, 220), 1, cv2.LINE_AA)
    for det in detections:
        if not det.published(min_conf):
            continue
        color = COLORS_BGR[det.pred.class_name]
        poly = to_px(det.box.corners()[[0, 3, 7, 4], :2])
        cv2.polylines(canvas, [poly], True, color, 2, cv2.LINE_AA)
        x, y = poly[:, 0].max() + 3, poly[:, 1].min() + 10
        cv2.putText(
            canvas,
            det.pred.class_name[:3],
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )
    cv2.drawMarker(canvas, (w // 2, h - 4), (0, 200, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
    return canvas


def compose(camera, bev, text_lines):
    frame = np.vstack([camera, bev])
    for i, line in enumerate(text_lines):
        y = camera.shape[0] + 22 + 20 * i
        cv2.putText(
            frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
    return frame


# ----------------------------------------------------------------------------- run/report
def evaluate_drive(args) -> Dict:
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    params = {node: section["ros__parameters"] for node, section in raw.items()}
    inf = params["multimodal_inference"]
    if args.checkpoint:
        inf["checkpoint"] = args.checkpoint
    inf["backend"] = args.backend
    inf["device"] = args.device
    if args.onnx:
        inf["onnx"] = args.onnx
    if args.engine:
        inf["engine"] = args.engine
    if args.num_points:
        inf["num_points"] = args.num_points
    if args.intensity_scale is not None:
        inf["intensity_scale"] = args.intensity_scale
    min_conf = args.min_confidence if args.min_confidence is not None else inf["min_confidence"]

    drive = KittiRawDrive(args.drive)
    tracker = None
    if args.track:
        tracker = ClassVotingTracker(
            min_hits=args.track_min_hits, instant_confidence=args.track_instant
        )
    pipe = FramePipeline(
        params, drive.calibration, args.image_candidates, args.person_score, tracker
    )
    tracklets = drive.tracklets()
    out_dir = Path(args.output_dir) / drive.drive_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    writer = None
    rows = []
    gt_stats = Counter()
    det_stats = Counter()
    confusion = Counter()
    frames = range(len(drive)) if args.max_frames is None else range(args.max_frames)
    for i in frames:
        scan = drive.points(i)
        image_bgr = drive.image_bgr(i)
        image_rgb = None if args.lidar_only else image_bgr[:, :, ::-1].copy()
        pose = drive.lidar_poses[i] if drive.lidar_poses is not None else None
        detections, times = pipe.run(scan, image_rgb, pose)
        gts = ground_truth(tracklets, i, scan, pipe, image_bgr.shape[:2])
        gt_types = match(detections, gts)

        for gt in gts:
            if gt.object_type in CLASSES and gt.in_camera and gt.num_points >= args.min_gt_points:
                gt_stats[(gt.object_type, "total")] += 1
                gt_stats[(gt.object_type, "found")] += gt.found
        for det, gt_type in zip(detections, gt_types):
            if not det.in_camera:
                continue
            confident = det.published(min_conf)
            if gt_type in CLASSES:
                confusion[(gt_type, det.pred.class_name if confident else "dropped")] += 1
            elif gt_type in IGNORED_TYPES:
                det_stats["ignored_type"] += 1
            elif confident:
                det_stats[f"clutter_{det.pred.class_name}"] += 1
            else:
                det_stats["clutter_dropped"] += 1

        published = [d for d in detections if d.published(min_conf)]
        rows.append(
            {
                "frame": i,
                "candidates": len(detections),
                "from_image": sum(d.source == "image" for d in detections),
                "published": len(published),
                **{k: round(v, 2) for k, v in times.items()},
            }
        )

        if not args.no_video:
            recent = [r["total_ms"] for r in rows[max(WARMUP_FRAMES, len(rows) - 10) :]]
            ms = float(np.mean(recent)) if recent else times["total_ms"]
            cam = draw_camera(image_bgr, detections, drive.calibration, min_conf)
            bev = draw_bev(scan, detections, gts, (cam.shape[1], 520), 45.0, min_conf)
            frame = compose(
                cam,
                bev,
                [
                    f"{drive.drive_dir.name}  frame {i + 1}/{len(drive)}",
                    f"{len(detections)} candidates, {len(published)} labelled, {ms:.0f} ms/frame",
                    "white: annotation   blue: Car   red: Pedestrian   yellow: Cyclist",
                ],
            )
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(out_dir / "drive_demo.mp4"), fourcc, args.fps, frame.shape[1::-1]
                )
            writer.write(frame)
            if i in args.snapshots:
                cv2.imwrite(str(out_dir / f"frame_{i:04d}.png"), frame)
    if writer is not None:
        writer.release()

    timed = rows[WARMUP_FRAMES:] or rows
    timing = {
        key: {
            "mean": round(float(np.mean([r[key] for r in timed])), 1),
            "p95": round(float(np.percentile([r[key] for r in timed], 95)), 1),
        }
        for key in ("roi_ms", "image_ms", "prep_ms", "model_ms", "total_ms")
    }
    timing["candidates_mean"] = round(float(np.mean([r["candidates"] for r in rows])), 1)
    timing["from_image_mean"] = round(float(np.mean([r["from_image"] for r in rows])), 2)
    timing["fps"] = round(1000.0 / timing["total_ms"]["mean"], 1)

    recall = {
        c: {
            "objects": gt_stats[(c, "total")],
            "found": gt_stats[(c, "found")],
            "recall": (
                round(gt_stats[(c, "found")] / gt_stats[(c, "total")], 3)
                if gt_stats[(c, "total")]
                else None
            ),
        }
        for c in CLASSES
    }
    matched = sum(v for (g, p), v in confusion.items() if p != "dropped")
    correct = sum(v for (g, p), v in confusion.items() if g == p)
    clutter_labelled = sum(
        v for k, v in det_stats.items() if k.startswith("clutter_") and k != "clutter_dropped"
    )
    summary = {
        "drive": drive.drive_dir.name,
        "frames": len(rows),
        "camera": not args.lidar_only,
        "image_candidates": args.image_candidates,
        "tracking": args.track,
        "backend": f"{args.backend}/{args.device}",
        "min_confidence": min_conf,
        "timing": timing,
        "extraction_recall": recall,
        "classification": {
            "matched_labelled": matched,
            "accuracy": round(correct / matched, 4) if matched else None,
            "confusion": {f"{g}->{p}": v for (g, p), v in sorted(confusion.items())},
        },
        "clutter": {
            "labelled_per_frame": round(clutter_labelled / max(len(rows), 1), 2),
            **dict(sorted(det_stats.items())),
        },
    }
    tag = "lidar_only" if args.lidar_only else "fused"
    (out_dir / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out_dir / f"frames_{tag}.csv", "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for r in rows:
            f.write(",".join(str(v) for v in r.values()) + "\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drive", required=True, help="<raw>/<date>/<date>_drive_XXXX_sync")
    ap.add_argument("--config", default="config/ros2_pipeline.yaml")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--backend", default="torch", choices=["torch", "onnxruntime", "tensorrt"])
    ap.add_argument("--onnx", default=None, help="ONNX model for --backend onnxruntime")
    ap.add_argument("--engine", default=None, help="TensorRT engine for --backend tensorrt")
    ap.add_argument("--num-points", type=int, default=None, help="point tokens per object")
    ap.add_argument(
        "--intensity-scale",
        type=float,
        default=None,
        help="0 for a model trained without LiDAR intensity",
    )
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default="runs/default/drive_demo")
    ap.add_argument("--min-confidence", type=float, default=None)
    ap.add_argument(
        "--min-gt-points",
        type=int,
        default=10,
        help="annotated objects with fewer LiDAR points are not counted",
    )
    ap.add_argument("--lidar-only", action="store_true", help="classify without the camera")
    ap.add_argument(
        "--image-candidates",
        action="store_true",
        help="also take candidates from 2D person detections (frustum points)",
    )
    ap.add_argument(
        "--person-score", type=float, default=0.3, help="score threshold of the 2D detector"
    )
    ap.add_argument("--track", action="store_true", help="track objects and vote for the class")
    ap.add_argument(
        "--track-min-hits", type=int, default=2, help="frames before a track is published"
    )
    ap.add_argument(
        "--track-instant",
        type=float,
        default=None,
        help="publish a new track at once when its class probability reaches this value",
    )
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--snapshots", type=int, nargs="*", default=[20, 60, 100])
    args = ap.parse_args()
    summary = evaluate_drive(args)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
