"""Classical motion tracking with optional ORB target matching."""
import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from tracker import Tracker


class Motion:
    def __init__(self, learning_rate=.02, min_area=420):
        if not 0 <= learning_rate <= 1 or min_area <= 0:
            raise ValueError("Learning rate must be in [0, 1] and minimum area positive.")
        self.rate, self.min_area = learning_rate, min_area
        self.background = cv2.createBackgroundSubtractorMOG2(history=250, varThreshold=24, detectShadows=True)
        self.open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def boxes(self, frame):
        mask = self.background.apply(frame, learningRate=self.rate)
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.close_kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return sorted(cv2.boundingRect(contour) for contour in contours
                      if self.min_area <= cv2.contourArea(contour) < frame.shape[0] * frame.shape[1] * .68)


class Target:
    def __init__(self, image):
        self.orb = cv2.ORB_create(nfeatures=950, edgeThreshold=9, patchSize=19, fastThreshold=12)
        self.points, self.descriptors = self.orb.detectAndCompute(image, None)
        if self.descriptors is None or len(self.points) < 10:
            raise ValueError("The target image needs at least ten ORB features.")
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

    def detect(self, frame):
        points, descriptors = self.orb.detectAndCompute(frame, None)
        if descriptors is None or len(descriptors) < 2:
            return 0, 0, False
        pairs = self.matcher.knnMatch(self.descriptors, descriptors, k=2)
        good = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < .75 * pair[1].distance]
        if len(good) < 6:
            return len(good), 0, False
        source = np.float32([self.points[m.queryIdx].pt for m in good])
        destination = np.float32([points[m.trainIdx].pt for m in good])
        matrix, mask = cv2.findHomography(source, destination, cv2.RANSAC, 4)
        inliers = int(mask.sum()) if matrix is not None and mask is not None else 0
        return len(good), inliers, inliers >= 6 and inliers / len(good) >= .55


def overlay(frame, tracks, fps, target_found):
    for ident, track in tracks.items():
        x, y, width, height = track.box
        color = ((ident * 61) % 160 + 70, (ident * 77) % 160 + 70, (ident * 43) % 160 + 70)
        cv2.rectangle(frame, (x, y), (x + width, y + height), color, 2)
        cv2.putText(frame, f"ID {ident}", (x, max(13, y-5)), cv2.FONT_HERSHEY_SIMPLEX, .48, color, 1)
        if len(track.trail) > 1:
            cv2.polylines(frame, [np.asarray(track.trail, dtype=np.int32)], False, color, 2)
    cv2.putText(frame, f"FPS {fps:.1f}", (14, 25), cv2.FONT_HERSHEY_SIMPLEX, .63, (235,235,235), 2)
    if target_found:
        cv2.putText(frame, "TARGET DETECTED", (14, 50), cv2.FONT_HERSHEY_SIMPLEX, .63, (30,240,250), 2)
    return frame


def stream(source, target, output, gui, rate, min_area, snapshots, max_frames=None):
    detection, tracker = Motion(rate, min_area), Tracker()
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise OSError(f"Cannot open {source}")
    writer, paused, count, speed = None, False, 0, 0.
    try:
        while True:
            if not paused:
                start = perf_counter()
                ok, frame = capture.read()
                if not ok:
                    break
                count += 1
                found = target.detect(frame)[2] if target else False
                tracks = tracker.update(detection.boxes(frame))
                instantaneous = 1 / max(perf_counter() - start, 1e-6)
                speed = instantaneous if not speed else .92 * speed + .08 * instantaneous
                frame = overlay(frame, tracks, speed, found)
                if output is not None:
                    if writer is None:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        video_fps = capture.get(cv2.CAP_PROP_FPS)
                        writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 video_fps if video_fps > 0 else 25., frame.shape[1::-1])
                        if not writer.isOpened():
                            raise OSError(f"Cannot write video: {output}")
                    writer.write(frame)
            if gui:
                cv2.imshow("Motion tracker", frame)
                key = cv2.waitKey(30 if paused else 1) & 255
                if key in (ord("q"), 27):
                    break
                if key == ord("p"):
                    paused = not paused
                if key == ord("s"):
                    snapshots.mkdir(parents=True, exist_ok=True)
                    path = snapshots / f"frame-{count:06d}.png"
                    if not cv2.imwrite(str(path), frame):
                        raise OSError(f"Cannot save {path}")
            if max_frames is not None and count >= max_frames:
                break
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if gui:
            cv2.destroyAllWindows()
    if not count:
        raise ValueError("The video contained no readable frames.")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--video", type=Path)
    sources.add_argument("--camera", type=int)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--rate", type=float, default=.02)
    parser.add_argument("--min-area", type=float, default=420)
    parser.add_argument("--snapshots", type=Path, default=Path("outputs/snapshots"))
    parser.add_argument("--max-frames", type=int)
    args = parser.parse_args()
    if args.headless and args.output is None:
        parser.error("--headless requires --output")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be positive")
    try:
        target = None
        if args.target:
            image = cv2.imread(str(args.target))
            if image is None:
                raise OSError(f"Cannot read target {args.target}")
            target = Target(image)
        count = stream(str(args.video) if args.video else args.camera, target, args.output, not args.headless,
                       args.rate, args.min_area, args.snapshots, args.max_frames)
        print(f"Processed {count} frames")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
