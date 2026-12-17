"""One-to-one greedy matching by the distance between bounding box centroids."""
from collections import deque
from dataclasses import dataclass, field
from math import dist


def center(box):
    x, y, width, height = box
    return x + width / 2, y + height / 2


@dataclass
class Track:
    box: tuple
    missing: int = 0
    trail: deque = field(default_factory=lambda: deque(maxlen=35))


class Tracker:
    def __init__(self, max_distance=55, max_missing=10):
        if max_distance <= 0 or max_missing < 0:
            raise ValueError("Distance must be positive and max_missing nonnegative.")
        self.max_distance, self.max_missing = max_distance, max_missing
        self.next_id = 1
        self.tracks = {}

    def update(self, boxes):
        candidates = sorted(
            (dist(center(track.box), center(box)), track_id, j)
            for track_id, track in self.tracks.items()
            for j, box in enumerate(boxes)
        )
        used_tracks, used_boxes = set(), set()
        for distance, track_id, index in candidates:
            if distance > self.max_distance:
                break
            if track_id in used_tracks or index in used_boxes:
                continue
            self.tracks[track_id].box = boxes[index]
            self.tracks[track_id].missing = 0
            self.tracks[track_id].trail.append(center(boxes[index]))
            used_tracks.add(track_id)
            used_boxes.add(index)
        for track_id in list(self.tracks):
            if track_id not in used_tracks:
                self.tracks[track_id].missing += 1
                if self.tracks[track_id].missing > self.max_missing:
                    del self.tracks[track_id]
        for j, box in enumerate(boxes):
            if j not in used_boxes:
                track = Track(box)
                track.trail.append(center(box))
                self.tracks[self.next_id] = track
                self.next_id += 1
        return {track_id: track for track_id, track in self.tracks.items() if track.missing == 0}
