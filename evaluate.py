"""Controlled video fixtures, event-based tracking scores, and ORB stress tests."""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from tracker import Tracker
from video_tracker import Motion, Target, overlay

WIDTH, HEIGHT, FPS, FRAMES, WARMUP = 480, 270, 25, 60, 30
TRIALS = {"single": 10, "overlap": 10, "stop": 5, "light": 5}
RATES = (.005, .02, .08)


def background():
    rng = np.random.default_rng(52)
    gray = np.clip(rng.normal(75, 4, (HEIGHT, WIDTH)), 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def target_art():
    rng = np.random.default_rng(42)
    image = np.full((132, 132, 3), 228, np.uint8)
    cv2.rectangle(image, (5, 5), (126, 126), (60, 60, 60), 2)
    for _ in range(39):
        x, y = rng.integers(12, 119, 2)
        cv2.circle(image, (int(x), int(y)), int(rng.integers(2, 6)),
                   tuple(map(int, rng.integers(0, 105, 3))), -1)
    cv2.putText(image, "A32", (21, 82), cv2.FONT_HERSHEY_SIMPLEX, 1., (0, 0, 0), 2)
    return image


def intersection(a, b):
    x,y,w,h = a
    xx,yy,ww,hh = b
    return max(0, min(x+w,xx+ww)-max(x,xx))*max(0, min(y+h,yy+hh)-max(y,yy))


def fixture_frame(scene, condition, trial, step, props):
    frame = scene.copy()
    if step < 3:
        return frame, {}
    offset = (trial * 7) % 30
    width, height = 57, 55
    progress = (step - 3) / (FRAMES - 4)
    if condition == "stop":
        progress = (min(step, 20) - 3 + max(step-44, 0)) / (FRAMES-28)
    x = 26 + int(376 * progress)
    direction = -1 if trial % 2 else 1
    if direction == -1:
        x = WIDTH - width - x
    y = 85 + offset
    boxes = {"A": (x, y, width, height)}
    if condition == "overlap":
        boxes["B"] = (WIDTH-width-x, y+(trial % 3)*8+4, width, height)
    if condition == "light" and 20 <= step <= 40:
        frame = cv2.convertScaleAbs(frame, alpha=1.14, beta=54)
    for ident,(x,y,w,h) in boxes.items():
        prop = props[ident]
        if condition == "light" and 20 <= step <= 40:
            prop = cv2.convertScaleAbs(prop, alpha=1.14, beta=32)
        frame[y:y+h,x:x+w] = prop
    return frame, boxes


def matches(boxes, tracks, occluded):
    candidates = []
    for name,a in boxes.items():
        if name in occluded:
            continue
        for ident,track in tracks.items():
            b=track.box
            common=intersection(a,b)
            overlap=common/(a[2]*a[3]+b[2]*b[3]-common)
            if overlap >= .2:
                candidates.append((overlap,name,ident))
    assigned, used = {}, set()
    for _,name,ident in sorted(candidates,reverse=True):
        if name not in assigned and ident not in used:
            assigned[name], used = ident, used | {ident}
    return assigned


def event_summary(observations):
    switches, failures, occlusion_frames, empty_frames = 0,0,0,0
    for history in observations.values():
        stable, pending, streak, missing = None,None,0,0
        for ident in history:
            if ident == "occluded":
                occlusion_frames += 1
                missing, pending, streak = 0,None,0
                continue
            if ident is None:
                empty_frames += 1
                missing += 1
                failures += int(missing == 10)
                pending, streak = None,0
                continue
            missing = 0
            if ident != pending:
                pending, streak = ident,0
            streak += 1
            if streak == 5 and stable != ident:
                switches += int(stable is not None)
                stable = ident
    return switches, failures, occlusion_frames, empty_frames


def assess_motion(out, target_artwork, *, rates=RATES, trials_by_condition=TRIALS,
                  max_distance=55, save_demo=True):
    rng = np.random.default_rng(9)
    scene = background()
    props = {"A": cv2.resize(target_artwork,(57,55),interpolation=cv2.INTER_AREA),
             "B": rng.integers(140,255,(55,57,3),dtype=np.uint8)}
    cases, montage = [], {}
    for rate in rates:
        for condition, trials in trials_by_condition.items():
            detector = Motion(rate)
            for _ in range(WARMUP):
                detector.boxes(scene)
            writer = None
            if save_demo and rate == .02:
                writer = cv2.VideoWriter(str(out/f"{condition}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                                         FPS,(WIDTH,HEIGHT))
                if not writer.isOpened():
                    raise OSError(f"Cannot write {condition}.mp4")
                for _ in range(WARMUP):
                    writer.write(scene)
            try:
                for trial in range(trials):
                    tracker = Tracker(max_distance=max_distance)
                    duration = FRAMES if trials == 10 else FRAMES*2
                    observations = {"A": [], "B": []} if condition == "overlap" else {"A": []}
                    for step in range(duration):
                        # 5-trial clips retain the same 24s duration with half-speed event motion.
                        phase = step if duration == FRAMES else step // 2
                        frame, truth = fixture_frame(scene,condition,trial,phase,props)
                        tracked = tracker.update(detector.boxes(frame))
                        hidden = set()
                        if "B" in truth and intersection(truth["A"],truth["B"]) >= .5 * truth["A"][2] * truth["A"][3]:
                            hidden.add("A")
                        assigned = matches(truth,tracked,hidden)
                        for name in truth:
                            observations[name].append("occluded" if name in hidden else assigned.get(name))
                        if writer is not None:
                            writer.write(frame)
                            if trial == 0 and phase in (12, 29, 46) and (condition, phase) not in montage:
                                audit = overlay(frame.copy(),tracked,FPS,False)
                                for name,(x,y,w,h) in truth.items():
                                    cv2.rectangle(audit,(x,y),(x+w,y+h),(180,180,180),1)
                                    cv2.putText(audit,name,(x,y+h+13),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,230,230),1)
                                montage[condition,phase] = audit
                    switches, failures, hidden, missing = event_summary(observations)
                    start = WARMUP + trial * duration
                    cases.append(dict(clip=f"{condition}.mp4", condition=condition, trial=trial+1,
                                      learning_rate=rate, first_frame=start, last_frame=start+duration-1,
                                      id_switches=switches, failures=failures, occlusion_frames=hidden,
                                      missed_visible_frames=missing))
            finally:
                if writer is not None:
                    writer.release()
    if save_demo:
        grid = np.vstack([np.hstack([montage[c,p] for p in (12,29,46)]) for c in trials_by_condition])
        cv2.imwrite(str(out/"trial_overlays.png"),grid)
    return cases


def assess_orb(out, artwork):
    target = Target(artwork)
    rows = []
    for condition, angle, covered in (("front",0,0),("rotate30",30,0),("rotate60",60,0),
                                      ("occlude30",0,.3),("occlude50",0,.5)):
        canvas = np.full((260,260,3),60,np.uint8)
        canvas[64:196,64:196] = artwork
        rotation = cv2.getRotationMatrix2D((130,130),angle,1)
        canvas = cv2.warpAffine(canvas,rotation,canvas.shape[1::-1],borderValue=(60,60,60))
        if covered:
            canvas[64:196,64:64+round(132*covered)] = (60,60,60)
        good, inliers, found = target.detect(canvas)
        rows.append(dict(condition=condition,reference_features=len(target.points),
                         ratio_matches=good,inliers=inliers,inlier_rate=inliers/len(target.points), detected=found))
        cv2.imwrite(str(out/f"orb_{condition}.png"),canvas)
    return rows


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    artwork = target_art()
    cv2.imwrite(str(out/"target.png"),artwork)
    cases = assess_motion(out,artwork)
    summary = {}
    for rate in RATES:
        summary[str(rate)] = {}
        for condition in TRIALS:
            rows = [r for r in cases if r["learning_rate"]==rate and r["condition"]==condition]
            summary[str(rate)][condition] = dict(trials=len(rows), id_switches=sum(r["id_switches"] for r in rows),
                                                 failures=sum(r["failures"] for r in rows),
                                                 failed_trials=sum(bool(r["failures"]) for r in rows),
                                                 occluded_frames=sum(r["occlusion_frames"] for r in rows))
    orb = assess_orb(out,artwork)
    tight_gate = assess_motion(out, artwork, rates=(.02,), trials_by_condition={"overlap": 10},
                               max_distance=12, save_demo=False)
    with (out/"tracking_trials.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(cases[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(cases)
    (out/"metrics.json").write_text(json.dumps({"fps": FPS,"first_scored_frame": WARMUP,
        "clip_seconds": (WARMUP+600)/FPS,"tracking": summary,"orb":orb,
        "overlap_tight_gate": {"distance_pixels": 12, "trials": len(tight_gate),
                               "id_switches": sum(r["id_switches"] for r in tight_gate),
                               "failures": sum(r["failures"] for r in tight_gate)}},indent=2)+"\n")
    print(json.dumps(summary["0.02"],indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=Path("outputs"))
    run(parser.parse_args().output)
