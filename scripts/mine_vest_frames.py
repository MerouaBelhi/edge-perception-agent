"""Hard video frames for the vest, labelled by tracking (no manual labelling).

    python scripts/mine_vest_frames.py results/train_vids/*.mp4 --model models/site11hhrj2.onnx \\
        --out datasets/vidmine --review results/vidmine_review

Why: on a real construction video, orange vests of workers close to the camera are
missed in many frames (false "no vest"), although the same model finds 85 % of close-up
vests in photos. The detector lacks video frames: motion blur, compression, bent workers.

Idea: ByteTrack follows each worker. When his vest is found with a high score in some
frames, he wears it in the frames in between too. The frames where it was missed are the
hard examples; the vest box is copied from the nearest confident frame, in coordinates
relative to the worker's box (so it follows him as he moves / bends).

A track is used only if
    - the vest was found with score >= --anchor-conf in >= --min-anchors frames, and in
      >= --min-share of the frames where the torso was visible (one stray detection on a
      worker without vest must not label his whole track);
    - no frame of the track has a confident no_vest box (>= --anchor-conf) on the torso.
A missed frame is labelled only if a confident frame of the same track is at most
--max-gap seconds away, and at most one frame per track every --every seconds is kept.

Other classes are pseudo-labelled by the model (score >= 0.5, people >= 0.3), as in
prepare_reflective.py; its no_vest boxes overlapping a copied vest are dropped.
--review saves each kept frame with the copied vest boxes drawn, to check them by eye
BEFORE training.

Never mine the evaluation videos (results/pexels/): the before / after would be unfair.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from epa.safety import SafetyConfig, iou, torso_region  # noqa: E402
from prepare_hardhat import NAMES, yolo_lines  # noqa: E402

PERSON, VEST, NO_VEST = 0, 3, 4


def rel(box, ref):
    """box in coordinates relative to ref (0..1 inside ref)."""
    w, h = ref[2] - ref[0], ref[3] - ref[1]
    return [(box[0] - ref[0]) / w, (box[1] - ref[1]) / h, (box[2] - ref[0]) / w, (box[3] - ref[1]) / h]


def unrel(r, ref):
    w, h = ref[2] - ref[0], ref[3] - ref[1]
    return [ref[0] + r[0] * w, ref[1] + r[1] * h, ref[0] + r[2] * w, ref[1] + r[3] * h]


def on_torso(det_box, person_box, cfg) -> bool:
    cx, cy = (det_box[0] + det_box[2]) / 2, (det_box[1] + det_box[3]) / 2
    r = torso_region(person_box, cfg)
    wide = (det_box[2] - det_box[0]) >= cfg.min_vest_width * (person_box[2] - person_box[0])
    return r[0] <= cx <= r[2] and r[1] <= cy <= r[3] and wide


def scan(video, model, a, cfg):
    """One pass: per frame, persons (track id, box) and all other detections."""
    frames = []
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok or (a.max_seconds and i >= a.max_seconds * fps):
            break
        res = model.track(frame, persist=True, tracker="bytetrack.yaml", conf=0.1,
                          imgsz=a.imgsz, verbose=False)[0]
        persons, dets = {}, []
        for b, c, s, t in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(),
                              res.boxes.conf.tolist(),
                              (res.boxes.id.tolist() if res.boxes.id is not None else [None] * len(res.boxes))):
            c = int(c)
            if c == PERSON and t is not None and s >= a.person_conf:
                persons[int(t)] = b
            dets.append((c, s, b))
        frames.append((persons, dets))
        i += 1
    cap.release()
    model.predictor.trackers[0].reset()          # next video starts with fresh ids
    return frames, fps


def mine(frames, fps, a, cfg):
    """{frame index: [(track id, vest box)]} for frames where a worn vest was missed."""
    anchors = defaultdict(dict)        # tid -> {frame: vest box relative to the person}
    seen = defaultdict(set)            # tid -> frames with the person tall enough to judge
    bad = set()                        # tracks with a confident no_vest
    weak = defaultdict(set)            # tid -> frames with some vest box (low score): not "missed"
    for f, (persons, dets) in enumerate(frames):
        for tid, pb in persons.items():
            if (pb[3] - pb[1]) * a.imgsz / a.frame_size < cfg.min_person_height:
                continue
            seen[tid].add(f)
            for c, s, b in dets:
                if c not in (VEST, NO_VEST) or not on_torso(b, pb, cfg):
                    continue
                if c == NO_VEST and s >= a.anchor_conf:
                    bad.add(tid)
                elif c == VEST and s >= a.anchor_conf:
                    anchors[tid][f] = rel(b, pb)
                elif c == VEST:
                    weak[tid].add(f)
    out = defaultdict(list)
    max_gap, every = round(a.max_gap * fps), max(1, round(a.every * fps))
    for tid, anc in anchors.items():
        if tid in bad or len(anc) < a.min_anchors or len(anc) < a.min_share * len(seen[tid]):
            continue
        last = -every
        for f in sorted(seen[tid] - set(anc) - weak[tid]):
            near = min(anc, key=lambda g: abs(g - f))
            if abs(near - f) > max_gap or f - last < every:
                continue
            out[f].append((tid, unrel(anc[near], frames[f][0][tid])))
            last = f
    return out, {"tracks with a vest": len(anchors), "used": sum(
        1 for t, anc in anchors.items() if t not in bad and len(anc) >= a.min_anchors
        and len(anc) >= a.min_share * len(seen[t]))}


def labels(dets, copied):
    out = [(VEST, b) for _, b in copied]
    vests = [b for _, b in copied]
    for c, s, b in dets:
        if s < (0.3 if c == PERSON else 0.5):
            continue
        if c == VEST and any(iou(b, v) > 0.3 for v in vests):
            continue                                   # the copied box is already there
        if c == NO_VEST and any(iou(b, v) > 0.3 for v in vests):
            continue                                   # the error this data corrects
        out.append((c, b))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("videos", nargs="+")
    p.add_argument("--model", default="models/site11hhrj2.onnx")
    p.add_argument("--out", default="datasets/vidmine")
    p.add_argument("--review", default=None, help="folder for frames with the copied vests drawn")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument("--person-conf", type=float, default=0.3)
    p.add_argument("--anchor-conf", type=float, default=0.6)
    p.add_argument("--min-anchors", type=int, default=5)
    p.add_argument("--min-share", type=float, default=0.3)
    p.add_argument("--max-gap", type=float, default=2.0, help="seconds to the nearest confident frame")
    p.add_argument("--every", type=float, default=0.5, help="at most one frame per track every ... s")
    p.add_argument("--max-seconds", type=float, default=0)
    a = p.parse_args()

    from ultralytics import YOLO
    cfg = SafetyConfig()
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    review = Path(a.review) if a.review else None
    if review:
        review.mkdir(parents=True, exist_ok=True)
    total = 0
    for v in a.videos:
        model = YOLO(a.model, task="detect")
        if list(model.names.values()) != NAMES:
            raise SystemExit(f"{a.model} classes {list(model.names.values())} != {NAMES}")
        cap = cv2.VideoCapture(v)
        a.frame_size = max(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        frames, fps = scan(v, model, a, cfg)
        picked, stats = mine(frames, fps, a, cfg)
        cap = cv2.VideoCapture(v)
        for f in sorted(picked):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if not ok:
                continue
            H, W = img.shape[:2]
            name = f"{Path(v).stem}_{f:06d}"
            cv2.imwrite(str(out / "images" / f"{name}.jpg"), img)
            (out / "labels" / f"{name}.txt").write_text(
                "\n".join(yolo_lines(labels(frames[f][1], picked[f]), W, H)))
            if review:
                pic = img.copy()
                for tid, b in picked[f]:
                    cv2.rectangle(pic, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
                    cv2.putText(pic, f"vest (copied) #{tid}", (int(b[0]), max(20, int(b[1]) - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imwrite(str(review / f"{name}.jpg"), cv2.resize(pic, (960, int(960 * H / W))))
        cap.release()
        n = sum(len(x) for x in picked.values())
        total += len(picked)
        print(f"{Path(v).name}: {len(frames)} frames, {stats}, {len(picked)} frames kept, {n} vests copied")
    print(f"{total} frames -> {out}/" + (f", review images -> {review}/" if review else ""))


if __name__ == "__main__":
    main()
