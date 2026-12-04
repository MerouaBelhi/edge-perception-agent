"""Why is a vest / hard hat missed on a video? Run the detector on chosen frames,
as they are and with simple changes, and compare the scores.

    python scripts/probe_frames.py results/pexels_site.mp4 --times 13 89 91 --out results/probe

Variants per frame:
    original
    white_balance   gray-world colour correction (removes a warm / yellow grading)
    half_size       frame downscaled 2x (a close-up worker becomes medium-sized)
Prints every vest / no_vest / helmet / no_helmet / other_headwear box with its score,
and saves the annotated variants side by side.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epa.detector_onnx import OnnxYoloDetector  # noqa: E402

KEEP = ("vest", "no_vest", "helmet", "no_helmet", "other_headwear")
COL = {"vest": (0, 200, 0), "no_vest": (0, 0, 255), "helmet": (0, 200, 0),
       "no_helmet": (0, 0, 255), "other_headwear": (255, 0, 255)}


def white_balance(img):
    f = img.astype(np.float32)
    mean = f.reshape(-1, 3).mean(0)
    return np.clip(f * (mean.mean() / np.maximum(mean, 1)), 0, 255).astype(np.uint8)


def variants(img):
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    canvas = np.zeros_like(img)
    canvas[h // 4:h // 4 + small.shape[0], w // 4:w // 4 + small.shape[1]] = small
    return {"original": img, "white_balance": white_balance(img), "half_size": canvas}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video")
    p.add_argument("--times", type=float, nargs="+", required=True, help="seconds")
    p.add_argument("--model", default="models/site11hh_v2.onnx")
    p.add_argument("--conf", type=float, default=0.1)
    p.add_argument("--out", default="results/probe")
    a = p.parse_args()

    det = OnnxYoloDetector(a.model, conf_thres=a.conf)
    cap = cv2.VideoCapture(a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in a.times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, frame = cap.read()
        if not ok:
            print(f"t={t}: cannot read")
            continue
        panels = []
        for name, img in variants(frame).items():
            dets = [d for d in det(img) if d["cls_name"] in KEEP]
            dets.sort(key=lambda d: (d["cls_name"], -d["score"]))
            print(f"t={t:5.1f} {name:13s} " + (", ".join(f"{d['cls_name']} {d['score']:.2f}" for d in dets)
                                               or "nothing"))
            pic = img.copy()
            for d in dets:
                x1, y1, x2, y2 = map(int, d["box"])
                cv2.rectangle(pic, (x1, y1), (x2, y2), COL[d["cls_name"]], 2)
                cv2.putText(pic, f"{d['cls_name']} {d['score']:.2f}", (x1, max(14, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COL[d["cls_name"]], 1, cv2.LINE_AA)
            cv2.putText(pic, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(cv2.resize(pic, (640, int(640 * pic.shape[0] / pic.shape[1]))))
        cv2.imwrite(str(out / f"probe_{t:05.1f}.jpg"), np.hstack(panels))
    print(f"images -> {out}/")


if __name__ == "__main__":
    main()
