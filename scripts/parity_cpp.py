"""Python and C++ engines on the same images: same detections?

Runs the C++ binary (cpp/, prints one line per detection) and the Python OnnxYoloDetector with
the same model, threshold and NMS IoU, then matches the detections one to one (same class,
box corners within --px pixels, score within --score). The C++ binary prints integer corners,
so a tolerance of 1-2 px is expected.

    python scripts/parity_cpp.py --bin cpp/build/epa_infer --model models/site11hhrj2v.onnx img1.jpg img2.jpg
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from epa.detector_onnx import OnnxYoloDetector  # noqa: E402

LINE = re.compile(r"^\s+(\S.*?)\s+([0-9.]+)\s+\[(-?\d+) (-?\d+) (-?\d+) (-?\d+)\]\s*$")


def cpp_dets(binary, model, image, conf, iou):
    out = subprocess.run([binary, model, image, "", str(conf), str(iou)],
                         capture_output=True, text=True, check=True).stdout
    dets = []
    for line in out.splitlines():
        m = LINE.match(line)
        if m:
            dets.append({"cls_name": m[1], "score": float(m[2]), "box": [float(m[i]) for i in range(3, 7)]})
    return dets


def compare(py, cc, px, score_tol):
    left = list(cc)
    matched, worst_px, worst_score = 0, 0.0, 0.0
    for d in sorted(py, key=lambda d: -d["score"]):
        best = None
        for c in left:
            if c["cls_name"] != d["cls_name"]:
                continue
            err = max(abs(a - b) for a, b in zip(d["box"], c["box"]))
            if err <= px and abs(c["score"] - d["score"]) <= score_tol and (best is None or err < best[0]):
                best = (err, c)
        if best:
            left.remove(best[1])
            matched += 1
            worst_px = max(worst_px, best[0])
            worst_score = max(worst_score, abs(best[1]["score"] - d["score"]))
    return matched, len(py) - matched, len(left), worst_px, worst_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("images", nargs="+")
    p.add_argument("--bin", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--px", type=float, default=2.0)
    p.add_argument("--score", type=float, default=0.01)
    a = p.parse_args()
    det = OnnxYoloDetector(a.model, conf_thres=a.conf, iou_thres=a.iou)
    tot = [0, 0, 0]
    worst = [0.0, 0.0]
    for img in a.images:
        py = det(cv2.imread(img))
        cc = cpp_dets(a.bin, a.model, img, a.conf, a.iou)
        m, only_py, only_cc, wpx, wsc = compare(py, cc, a.px, a.score)
        tot = [tot[0] + m, tot[1] + only_py, tot[2] + only_cc]
        worst = [max(worst[0], wpx), max(worst[1], wsc)]
        print(f"{Path(img).name}: python {len(py)}  c++ {len(cc)}  matched {m}  "
              f"only python {only_py}  only c++ {only_cc}  max box diff {wpx:.1f} px  max score diff {wsc:.4f}")
    print(f"TOTAL matched {tot[0]}  only python {tot[1]}  only c++ {tot[2]}  "
          f"max box diff {worst[0]:.1f} px  max score diff {worst[1]:.4f}")
    sys.exit(0 if tot[1] == tot[2] == 0 else 1)


if __name__ == "__main__":
    main()
