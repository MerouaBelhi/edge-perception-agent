"""Colour of the vests and hard hats in a YOLO dataset: is a colour missing from training?

    python scripts/ppe_color_stats.py --data datasets/site11hh/data.yaml
    python scripts/ppe_color_stats.py --data datasets/site11hh/data.yaml --save results/color_samples
    # recall per colour: is each labelled vest / hard hat found by the model?
    python scripts/ppe_color_stats.py --data datasets/site11hh/data.yaml --splits val test \
        --model models/site11hh_v2.onnx

For each labelled `vest` and `helmet` box, the dominant colour of its saturated pixels
is classified (HSV hue): orange, yellow / lime (hi-vis yellow-green), red, blue, white,
other. Prints the counts per split, and optionally saves sample crops per colour so the
classification can be checked by eye.
"""

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

EXTS = (".jpg", ".jpeg", ".png")


def colour_name(crop: np.ndarray) -> str:
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].ravel(), hsv[..., 1].ravel(), hsv[..., 2].ravel()
    bright = v > 60
    if bright.sum() < 10:
        return "other"
    sat = bright & (s > 90)
    if sat.mean() < 0.15:                       # mostly unsaturated
        return "white" if np.median(v[bright]) > 170 else "other"
    hue = np.median(h[sat])                     # OpenCV hue: 0-179
    if hue < 8 or hue >= 165:
        return "red"
    if hue < 19:
        return "orange"
    if hue < 45:
        return "yellow/lime"
    if hue < 90:
        return "green"
    if hue < 130:
        return "blue"
    return "other"


SIZES = ((0.10, "<10% of image height"), (0.25, "10-25%"), (0.50, "25-50%"), (9.0, ">50% (close-up)"))


def size_name(h: float) -> str:
    return next(name for top, name in SIZES if h < top)


def degrade(img: np.ndarray, spec: str | None) -> np.ndarray:
    """Video-like degradations: 'jpeg:Q' (compression) and 'blur:K' (horizontal motion blur)."""
    for part in (spec or "").split(","):
        if not part:
            continue
        kind, val = part.split(":")
        val = int(val)
        if kind == "blur" and val > 1:
            k = np.zeros((val, val), np.float32)
            k[val // 2, :] = 1.0 / val
            img = cv2.filter2D(img, -1, k)
        elif kind == "jpeg":
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, val])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            raise SystemExit(f"unknown degradation {part!r}")
    return img


def image_for(label: Path) -> Path | None:
    stem = label.with_suffix("")
    img_dir = Path(str(stem.parent).replace("/labels", "/images"))
    for e in EXTS:
        p = img_dir / (stem.name + e)
        if p.exists():
            return p
    return None


def label_dirs(data: dict, split: str) -> list[Path]:
    root = Path(data.get("path", "."))
    entries = data.get(split) or []
    entries = entries if isinstance(entries, list) else [entries]
    out = []
    for e in entries:
        p = Path(e)
        p = p if p.is_absolute() else root / p
        out.append(Path(str(p).replace("/images", "/labels")))
    return out


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--classes", nargs="+", default=["vest", "helmet"])
    a.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    a.add_argument("--max", type=int, default=4000, help="boxes per class and split (random sample)")
    a.add_argument("--save", default=None, help="folder for sample crops per colour")
    a.add_argument("--model", default=None,
                   help="ONNX model: also report, per colour, the share of labelled boxes it finds "
                        "(same class, IoU >= 0.5, score >= --conf) and what it predicts otherwise")
    a.add_argument("--conf", type=float, default=0.3)
    a.add_argument("--by-size", action="store_true",
                   help="with --model: group by box height / image height instead of colour "
                        "(is a close-up item missed more than a distant one?)")
    a.add_argument("--degrade", default=None,
                   help="with --model: degrade the image before detection, like a video frame, e.g. "
                        "'jpeg:30', 'blur:9' (horizontal motion blur, kernel size) or 'jpeg:30,blur:9'. "
                        "Colours are still read on the original image, so the groups do not change")
    a = a.parse_args()

    data = yaml.safe_load(open(a.data))
    names = data["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    ids = {i: n for i, n in names.items() if n in a.classes}
    rng = random.Random(0)
    samples = defaultdict(list)
    det = None
    if a.model:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from epa.detector_onnx import OnnxYoloDetector
        from epa.safety import iou
        det = OnnxYoloDetector(a.model, conf_thres=min(a.conf, 0.1))
    pred_cache = {}

    for split in a.splits:
        boxes = []
        for d in label_dirs(data, split):
            for lab in d.glob("*.txt"):
                for line in lab.read_text().splitlines():
                    parts = line.split()
                    if parts and int(parts[0]) in ids:
                        boxes.append((lab, int(parts[0]), list(map(float, parts[1:5]))))
        rng.shuffle(boxes)
        counts = {n: Counter() for n in ids.values()}
        found = {n: Counter() for n in ids.values()}
        instead = {n: defaultdict(Counter) for n in ids.values()}
        taken = Counter()
        for lab, c, (cx, cy, w, h) in boxes:
            name = ids[c]
            if taken[name] >= a.max:
                continue
            img_path = image_for(lab)
            img = cv2.imread(str(img_path)) if img_path else None
            if img is None:
                continue
            H, W = img.shape[:2]
            # central part of the box: less background, more of the item itself
            x1, x2 = int((cx - w * 0.3) * W), int((cx + w * 0.3) * W)
            y1, y2 = int((cy - h * 0.3) * H), int((cy + h * 0.3) * H)
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size == 0 or min(crop.shape[:2]) < 4:
                continue
            col = size_name(h) if a.by_size else colour_name(crop)
            counts[name][col] += 1
            if det is not None:
                if img_path not in pred_cache:
                    pred_cache[img_path] = det(degrade(img, a.degrade))
                gt = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                best = max(((iou(gt, d["box"]), d) for d in pred_cache[img_path]
                            if d["cls_name"] != "person"), default=(0, None), key=lambda x: x[0])
                ok = [d for d in pred_cache[img_path] if d["cls_name"] == name and d["score"] >= a.conf
                      and iou(gt, d["box"]) >= 0.5]
                if ok:
                    found[name][col] += 1
                else:
                    other = best[1]["cls_name"] if best[1] is not None and best[0] >= 0.3 else "nothing"
                    if other == name:
                        other = f"{name} (score < {a.conf})"
                    instead[name][col][other] += 1
            taken[name] += 1
            if a.save and len(samples[(name, col)]) < 24:
                samples[(name, col)].append(cv2.resize(crop, (64, 64)))
        for name, cnt in counts.items():
            n = sum(cnt.values())
            if n:
                parts = ", ".join(f"{k} {v / n:.0%}" for k, v in cnt.most_common())
                print(f"{split:5s} {name:7s} ({n} boxes): {parts}")
                if det is not None:
                    for col, k in cnt.most_common():
                        miss = ", ".join(f"{o} {m}" for o, m in instead[name][col].most_common(3))
                        print(f"        {col:12s} found {found[name][col]:4d}/{k:<4d} "
                              f"({found[name][col] / k:.0%})" + (f"   missed as: {miss}" if miss else ""))

    if a.save:
        out = Path(a.save)
        out.mkdir(parents=True, exist_ok=True)
        for (name, col), crops in samples.items():
            rows = [np.hstack(crops[i:i + 8] + [np.zeros_like(crops[0])] * (8 - len(crops[i:i + 8])))
                    for i in range(0, len(crops), 8)]
            cv2.imwrite(str(out / f"{name}_{col.replace('/', '-')}.jpg"), np.vstack(rows))
        print(f"sample crops -> {out}/")


if __name__ == "__main__":
    main()
