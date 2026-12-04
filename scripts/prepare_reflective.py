"""Add the Safety Helmet and Reflective Jacket dataset (Kaggle niravnaik, Apache 2.0,
10.5k images, labels: safety helmet, reflective jacket) to the training set.

    python scripts/prepare_reflective.py --src datasets/reflective_jacket/safety-Helmet-Reflective-Jacket \\
        --base datasets/site11hh --dst datasets/site11hhrj --model models/site11hh_v2.onnx

Why: on real construction videos, orange vests worn over long sleeves by workers
close to the camera were not detected at all, and a cloth worn under a hard hat
was taken for `other_headwear`. This dataset has many such workers.

Splits:
    its `test` split   -> held out, never trained on (results/rj_holdout/, 11-class labels
                          with its own helmet / vest boxes only) for a fair before / after
    its `valid` split  -> --val images added to validation, the rest to training
    its `train` split  -> training

Labels: helmet / vest come from the dataset. Classes it does not label (people,
bare heads, non-work headwear, no-vest, machines...) are pseudo-labelled by the
current model, with two rules that matter here:
    - the model's own helmet / vest boxes are never used (the dataset's are the truth);
    - its no_helmet / other_headwear / no_vest boxes are dropped when they overlap a
      labelled helmet / vest: exactly the errors this data is meant to correct
      (a scarf under a hard hat, an orange vest called "no vest").

People are not labelled either. A first version kept the images where the current
model missed workers, and the new model learned those workers as background
(original test: workers with a hard hat not detected 20 of 101; external test 560 -> 606).
So an image is now kept only if every labelled helmet / vest lies inside a
pseudo-labelled person (default; --keep-uncovered turns it off): no worker is left unlabelled.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from epa.detector_onnx import OnnxYoloDetector  # noqa: E402
from epa.safety import iou  # noqa: E402
from prepare_hardhat import NAMES, yolo_lines  # noqa: E402

HELMET, NO_HELMET, VEST, NO_VEST, OTHER_HW = 1, 2, 3, 4, 7
HEAD_FAMILY, VEST_FAMILY = {HELMET, NO_HELMET, OTHER_HW}, {VEST, NO_VEST}
PSEUDO_CONF, PERSON_CONF = 0.5, 0.3
EXTS = (".jpg", ".jpeg", ".png")


def map_names(names) -> dict[int, int]:
    """Dataset class id -> our id, by name ('helmet' -> helmet, 'jacket'/'vest' -> vest)."""
    names = names if isinstance(names, dict) else dict(enumerate(names))
    out = {}
    for i, n in names.items():
        low = str(n).lower()
        if "helmet" in low or "hard" in low:
            out[int(i)] = HELMET
        elif "jacket" in low or "vest" in low:
            out[int(i)] = VEST
    if set(out.values()) != {HELMET, VEST}:
        raise SystemExit(f"could not map classes {names} to helmet / vest")
    return out


def overlaps(box, others, thr=0.3) -> bool:
    """IoU above thr, or box mostly inside one of the others (a head box inside a helmet box)."""
    for o in others:
        if iou(box, o) > thr:
            return True
        ix = max(0.0, min(box[2], o[2]) - max(box[0], o[0]))
        iy = max(0.0, min(box[3], o[3]) - max(box[1], o[1]))
        area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
        if ix * iy / area > 0.6:
            return True
    return False


def merge(gt, pred, person_conf=PERSON_CONF, pseudo_conf=PSEUDO_CONF):
    """gt: [(cls, xyxy)] helmet / vest only; pred: [(cls, score, xyxy)] -> [(cls, xyxy)]."""
    out = list(gt)
    helmets = [b for c, b in gt if c == HELMET]
    vests = [b for c, b in gt if c == VEST]
    for c, s, b in pred:
        if c in (HELMET, VEST):
            continue                                       # the dataset's labels decide
        if s < (person_conf if c == 0 else pseudo_conf):
            continue
        if c in HEAD_FAMILY and overlaps(b, helmets):
            continue                                       # e.g. a cloth under a hard hat
        if c in VEST_FAMILY and overlaps(b, vests):
            continue                                       # e.g. an orange vest called no_vest
        out.append((c, b))
    return out


def covered(gt, people) -> bool:
    """Every labelled helmet / vest has its centre inside a person box."""
    for _, b in gt:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if not any(q[0] <= cx <= q[2] and q[1] <= cy <= q[3] for q in people):
            return False
    return True


def read_gt(label: Path, mapping, W, H):
    out = []
    if label.exists():
        for line in label.read_text().splitlines():
            p = line.split()
            if len(p) >= 5 and int(p[0]) in mapping:
                cx, cy, w, h = map(float, p[1:5])
                out.append((mapping[int(p[0])], [(cx - w / 2) * W, (cy - h / 2) * H,
                                                 (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


def images(split_dir: Path):
    return sorted(f for f in (split_dir / "images").iterdir() if f.suffix.lower() in EXTS)


def write(img_path: Path, boxes, W, H, dst: Path, split: str):
    (dst / "images" / split).mkdir(parents=True, exist_ok=True)
    (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
    name = f"rj_{img_path.parent.parent.name}_{img_path.name}"   # source split in the name: no clashes
    link = dst / "images" / split / name
    if not link.exists():
        link.symlink_to(img_path.resolve())
    lines = yolo_lines(boxes, W, H)
    (dst / "labels" / split / (Path(name).stem + ".txt")).write_text("\n".join(lines))
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default="datasets/reflective_jacket/safety-Helmet-Reflective-Jacket")
    p.add_argument("--base", default="datasets/site11hh", help="current training set (its data.yaml)")
    p.add_argument("--dst", default="datasets/site11hhrj")
    p.add_argument("--holdout-dst", default="results/rj_holdout")
    p.add_argument("--model", default="models/site11hh_v2.onnx", help="for pseudo-labels")
    p.add_argument("--val", type=int, default=300, help="images of its valid split added to validation")
    p.add_argument("--max-train", type=int, default=0, help="limit training images (0 = all)")
    p.add_argument("--person-conf", type=float, default=PERSON_CONF)
    p.add_argument("--keep-uncovered", action="store_true",
                   help="also keep images with a helmet / vest outside every detected person")
    a = p.parse_args()

    src = Path(a.src)
    mapping = map_names(yaml.safe_load(open(src / "data.yaml"))["names"])
    print("class mapping:", mapping)

    # held-out test set: dataset labels only (no pseudo-labels), used for before / after
    hold = Path(a.holdout_dst).resolve()
    n_hold = 0
    for f in images(src / "test"):
        img = cv2.imread(str(f))
        if img is None:
            continue
        H, W = img.shape[:2]
        write(f, read_gt(src / "test" / "labels" / (f.stem + ".txt"), mapping, W, H), W, H, hold, "test")
        n_hold += 1
    (hold / "data.yaml").write_text(f"path: {hold}\ntest: images/test\nnames:\n"
                                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print(f"held out: {n_hold} images -> {hold} (never trained on)")

    det = OnnxYoloDetector(a.model, conf_thres=min(0.25, a.person_conf))
    if list(det.class_names) != NAMES:
        raise SystemExit(f"{a.model} classes {det.class_names} != {NAMES}")
    valid = images(src / "valid")
    random.Random(0).shuffle(valid)
    train = images(src / "train") + valid[a.val:]
    random.Random(1).shuffle(train)
    if a.max_train:
        train = train[:a.max_train]
    dst = Path(a.dst).resolve()
    for split, sel in (("val", valid[:a.val]), ("train", train)):
        counts = [0] * len(NAMES)
        kept = skipped = 0
        for f in sel:
            img = cv2.imread(str(f))
            if img is None:
                continue
            H, W = img.shape[:2]
            label = f.parent.parent / "labels" / (f.stem + ".txt")
            pred = [(NAMES.index(d["cls_name"]), d["score"], d["box"]) for d in det(img)]
            gt = read_gt(label, mapping, W, H)
            people = [b for c, s, b in pred if c == 0 and s >= a.person_conf]
            if not a.keep_uncovered and not covered(gt, people):
                skipped += 1
                continue
            kept += 1
            for line in write(f, merge(gt, pred, person_conf=a.person_conf), W, H, dst, split):
                counts[int(line.split()[0])] += 1
        print(split, f"{kept} images kept, {skipped} skipped (a helmet / vest outside every detected person)",
              {n: c for n, c in zip(NAMES, counts) if c})

    base = yaml.safe_load(open(Path(a.base) / "data.yaml"))
    as_list = lambda v: v if isinstance(v, list) else [v]  # noqa: E731
    root = Path(base.get("path", "."))
    absol = lambda e: str(e if Path(e).is_absolute() else root / e)  # noqa: E731
    tr = [absol(e) for e in as_list(base["train"])] + [str(dst / "images/train")]
    va = [absol(e) for e in as_list(base["val"])] + [str(dst / "images/val")]
    (dst / "data.yaml").write_text(
        f"path: {dst}\ntrain: [{', '.join(tr)}]\nval: [{', '.join(va)}]\n"
        f"test: {absol(base['test'])}\n"
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print(f"wrote {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
