"""Video-like copies of the training images (JPEG compression, motion blur, low resolution).

    python scripts/make_video_like.py --data datasets/site11hhrj2/data.yaml \\
        --dst datasets/videolike --out-data datasets/site11hhrj2v/data.yaml

Why (measured, results/rj_holdout, model site11hhrj2): the same held-out photos, degraded
with JPEG quality 30 + a 9-pixel motion blur, lose most of their vests:
    orange vests found  70 % -> 35 %,  close-up vests (> 50 % of the image)  85 % -> 70 %.
On a real construction video, close-up orange vests are missed by every model so far.
The training photos are sharp; a video frame is compressed and blurred.

Each training image (all training folders of --data) gets, with probability --share, one
degraded copy: motion blur (kernel 3-15 px, random direction) with p 0.7, a downscale /
upscale (factor 0.4-0.8, like a lower video resolution) with p 0.5, then JPEG quality 15-60.
Boxes do not move, so the labels are copied unchanged. Validation and test are left as they
are. The new data.yaml trains on the original images + the copies; no new source of images,
so no new licence.
"""

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

EXTS = (".jpg", ".jpeg", ".png")


def motion_kernel(size: int, angle: float) -> np.ndarray:
    k = np.zeros((size, size), np.float32)
    k[size // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (size, size))
    return k / max(k.sum(), 1e-6)


def video_like(img: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = img.shape[:2]
    if rng.random() < 0.7:
        size = rng.choice([3, 5, 7, 9, 11, 13, 15])
        img = cv2.filter2D(img, -1, motion_kernel(size, rng.uniform(0, 180)))
    if rng.random() < 0.5:
        f = rng.uniform(0.4, 0.8)
        small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(15, 60)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def as_list(v):
    return v if isinstance(v, list) else [v]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="datasets/site11hhrj2/data.yaml")
    p.add_argument("--dst", default="datasets/videolike")
    p.add_argument("--out-data", default="datasets/site11hhrj2v/data.yaml")
    p.add_argument("--share", type=float, default=0.5, help="share of training images that get a copy")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    data = yaml.safe_load(open(a.data))
    root = Path(data.get("path", "."))
    absol = lambda e: Path(e) if Path(e).is_absolute() else root / e  # noqa: E731
    dst = Path(a.dst).resolve()
    (dst / "images" / "train").mkdir(parents=True, exist_ok=True)
    (dst / "labels" / "train").mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    made = 0
    for k, folder in enumerate(absol(e) for e in as_list(data["train"])):
        labels = Path(str(folder).replace("/images", "/labels"))
        for img_path in sorted(f for f in folder.iterdir() if f.suffix.lower() in EXTS):
            if rng.random() >= a.share:
                continue
            lab = labels / (img_path.stem + ".txt")
            if not lab.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            name = f"vl{k}_{img_path.stem}"
            cv2.imwrite(str(dst / "images" / "train" / f"{name}.jpg"), video_like(img, rng))
            shutil.copyfile(lab, dst / "labels" / "train" / f"{name}.txt")
            made += 1
    print(f"{made} video-like copies -> {dst}")

    out = Path(a.out_data)
    out.parent.mkdir(parents=True, exist_ok=True)
    tr = [str(absol(e)) for e in as_list(data["train"])] + [str(dst / "images" / "train")]
    va = [str(absol(e)) for e in as_list(data["val"])]
    names = data["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    out.write_text(f"path: {out.parent.resolve()}\ntrain: [{', '.join(tr)}]\nval: [{', '.join(va)}]\n"
                   f"test: {absol(data['test'])}\n"
                   "names:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
