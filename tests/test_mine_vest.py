"""Vest labels copied along a track (scripts/mine_vest_frames.py), on synthetic frames."""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from mine_vest_frames import labels, mine  # noqa: E402

from epa.safety import SafetyConfig

A = SimpleNamespace(imgsz=960, frame_size=960, anchor_conf=0.6, min_anchors=5, min_share=0.3,
                    max_gap=2.0, every=0.5)


def frames(n, vest_at, x_shift=0, no_vest_at=()):
    out = []
    for f in range(n):
        x = 100 + x_shift * f
        person = [x, 100, x + 100, 400]                    # 300 px tall: can be judged
        dets = [(0, 0.9, person)]
        if f in vest_at:
            dets.append((3, 0.9, [x + 10, 160, x + 90, 280]))
        if f in no_vest_at:
            dets.append((4, 0.9, [x + 10, 160, x + 90, 280]))
        out.append(({1: person}, dets))
    return out


def test_missed_frames_get_the_vest_copied_relative_to_the_worker():
    fr = frames(30, vest_at=set(range(0, 30, 3)), x_shift=2)     # vest found 1 frame in 3
    picked, _ = mine(fr, 10.0, A, SafetyConfig())
    assert picked                                                  # hard frames found
    f = min(picked)
    (tid, box), = picked[f]
    x = 100 + 2 * f
    assert tid == 1 and abs(box[0] - (x + 10)) < 1e-6 and abs(box[2] - (x + 90)) < 1e-6   # moved with him
    assert all(g % 3 for g in picked)                              # only frames where it was missed
    assert all(b - a >= 5 for a, b in zip(sorted(picked), sorted(picked)[1:]))   # one per 0.5 s


def test_track_with_a_confident_no_vest_is_not_used():
    fr = frames(30, vest_at=set(range(0, 30, 3)), no_vest_at={7})
    assert mine(fr, 10.0, A, SafetyConfig())[0] == {}


def test_a_few_stray_vest_detections_do_not_label_a_track():
    fr = frames(60, vest_at={0, 10, 20, 30, 40})                  # 5 of 60 frames: below 30 %
    assert mine(fr, 10.0, A, SafetyConfig())[0] == {}


def test_no_vest_box_on_a_copied_vest_is_dropped():
    vest = [10, 60, 90, 180]
    got = labels([(4, 0.8, vest), (0, 0.9, [0, 0, 100, 300])], [(1, vest)])
    assert (3, vest) in got and all(c != 4 for c, _ in got)
