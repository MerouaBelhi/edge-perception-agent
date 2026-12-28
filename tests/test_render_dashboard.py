"""The dashboard renderer re-draws a run's decisions; it must not need the detector."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import render_dashboard as rd  # noqa: E402


def _run(tmp_path, n=30, fps=10, size=(320, 180)):
    video = tmp_path / "v.mp4"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(n):
        w.write(np.full((size[1], size[0], 3), 90, np.uint8))
    w.release()
    run = tmp_path / "run"
    run.mkdir()
    with open(run / "tracks.jsonl", "w") as f:
        for i in range(n):
            st = "no_vest" if i >= 15 else "unknown"
            f.write(json.dumps({"frame": i, "t": i / fps, "tracks": [
                {"id": 7, "class": "person", "score": 0.9, "box": [100, 40, 160, 170], "ppe": "helmet", "vest": st},
                {"id": 9, "class": "person", "score": 0.9, "box": [200, 40, 250, 170], "ppe": "other_headwear",
                 "vest": "no_vest"}]}) + "\n")
    viol = [{"id": 1, "frame": 20, "t": 2.0, "t_start": 1.0, "track_id": 7, "rule": "vest_required",
             "missing": "vest", "box": [100, 40, 160, 170], "evidence_type": "inferred_from_absence"},
            {"id": 2, "frame": 21, "t": 2.1, "t_start": 1.1, "track_id": 9, "rule": "helmet_required",
             "missing": "helmet", "headwear": "other_headwear", "box": [200, 40, 250, 170],
             "evidence_type": "detected_other_headwear"}]
    (run / "violations.jsonl").write_text("".join(json.dumps(v) + "\n" for v in viol))
    (run / "summary.json").write_text(json.dumps({"source": str(video), "frames": n, "duration_s": n / fps}))
    return run


def test_kind_of():
    assert rd.kind_of({"rule": "helmet_required", "missing": "helmet", "headwear": "other_headwear"}) == "other_headwear"
    assert rd.kind_of({"rule": "vest_required", "missing": "vest"}) == "no_vest"
    assert rd.kind_of({"rule": "machine_proximity"}) == "machine"


def test_console_preview(tmp_path):
    run = _run(tmp_path)
    rd.render(run, tmp_path / "c.mp4", frames="2.5")
    img = cv2.imread(str(tmp_path / "c_2.5.png"))
    assert img.shape == (720, 1280, 3)


def test_overlay_preview_and_segments(tmp_path):
    run = _run(tmp_path)
    rd.render(run, tmp_path / "o.mp4", layout="overlay", width=640, frames="2.5")
    assert cv2.imread(str(tmp_path / "o_2.5.png")).shape[1] == 640


def test_shown_filters_counts(tmp_path):
    d = rd.Dashboard(640, 360, 3.0, [{"t": 1.0, "rule": "vest_required", "missing": "vest", "track_id": 1},
                                    {"t": 2.5, "rule": "vest_required", "missing": "vest", "track_id": 2}])
    d.shown = lambda t: t < 2.0
    assert [v["track_id"] for v in d.viol if d.shown(v["t"])] == [1]


def test_blur_faces_keeps_helmet_and_changes_face():
    img = np.zeros((200, 200, 3), np.uint8)
    img[20:40, 80:120] = (0, 220, 255)                     # helmet
    img[40:70, 85:115] = np.random.default_rng(0).integers(0, 255, (30, 30, 3), dtype=np.uint8)  # face
    before = img.copy()
    rd.blur_faces(img, [{"class": "helmet", "box": [80, 20, 120, 40]}], 1.0, 1.0)
    assert np.array_equal(img[22:32, 85:115], before[22:32, 85:115])   # top of the helmet untouched
    assert not np.array_equal(img[45:65, 90:110], before[45:65, 90:110])  # face changed


def test_guard_box_on_a_tracked_worker_is_skipped():
    class G(rd.PrivacyGuard):
        def __init__(self):
            self.recent = []

        def persons(self, img):
            return [{"class": "person", "box": [80, 20, 120, 190]}]
    img = np.full((200, 200, 3), 128, np.uint8)
    img[30:60, 90:110] = np.random.default_rng(1).integers(0, 255, (30, 20, 3), dtype=np.uint8)
    a = img.copy()
    rd.blur_all(a, [{"class": "person", "box": [80, 20, 120, 190]}], 1.0, 1.0, guard=G())
    b = img.copy()
    rd.blur_all(b, [{"class": "person", "box": [80, 20, 120, 190]}], 1.0, 1.0, guard=None)
    assert np.array_equal(a, b)          # same result: the guard added nothing for a tracked worker


def test_guard_blurs_an_untracked_bystander_and_holds_him():
    class G(rd.PrivacyGuard):
        def __init__(self):
            self.recent, self.calls = [], 0

        def persons(self, img):
            self.calls += 1
            return [{"class": "person", "box": [100, 50, 160, 150]}] if self.calls == 1 else []
    g = G()
    img = np.zeros((200, 200, 3), np.uint8)
    img[60:100, 110:150] = np.random.default_rng(2).integers(0, 255, (40, 40, 3), dtype=np.uint8)
    for k in range(2):                                   # seen once, still blurred on the next frame
        a = img.copy()
        rd.blur_all(a, [], 1.0, 1.0, guard=g)
        assert not np.array_equal(a[65:95, 115:145], img[65:95, 115:145])
