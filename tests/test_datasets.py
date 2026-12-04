"""Dataset converters (no download needed)."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace as D

spec = importlib.util.spec_from_file_location(
    "pss", Path(__file__).resolve().parents[1] / "scripts" / "prepare_site_safety.py")
pss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pss)


def test_css_classes_mapped_by_name_whatever_the_order():
    names = ["Hardhat", "Mask", "NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person",
             "Safety Cone", "Safety Vest", "machinery", "vehicle"]
    m = pss.css_class_map(names)
    out = {names[i]: pss.NAMES[j] for i, j in m.items()}
    assert out == {"Hardhat": "helmet", "Mask": "mask", "NO-Hardhat": "no_helmet",
                   "NO-Mask": "no_mask", "NO-Safety Vest": "no_vest", "Person": "person",
                   "Safety Vest": "vest", "Safety Cone": "safety_cone",
                   "machinery": "machinery", "vehicle": "vehicle"}
    assert pss.css_class_map({0: "person", 1: "hardhat"}) == {0: 0, 1: 1}


def test_open_images_conversion():
    dets = [D(label="Sun hat", bounding_box=[0.4, 0.1, 0.2, 0.1]),
            D(label="Woman", bounding_box=[0.3, 0.1, 0.4, 0.8]),
            D(label="Person", bounding_box=[0.3, 0.1, 0.4, 0.8]),      # same body twice
            D(label="Person", bounding_box=[0.0, 0.0, 1.0, 1.0], IsGroupOf=True),
            D(label="Dog", bounding_box=[0.0, 0.5, 0.2, 0.2])]
    lines = pss.oi_yolo_lines(dets)
    assert [l.split()[0] for l in lines] == ["7", "0"]
    lines = pss.oi_yolo_lines(dets + [D(label="Car", bounding_box=[.5, .5, .3, .2]),
                                      D(label="Vehicle", bounding_box=[.5, .5, .3, .2])])
    assert [l.split()[0] for l in lines] == ["7", "0", "9"]          # one vehicle, not two
    assert lines[0] == "7 0.500000 0.150000 0.200000 0.100000"


def test_open_images_skips_ambiguous_helmets_and_images_without_headwear():
    assert pss.oi_yolo_lines([D(label="Hat", bounding_box=[0, 0, .1, .1]),
                              D(label="Helmet", bounding_box=[.5, 0, .1, .1])]) is None
    assert pss.oi_yolo_lines([D(label="Man", bounding_box=[0, 0, .5, .9])]) is None


def test_css_export_layout(tmp_path):
    root = tmp_path / "css"
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        (root / split / "images" / "a.jpg").write_bytes(b"x")
        (root / split / "labels" / "a.txt").write_text(
            "5 0.5 0.5 0.2 0.6\n6 0.5 0.5 0.1 0.1\n0 0.5 0.2 0.05 0.05\n0 0.1 0.1 0.2 0.1 0.3 0.3\n")
    (root / "data.yaml").write_text("names: ['Hardhat', 'Mask', 'NO-Hardhat', 'NO-Mask', "
                                    "'NO-Safety Vest', 'Person', 'Safety Cone', 'Safety Vest', "
                                    "'machinery', 'vehicle']\n")
    pss.convert_css(root, tmp_path / "out")
    lbl = (tmp_path / "out" / "labels" / "val" / "css_a.txt").read_text().splitlines()
    assert lbl == ["0 0.5 0.5 0.2 0.6", "10 0.5 0.5 0.1 0.1",       # person, cone
                   "1 0.5 0.2 0.05 0.05"]                          # polygon line dropped


def test_vest_ground_truth_with_and_without_a_no_vest_class():
    spec2 = importlib.util.spec_from_file_location(
        "ev", Path(__file__).resolve().parents[1] / "scripts" / "eval_safety.py")
    ev = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ev)
    persons = [[0, 0, 100, 300], [200, 0, 300, 300], [400, 0, 500, 300]]
    labels = [("vest", [10, 80, 90, 180]), ("no_vest", [210, 80, 290, 180])]
    assert ev.gt_vest(labels, persons, explicit_no_vest=True) == ["vest", "no_vest", "unlabelled"]
    assert ev.gt_vest(labels, persons, explicit_no_vest=False) == ["vest", "no_vest", "no_vest"]
    _, st = ev.gt_status([("person", [0, 0, 100, 300]), ("other_headwear", [30, 0, 70, 30])])
    assert st == ["other_headwear"]


def test_css_kaggle_layout_without_data_yaml(tmp_path):
    root = tmp_path / "download" / "css-data"
    (root / "train" / "images").mkdir(parents=True)
    (root / "train" / "labels").mkdir(parents=True)
    (root / "train" / "images" / "b.jpg").write_bytes(b"x")
    (root / "train" / "labels" / "b.txt").write_text("7 0.5 0.5 0.3 0.3\n")   # Safety Vest
    pss.convert_css(tmp_path / "download", tmp_path / "out")
    assert (tmp_path / "out" / "labels" / "train" / "css_b.txt").read_text() == "3 0.5 0.5 0.3 0.3"


def test_mask_ground_truth():
    spec2 = importlib.util.spec_from_file_location(
        "ev2", Path(__file__).resolve().parents[1] / "scripts" / "eval_safety.py")
    ev = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(ev)
    persons = [[0, 0, 100, 300], [200, 0, 300, 300]]
    assert ev.gt_mask([("no_mask", [30, 20, 70, 60])], persons) == ["no_mask", "unlabelled"]


def test_reflective_merge_drops_model_errors_on_labelled_ppe():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_reflective import merge, map_names
    gt = [(1, [10, 10, 30, 25]), (3, [5, 30, 40, 70])]                   # helmet, vest (dataset)
    pred = [(7, 0.9, [12, 12, 28, 28]),        # cloth under the hard hat -> dropped
            (4, 0.8, [6, 31, 39, 69]),         # orange vest called no_vest -> dropped
            (3, 0.9, [50, 30, 80, 70]),        # model's own vest -> never used
            (0, 0.35, [0, 0, 45, 100]),        # person at 0.35 -> kept (person threshold 0.3)
            (4, 0.7, [100, 30, 140, 70]),      # no_vest on another, unlabelled worker -> kept
            (8, 0.4, [200, 0, 300, 100])]      # machine below 0.5 -> dropped
    out = merge(gt, pred)
    assert sorted(c for c, _ in out) == [0, 1, 3, 4]
    assert [b for c, b in out if c == 4] == [[100, 30, 140, 70]]
    assert map_names(["Safety-Helmet", "Reflective-Jacket"]) == {0: 1, 1: 3}


def test_reflective_image_kept_only_if_every_ppe_is_on_a_person():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from prepare_reflective import covered
    gt = [(1, [10, 10, 30, 25]), (3, [100, 30, 140, 70])]
    assert covered(gt, [[0, 0, 45, 100], [90, 0, 150, 120]])
    assert not covered(gt, [[0, 0, 45, 100]])          # the second worker was missed


def test_degrade_keeps_the_image_shape():
    import numpy as np
    from ppe_color_stats import degrade
    img = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype("uint8")
    out = degrade(img, "jpeg:30,blur:9")
    assert out.shape == img.shape and not np.array_equal(out, img)
    assert degrade(img, None) is img


def test_video_like_copies_and_data_yaml(tmp_path):
    import subprocess
    import sys
    import numpy as np
    import cv2
    import yaml
    src = tmp_path / "ds"
    for split in ("train", "val"):
        (src / "images" / split).mkdir(parents=True)
        (src / "labels" / split).mkdir(parents=True)
        for i in range(4):
            cv2.imwrite(str(src / "images" / split / f"{i}.jpg"),
                        (np.random.default_rng(i).random((64, 96, 3)) * 255).astype("uint8"))
            (src / "labels" / split / f"{i}.txt").write_text("3 0.5 0.5 0.2 0.3\n")
    (src / "data.yaml").write_text(f"path: {src}\ntrain: images/train\nval: images/val\n"
                                   "test: images/val\nnames:\n  0: person\n  3: vest\n")
    script = Path(__file__).resolve().parents[1] / "scripts" / "make_video_like.py"
    subprocess.run([sys.executable, str(script), "--data", str(src / "data.yaml"), "--dst",
                    str(tmp_path / "vl"), "--out-data", str(tmp_path / "out" / "data.yaml"),
                    "--share", "1.0"], check=True, capture_output=True)
    copies = sorted((tmp_path / "vl" / "images" / "train").glob("*.jpg"))
    assert len(copies) == 4
    assert (tmp_path / "vl" / "labels" / "train" / (copies[0].stem + ".txt")).read_text() == "3 0.5 0.5 0.2 0.3\n"
    out = yaml.safe_load(open(tmp_path / "out" / "data.yaml"))
    assert len(out["train"]) == 2 and len(out["val"]) == 1        # copies in train only
