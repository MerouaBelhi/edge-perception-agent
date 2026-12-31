# Edge Perception Agent

**Real-time worker-safety monitoring for construction sites, built to run on a CPU.** A YOLOv8n detector, multi-object tracking and per-worker decision rules flag missing hard hats, high-visibility vests and masks, non-work headwear (caps, sun hats, bicycle helmets), workers too close to machinery and people inside coned-off areas. Inference runs with ONNX Runtime in Python and C++, with INT8 quantization, and an LLM + vision-language agent answers questions about the video and can check each alert on its evidence image.

![results on real construction video](assets/results_panel.jpg)

*Released model on frames of the real construction test video (none of it was trained on), checking hard hat and vest per tracked worker. Top left: caps and a head scarf are not hard hats (`not a hard hat`), and no vest. Top right: one worker with hard hat and vest (green), the other without a vest, which raises a violation once it has lasted about 1 s (red banner). Bottom left: hard hat and vest (green); the man in coveralls with reflective stripes has no high-visibility vest (red). Bottom right: both workers `OK`; a distant person is grey `?` (too small to judge), not alarmed. Green: everything required is worn. Red: what is missing. Grey `?`: cannot be judged. Frames from [Pexels](https://www.pexels.com/license/) videos by Giovanni Franco ([18689366](https://www.pexels.com/video/18689366/)), Usman AbdulrasheedGambo ([32245123](https://www.pexels.com/video/32245123/)) and Mikael Blomkvist ([8964768](https://www.pexels.com/video/8964768/), [8965526](https://www.pexels.com/video/8965526/)); boxes and labels drawn by this project, faces blurred.*

| Part | What is implemented |
|---|---|
| **Detection** | YOLOv8n fine-tuned on 11 classes: `person`, `helmet`, `no_helmet`, `other_headwear`, `vest`, `no_vest`, `mask`, `no_mask`, `machinery`, `vehicle`, `safety_cone` |
| **Per-worker decisions** | Hard hat / vest / mask attached to the right worker (head, torso and face regions), missing items inferred from a clearly visible body part, temporal voting, `unknown` when the system cannot judge |
| **Hazards** | Worker-machine proximity measured on the ground in person heights, operators in a cab ignored, coned-off areas from the cones' convex hull |
| **Tracking and zones** | ByteTrack IDs, polygon zones that each list the PPE they require, one alert per incident, evidence crops, JSON logs |
| **Evaluation** | Per-worker evaluation (not only mAP), an external dataset with a held-out part, before / after per image, a control training run |
| **Edge deployment** | ONNX export, hand-written pre/post-processing and NMS in Python and C++, static INT8 quantization (1.8× faster, 3.3× smaller; measured, and not released for the current model because it adds false alarms), FastAPI service in Docker without PyTorch |
| **Web platform** | Upload any video in the browser, get an operator console (incident feed, per-worker decision over time) or the annotated video, the violations and their evidence (Gradio) |
| **Scene agent** | LLM with tool calling over the tracker logs + a VLM that can check a violation's evidence crop; runs locally with Ollama |
| **Privacy** | Faces blurred below the headwear (hard hats stay visible) in the platform's videos and evidence crops, including people the run did not track |
| **Quality** | 118 unit tests (detector post-processing, rules, hazards, zones, REST API incl. concurrent requests, agent, dataset scripts, video rendering), C++ build in CI, Python ⇄ C++ parity check |

---

## Results of the released model (`site11hhrj2v`)

YOLOv8n at 960 px. Training data: [Construction Site Safety](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow) (CC BY 4.0) + headwear and vehicle images from [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) + 4.5k images of [Hard Hat Workers](https://huggingface.co/datasets/Voxel51/hard-hat-detection) (CC0) + [Safety Helmet and Reflective Jacket](https://www.kaggle.com/datasets/niravnaik/safety-helmet-and-reflective-jacket) (Apache 2.0), and video-like copies of these images (JPEG compression, motion blur, lower resolution; *Development history*, steps 6–8). Held out and never trained on: 500 Hard Hat Workers images, the 1,575 test images of Safety Helmet and Reflective Jacket, and the real construction video below.

### On real construction video

A 105-second test video joined from eight real construction clips ([Pexels](https://www.pexels.com/license/), used for evaluation only, not trained on and not redistributed here): workers close to the camera and far away, bent over, half hidden, in crowds, under a crane. **Every alert was checked by eye** on its evidence image:

| Same video, same zones | Alerts | Correct | False | Unclear | Correct share |
|---|---:|---:|---:|---:|---:|
| Previous release (`site11hh_v2`, previous rules) | 69 | 40 | 27 | 2 | 58 % |
| **`site11hhrj2v` + current rules** | **38** | **30** | **5** | **3** | **79 %** |

Since this review, step 10 below removed one more alert (38 → 37), whose evidence image shows a worker wearing a hard hat. Of the 5 false alerts above, 2 are "too close to a machine" at a parked crane; on hard hat and vest alone, **3 of 36 alerts are false (27 before)**. The three left are orange vests on workers very close to the camera and partly hidden (behind a plank, inside a trench, bent over). Fewer alerts also means fewer true ones (40 → 30): some came twice for the same worker before, but the drop was not split between duplicates and lost workers, so it is reported as it is.

### On still images

mAP scores boxes; what matters for safety is the decision taken for each worker. `scripts/eval_safety.py` matches the system's people to the labelled ones and compares its decision with the label:

| Test split (Construction Site Safety + Open Images) | Missing item caught ↑ | Missing item called "worn" ↓ | False alarms when worn ↓ | Worn item recognised ↑ |
|---|---:|---:|---:|---:|
| Hard hat (40 bare heads, 101 worn) | 60 % | **0 %** | 3 % | 80 % |
| Hard hat: non-work headwear (191) | 77 % | 2 % | | |
| Vest (87 without, 61 with) | 70 % | **0 %** | **0 %** | 66 % ¹ |
| Mask (69 without, 26 with; never inferred) | 65 % | **0 %** | 0 % | 73 % |

¹ A vest is accepted only when detected with a score ≥ 0.6; below that, the worker is *unknown* (`?`): neither accepted nor alarmed (*Development history*, step 5).

| **External** held-out images: new sites, cameras and people (1995 hard hats, 591 bare heads) | |
|---|---:|
| Bare heads caught ↑ | 69 % |
| Bare heads called "helmet" ↓ | 4 % |
| False alarms on hard hats ↓ | 1 % |
| Hard hats recognised ↑ | 68 % |

| Vests found, by colour (1,575 held-out Safety Helmet and Reflective Jacket images, `scripts/ppe_color_stats.py`) | orange | yellow | red | white | blue |
|---|---:|---:|---:|---:|---:|
| Previous release (`site11hh_v2`) | 29 % | 53 % | 30 % | 34 % | 22 % |
| **`site11hhrj2v`** | **76 %** | **88 %** | **74 %** | **76 %** | **58 %** |

**What the new model costs.** On the original images the previous release stays better on some numbers: bare heads caught (65 % → 60 %), missing masks caught (77 % → 65 %), and on the external images more people go undetected (560 → 609). The new model was chosen for what it fixes on video and on vests, the errors seen on real sites, and the previous release stays available ([Releases](https://github.com/MerouaBelhi/edge-perception-agent/releases), v1.0). The original test split has only two orange vests, so it could not show the vest problem: the colour table and the video did.

Most remaining misses are **people the detector does not find at all** (tight groups, top-down views, people partly hidden or cut off), not wrong decisions. The splits are small (40 bare heads in the test split), so one head moves a percentage by 2.5 points.

---

## How a decision is made

1. **Detect** every frame (11 classes above).
2. **Associate** each PPE box to one tracked person: hard hats and headwear to the **head** region, vests to the **torso**, masks to the **face**. The regions adapt to upper-body close-ups (a box less than twice as tall as it is wide). With workers close together, the nearest region wins and each box is used once. A PPE box must be wide enough for the person (`--min-ppe-width`), so the helmet of a worker standing behind is not given to the one in front.
3. **Infer what is missing.** The `no_helmet` class is weak (mAP50 0.52 for the previous release), so on a **single image** a **missing** hard hat on a **clearly visible** head (person large enough at the detector's resolution, not cut by the image border, not hidden behind someone nearer the camera, no PPE box of any kind on the head) also counts as evidence. The same holds for vests. Masks are never inferred from absence. **On video, a missing hard hat is not inferred** (`--helmet-inference` turns it back on): on the real test video every inferred "no hard hat" was false (a worker bent over, a head behind a plank, a hard hat under a carried cable), while every true one came from a detected bare head or cap, and a video gives the detector many frames to see the head. A worker in `other_headwear` has no hard hat, and the alert says *non-work headwear*, not *no helmet*.
4. **Vote over time.** Per worker, a vote over the last 1.5 s gives `helmet`, `no_helmet` or `unknown` (and the same for vest and mask). A vest does not come off in 1.5 s, so "no vest" needs ≥ 90 % of the window without one. A vest box is trusted only from a score of 0.6: a weaker one never makes the worker `OK`, so a coloured shirt is never accepted as a vest. But it does count against an inferred "no vest": a worker whose vest is seen at 0.3–0.5 in many frames ends `unknown`, not alarmed (*Development history*, step 8).
5. **Apply the zone rule.** Each zone lists what it requires (`configs/site_safety_zones.json`: `"requires": ["helmet", "vest"]`, a paint room adds `"mask"`). A missing item inside such a zone for ≥ 1 s gives **one** violation, re-armed only when the worker leaves or the item is seen again for 2 s.
6. **Save evidence.** The worker's crop goes to `evidence/`, and the violation records how it was decided (`detected` or `inferred_from_absence`). The agent's `inspect_violation` tool asks the vision model to check the crop.

`unknown` (head hidden, too small, turned away) never raises an alert: in a safety system, false alarms make people ignore the alerts. Unknowns are still logged (per-frame status in `tracks.jsonl`) for review.

**Hazards around people** (`--hazards`, `src/epa/hazards.py`):

- `machine_proximity`: a worker closer to a machine or vehicle than one of his own body heights, for ≥ 0.5 s. Measuring in person heights adapts the threshold to the distance from the camera. One camera gives no depth, so the gap is measured *on the ground*: the worker's feet against the machine's lower half (its footprint), so a worker standing far behind a machine, who overlaps it in the image, is not "near". Operators in the cab (feet above the footprint) are ignored, the worker's feet must be visible, and a worker much smaller than the machine's scale is treated as further away. Machines are tracked, so each alert says whether the machine was moving (`--only-moving` keeps only those).
- `cone_area_entry`: cones seen in the last 3 s (cone detections flicker) define an area, their convex hull; a person (or, with `--cone-keep-out vehicle`, a vehicle) inside it for ≥ 0.5 s raises a violation. Cones in a line define no area.
- Limits: distances are approximate (no depth), "moving" comes from image motion (a panning camera makes everything move), and the data has fewer machines and cones than people.

---

## Evaluation on new sites

*This section describes how the previous release, `site11hh_v2`, was built; the current model is fine-tuned from it.*

The test split comes from the same sources as the training data. To measure generalisation, the system was run on Hard Hat Workers (~5k images, mostly Chinese construction and power sites), which no model had seen (`scripts/external_test.py`). It exposed a real weakness: **coloured hard hats (red, blue, purple, pink) were often judged `other_headwear` or `no_helmet`, giving 18 % false alarms.**

Fix (`scripts/prepare_hardhat.py`): 500 images were set aside first and never trained on; the other 4.5k were added to training. That dataset labels only helmets, heads and a few people, so the classes it does not label (vests, machines, unlabelled people) were filled in with the current model's confident predictions; otherwise they would be learned as background. Same 500 held-out images, before / after:

| Held-out external images (1995 hard hats, 591 bare heads) | Before (`site11_960`) | v1 (`site11hh`) | **v2 (`site11hh_v2`)** |
|---|---:|---:|---:|
| Bare heads caught ↑ | 61 % | 67 % | **70 %** |
| Bare heads called "helmet" ↓ | 4 % | 4 % | **3 %** |
| **False alarms on hard hats** ↓ | 18 % | 1 % | **1 %** |
| Hard hats recognised ↑ | 51 % | 66 % | **70 %** |
| Hard hats on people not detected ↓ | 578 | 659 | **560** |
| Heads fixed / broken vs before (`scripts/compare_models.py`) | | 458 / 126 | **518 / 69** |
| Images better / worse / unchanged | | 189 / 45 / 266 | **214 / 25 / 261** |

**v1 fixed the hard hats but lost people.** `scripts/compare_models.py` saves the most improved and the most degraded images automatically, so the review is not cherry-picked. The degraded ones showed one main cause: more workers were not detected at all (578 → 659). v1 added the previous model's people only at confidence ≥ 0.5, so many real people stayed unlabelled and were learned as background. **v2 lowers that threshold to 0.3** (`--person-conf 0.3`), everything else unchanged: missed people drop below the original model (560), and the broken heads fall from 126 to 69. In the reviewed worst v2 cases, no worker with a hard hat was flagged and no bare head was accepted: the remaining regressions are missed people. Part of them are an artefact of the dataset, whose 416 px images are padded with mirrored copies: heads in the mirrored borders count as ground truth.


On the original test split, v2 keeps its behaviour: bare heads called "helmet" 0 %, false alarms on hard hats 2 % (4 % before), hard hats recognised 87 % (83 %), bare heads caught 65 % (68 %). Two costs: 4 of the 191 workers in non-work headwear (2 %) are now accepted as wearing a hard hat (0 before), and the `helmet` *box* mAP50 on the test split fell from 0.96 to 0.84 while the per-worker decisions improved. With 16k extra hard hats in training, the helmet class became more permissive and partly learned the external dataset's box style (see the control experiment below).

**Control experiment: one clean training run.** `site11hh_v2` is the end of a chain of fine-tunings (640 px → 960 px → + external data). To check that the chain does not hide anything, the same final dataset was trained once from the COCO weights for 100 epochs with no early stopping (`site_final`):

| | `site11hh_v2` (previous release) | `site_final` (single run) |
|---|---:|---:|
| External: bare heads caught ↑ | 70 % | **72 %** |
| External: bare heads called "helmet" ↓ | **3 %** | 4 % |
| External: false alarms on hard hats ↓ | 1 % | 1 % |
| External: hard hats recognised ↑ | 70 % | **72 %** |
| External: hard hats on people not detected ↓ | 560 | **538** |
| Test: bare heads called "helmet" ↓ | **0 %** | 2 % (1 of 40) |
| Test: hard hats recognised ↑ | **87 %** | 82 % |
| Test: non-work headwear called "helmet" ↓ | 2 % | **1 %** |
| Test: `helmet` box mAP50 | **0.84** | 0.78 |
| Best validation mAP50 | **0.787** (epoch 38/40) | 0.774 (epoch 97/100) |

The two are close: the single run is slightly better on the external sites and worse on the original data, mostly on the `helmet` box. A likely cause is **box style**: Hard Hat Workers draws helmet boxes differently from Construction Site Safety. With 16k external helmet boxes, the single run learned the external style, while `site11hh_v2`, fine-tuned from a model that already knew the original style, kept it. `site11hh_v2` was kept, being better on the error that matters most: a bare head accepted as a hard hat (0 % on the original test split), and the current model was fine-tuned from it.

### Training diagnostics

**Released model, `site11hhrj2v`:** 40 epochs at 960 px from `site11hh_v2`, best epoch 37 (validation mAP50 0.780, mAP50-95 0.516; its validation split adds 300 Safety Helmet and Reflective Jacket images, so these numbers are not comparable to earlier models). Train and validation losses fall together to the end (val box 1.23 → 1.11, val cls 0.94 → 0.81, val dfl 1.48 → 1.38): no overfitting. Validation mAP dips at epochs 2–4 (0.69 → 0.59) and is back by epoch 9. The step in train cls loss at epoch 31 is mosaic switched off for the last 10 epochs (`close_mosaic`).

![training curves, released model](assets/training/site11hhrj2v_curves.png)

**Previous release, `site11hh_v2`:** 40 epochs at 960 px from `site11_960`, best epoch 38 (validation mAP50 0.787, mAP50-95 0.515; its validation split includes 200 Hard Hat Workers images, so these numbers are not comparable to earlier models). Train and validation losses fall together to the end (val box 1.31 → 1.21, val cls 1.05 → 0.90, val dfl 1.52 → 1.43): no overfitting. The step in train cls loss at epoch 31 is mosaic augmentation switched off for the last 10 epochs (`close_mosaic`), not an anomaly.

![training curves, previous release](assets/training/site11hh_v2_curves.png)

The control run's curves are a clean reference: train and validation losses fall together for 100 epochs, validation box loss is flat from epoch ~85 (converged), and train cls loss drops at epoch 91 when mosaic is switched off.

![training curves, single 100-epoch run](assets/training/site_final_curves.png)

**Ultralytics plots (released model, validation split)**

| Training curves and metrics | Confusion matrix (normalized) |
|---|---|
| ![results](assets/training/results.png) | ![confusion matrix](assets/training/confusion_matrix_normalized.png) |
| ![precision-recall](assets/training/BoxPR_curve.png) | ![F1-confidence](assets/training/BoxF1_curve.png) |

*Drawn by Ultralytics at the end of training, on the **validation** split (all classes mAP50 0.78), which was used to choose the best epoch; the decision tables above use the test split and held-out images instead. **Weakest class: `vehicle`** (mAP50 0.306; all other classes 0.697 or more). Of the true vehicles, 51 % are found as `vehicle`, 34 % are missed and 5 % are taken for `machinery`. Vehicles count only for the "too close to a machine" rule (together with `machinery`, mAP50 0.828) and for `--cone-keep-out vehicle`; the hard hat and vest decisions do not use them. The loss curves above are drawn by `scripts/training_report.py` from the `results.csv` that Ultralytics writes after each epoch.*

Per-epoch tables (box, cls and dfl losses, train and validation, and validation metrics): [`docs/training/site11hhrj2v_epochs.md`](docs/training/site11hhrj2v_epochs.md), [`docs/training/site11hh_v2_epochs.md`](docs/training/site11hh_v2_epochs.md), [`docs/training/site_final_epochs.md`](docs/training/site_final_epochs.md). Interactive: `python scripts/training_report.py --run site11hhrj2v site11hh_v2 site_final --tensorboard && tensorboard --logdir runs/tensorboard`.

---

## Edge deployment: ONNX, INT8 and C++

**On CPU** (the shared server's CPU; 960 px input, hand-written ONNX Runtime pipeline, `scripts/latency_onnx.py`, 100 runs after 10 warm-up runs, all four models measured in the same session):

| Model | Size | Inference | Total | p95 | FPS |
|---|---:|---:|---:|---:|---:|
| `site11hh_v2` FP32 | 13.0 MB | 33.8 ms | 44.7 ms | 45.5 ms | 22.4 |
| `site11hh_v2` INT8 | 3.9 MB | 19.2 ms | 24.0 ms | 24.3 ms | 41.6 |
| **`site11hhrj2v` FP32 (released)** | 13.0 MB | 34.0 ms | 39.4 ms | 40.0 ms | 25.4 |
| `site11hhrj2v` INT8 (not released) | 3.9 MB | 19.0 ms | 22.4 ms | 22.9 ms | 44.6 |

Both models have the same network (YOLOv8n), so the same speed: the new training costs nothing at run time. The totals differ by the pre-processing time on the shared machine, not by the model. **INT8 is 1.8× faster and 3.3× smaller.**

**But INT8 adds false alarms, so the current model is released in FP32 only** (test split, same rules, `scripts/eval_safety.py`):

| | v2 FP32 | v2 INT8 | **rj2v FP32** | rj2v INT8 (50 calibration images) | rj2v INT8 (300) |
|---|---:|---:|---:|---:|---:|
| Bare heads caught ↑ | 65 % | 65 % | 60 % | 57 % | 55 % |
| Bare heads called "helmet" ↓ | 0 % | 0 % | 0 % | 0 % | 2 % |
| **False alarms on hard hats** ↓ | 2 % | 3 % | 3 % | **14 %** | **17 %** |
| Hard hats recognised ↑ | 87 % | 81 % | 80 % | 62 % | 62 % |
| **False alarms on vests** ↓ | 2 % | 7 % | 0 % | 8 % | |
| Vests recognised ↑ | 67 % | 52 % | 66 % | 49 % | |

INT8 hurts the new model far more than the previous one (hard hats recognised 80 % → 62 %, against 87 % → 81 %), and 300 calibration images, half of them video-like, did not help. A worker whose hard hat or vest is not detected on a clearly visible body part becomes a false alarm, which is exactly the error this project works to remove. Next steps: keeping more layers in float (mixed precision), or quantization-aware training. The previous release's INT8 model stays in v1.0, with the costs in the table.

**Engine benchmark** (COCO `yolov8n`, 640 px, batch 1, end-to-end incl. pre/post-processing, `scripts/benchmark.py`):

| CPU: AMD Ryzen 9 7900X | Mean (ms) | p95 (ms) | FPS |
|---|---:|---:|---:|
| PyTorch FP32 (Ultralytics) | 13.4 | 15.3 | 74.4 |
| ONNX Runtime FP32 (hand-written pipeline) | 31.5 | 40.4 | 31.7 |
| **ONNX Runtime INT8 (static PTQ)** | **19.8** | **24.5** | **50.5** |

| GPU: NVIDIA RTX 4090 | Mean (ms) | p95 (ms) | FPS |
|---|---:|---:|---:|
| PyTorch FP32 (Ultralytics) | 3.6 | 4.1 | 280.9 |
| PyTorch FP16 (`half=True`) | 3.6 | 4.0 | 279.8 |

- **INT8 almost halves the ONNX inference time** (24.3 → 13.6 ms) and makes the model 3.4× smaller (12.9 → 3.7 MB).
- **On this 12-core desktop CPU, PyTorch is still faster than the ONNX pipeline.** ONNX's advantage here is deployability (no PyTorch, a C++ runtime, a small model), not raw speed on a large CPU. The real test for INT8 is a small edge CPU (ARM, Jetson), the next step.
- **FP16 gives nothing on the GPU:** at batch 1, YOLOv8n is far too small to keep an RTX 4090 busy; the time goes into pre/post-processing and kernel launches.

**Engineering notes**

1. **INT8 quantization gave zero detections at first.** YOLOv8's output tensor concatenates box coordinates (0–640) with class probabilities (0–1); one INT8 scale for both rounds every score to zero. `scripts/quantize_int8.py` keeps the final 1×1 prediction convolutions and the box decoding in float, while the backbone, neck and head trunk stay INT8.
2. **Per-channel quantization requires opset ≥ 13**: the script upgrades the graph with `onnx.version_converter` first.
3. **OpenCV DNN (4.6) could not import the YOLOv8 head**, so the C++ engine uses the ONNX Runtime C++ API, the same runtime as the Python side, which gives identical results (checked box for box).
4. **Two bugs in my own benchmark.** Ultralytics silently ran on the GPU while ONNX ran on the CPU (3.0 vs 22.3 ms): every row is now pinned to its device. With all backends in one process, PyTorch's CPU thread pool competed with ONNX Runtime's and made its numbers erratic (22–43 ms): each backend now runs in its own process.

---

## Scene agent: ask questions about the video

```bash
python -m epa.agent --run results/site -v \
    -q "Which workers entered the site without a hard hat, and is each alert real?"
```

With `-v`, every tool call is printed: for this question the agent lists the violations (`list_violations`), then sends each one's evidence crop to the vision model (`inspect_violation`).

| Question type | Answered by | Why |
|---|---|---|
| Counts, times, violations, PPE status, track IDs | Tools over the run's logs (`events.jsonl`, `tracks.jsonl`, violations) | Exact numbers from the tracker; the LLM never estimates a count |
| Is the alert real? What is the worker wearing? | `inspect_violation` / `look_at_frame` → vision-language model on the evidence crop or keyframe | The tracker records boxes and classes, not what things look like |

**Tools:** `get_video_summary`, `count_events`, `zone_occupancy`, `objects_at`, `track_history`, `list_violations`, `ppe_status_at`, `inspect_violation`, `look_at_frame`.

- The LLM sees tool results, never raw logs: the context stays small for long videos, and every number in an answer can be traced to a tool call (`-v` prints them).
- The agent is told that alerts inferred from absence (no hard hat or vest found, rather than a bare head detected) most need the VLM check: the VLM looks at the worker itself, which can also catch cases one camera cannot resolve (the helmet of a worker hidden behind another one).
- The client speaks the OpenAI-compatible chat API: a local Ollama server (default, free, offline), vLLM, LM Studio or a hosted API.

---

## Quick start

```bash
git clone https://github.com/MerouaBelhi/edge-perception-agent.git
cd edge-perception-agent
pip install -r requirements.txt
# model file: download site11hhrj2v.onnx from the Releases page into models/

# still images: per-worker decisions drawn on each image
python scripts/detect_images.py --source path/to/images --model models/site11hhrj2v.onnx --out results/images

# video: tracking, zones, PPE rules and hazards
PYTHONPATH=src python -m epa.pipeline --source site.mp4 --model models/site11hhrj2v.onnx --imgsz 960 \
    --zones configs/site_safety_zones.json --safety --hazards --out results/site
#   -> results/site/annotated.mp4, events.jsonl, tracks.jsonl, violations.jsonl, evidence/

# questions about the run (needs Ollama: ollama pull qwen2.5:7b && ollama pull qwen2.5vl:3b)
python -m epa.agent --run results/site
```

**Reproduce the model and the evaluation**

```bash
pip install fiftyone pyyaml
python scripts/prepare_site_safety.py --css datasets/css --dst datasets/site11     # + Open Images
python scripts/train_ppe.py --data datasets/site11/data.yaml --imgsz 640 --name site11
python scripts/train_ppe.py --data datasets/site11/data.yaml --weights models/site11.pt --imgsz 960 --name site11_960
python scripts/prepare_hardhat.py --site datasets/site11 --dst datasets/site11hh \
    --model models/site11_960.onnx --person-conf 0.3                                 # keeps 500 images out
python scripts/train_ppe.py --data datasets/site11hh/data.yaml --weights models/site11_960.pt \
    --imgsz 960 --epochs 40 --name site11hh_v2
python scripts/eval_safety.py --data datasets/site11 --model models/site11hh_v2.onnx --split test
python scripts/external_test.py --model models/site11hh_v2.onnx --holdout results/hardhat_holdout.txt
python scripts/quantize_int8.py --model models/site11hh_v2.onnx --calib datasets/site11/images/val --imgsz 960
# current model: + Safety Helmet and Reflective Jacket, then video-like copies
python scripts/prepare_reflective.py --src datasets/reflective_jacket/safety-Helmet-Reflective-Jacket \
    --base datasets/site11hh --dst datasets/site11hhrj2 --model models/site11hh_v2.onnx
python scripts/make_video_like.py --data datasets/site11hhrj2/data.yaml --dst datasets/videolike \
    --out-data datasets/site11hhrj2v/data.yaml
python scripts/train_ppe.py --data datasets/site11hhrj2v/data.yaml --weights models/site11hh_v2.pt \
    --imgsz 960 --epochs 40 --patience 0 --name site11hhrj2v
python scripts/ppe_color_stats.py --data results/rj_holdout/data.yaml --splits test --classes vest \
    --model models/site11hhrj2v.onnx                       # add --degrade jpeg:30,blur:9 for video-like
```

### Web platform: upload a video, get it analysed

```bash
pip install gradio
python app/web_app.py            # then open http://localhost:7860
python app/web_app.py --port 6123   # on a remote server, through ssh -L 6123:localhost:6123 user@server
```

A page in the browser where any video can be dropped: it runs the full video pipeline (detection, tracking, per-worker decisions with temporal voting, hazards) with one zone covering the whole frame, requiring the items ticked in the form. It returns the annotated video, a table of violations (when, which worker, which rule, and whether the item was detected missing or inferred from a visible body part), the evidence crop of each violation, a summary and the run's JSON files. The length analysed is set in *Settings* (20 s by default, at most 120 s) so that a run on a CPU takes a few minutes; on a CPU, tracking included, expect roughly 5 frames per second (measured on 1080p and 720p clips with the previous release, same network). Checked on clips no model had seen: workers in Canadian-style vests (a dark vest with a reflective X, absent from the training data) were recognised; one false "non-work headwear" alert came from a broom carried next to a dark hard hat, seen from behind.

The result is shown by default as an **operator console**: the video with the same labels as above, a feed of incidents with the worker's crop and how each decision was reached, live counts (in view, OK, alert, `?`), and *decision over time*, which draws for every worker in view his helmet and vest decision over the last 6 s with a marker where the alert was raised, so it is visible that a problem has to hold for about 1 s before an alert. *Result view: Annotated video* gives the plain annotated video instead. **Blur faces** (on by default) blurs every face below the headwear, so hard hats and caps stay visible: the face zone of every tracked worker, plus every person found by a second, generic detector (YOLOv8n COCO, threshold 0.15) used only for privacy, which also catches people the PPE run did not track (behind a wall, far away). It applies to the video and to the evidence crops. The console only re-draws the run's own decisions; the same drawing works on any run folder from the command line:

```bash
python scripts/render_dashboard.py results/site_run --out results/site_run/console.mp4
python scripts/render_dashboard.py results/site_run --out demo.mp4 --segments 16.2-27.8,57.8-66
```

### C++ inference engine

```bash
# ONNX Runtime release: https://github.com/microsoft/onnxruntime/releases
export ONNXRUNTIME_DIR=/path/to/onnxruntime-linux-x64-<version>
cmake -S cpp -B cpp/build && cmake --build cpp/build -j
./cpp/build/epa_infer models/site11hhrj2v.onnx path/to/site.jpg results/cpp_site.jpg
./cpp/build/epa_infer models/site11hhrj2v.onnx path/to/site.mp4 results/cpp_site.mp4
```

The engine reads the input size and class names from the ONNX file, so the same binary runs any of the models. It checks the tensor types (float32) and the output shape, and refuses a model without class names unless it has exactly the 80 COCO classes (same rule in Python): a custom model read with COCO names would silently turn class 1 into "bicycle".

**Python and C++ give the same detections** (`scripts/parity_cpp.py`): on 12 images (COCO `yolov8n`, conf 0.3), 23 of 23 detections matched one to one, none missing on either side, boxes within 1 px (the binary prints integer corners) and scores within 0.005 (printed with 2 decimals).

```bash
python scripts/parity_cpp.py --bin cpp/build/epa_infer --model models/site11hhrj2v.onnx path/to/*.jpg
``` Windows (Visual Studio 2022): install the *Desktop development with C++* workload, OpenCV and ONNX Runtime, then `cmake -S cpp -B cpp/build -DOpenCV_DIR=C:/opencv/build -DONNXRUNTIME_DIR=C:/onnxruntime/<version>` and `cmake --build cpp/build --config Release`. The build copies `onnxruntime.dll` next to the `.exe`, because Windows ships an older one in System32 that would otherwise be loaded and fail.

### REST API (Docker)

A web service that checks an image sent over HTTP, so other programs (a camera, a phone app, a site dashboard) can use the system without Python or PyTorch. Put a model in `models/` first (`site11hhrj2v.onnx` from the Releases page), then:

```bash
docker build -t edge-perception-agent .
docker run -p 8000:8000 edge-perception-agent
curl -F file=@path/to/site.jpg "localhost:8000/detect?conf=0.3"
curl -F file=@path/to/site.jpg localhost:8000/detect/annotated -o out.jpg            # decisions drawn
curl -F file=@path/to/site.jpg "localhost:8000/detect/annotated?view=boxes" -o boxes.jpg # raw boxes
```

`/detect` returns JSON: one entry per worker with the decision (`hard_hat`, `vest`, and a label such as `OK`, `no vest`, `? vest`), plus every raw detection and the time per stage. `/detect/annotated` returns the image with each worker's decision drawn, the same single-image rules as `scripts/detect_images.py` (`view=boxes`: the raw detector boxes instead). Tracking, voting over time and zones need a video, so they stay in the video pipeline. Open `http://localhost:8000` for interactive docs where an image can be sent from the browser.

The endpoints run in FastAPI's thread pool, so inference does not block the server, and the threshold is passed to each inference call rather than set on the shared detector, so concurrent requests with different `conf` values never mix (tested with 24 concurrent requests). Uploads above 20 MB or images with a side above 8000 px are refused with 413 (`EPA_MAX_UPLOAD_MB`, `EPA_MAX_SIDE_PX`). The service has no authentication or rate limiting: for use beyond a local network, put it behind a gateway that provides them.

---

## Development history: what failed and how it was fixed

The released model is the fifth generation. The earlier steps are kept here because each one changed the design.

**1. First model: 3 classes, and a weak `no_helmet` class.** `ppe3` (person, helmet, no_helmet) was trained on [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (Ultralytics, AGPL-3.0). Helmets were detected well (mAP50 0.94), bare heads poorly (0.14), and five times more training did not help (0.16 → 0.14): the dataset had about 400 bare heads, mostly in offices and sports scenes, so the model could partly learn "construction background → helmet". Relying on `no_helmet` boxes, the system caught only 36 % of bare heads. **Inferring a missing helmet from a clearly visible head** raised this to 89 % (validation split) without more false alarms, which is why step 3 above exists. Tighter matching rules (helmet centred above the person, shorter head region) were compared on the validation split and none improved the system, so they were not adopted.

**2. Bugs found on videos and photos.**
- *Duplicate boxes.* A worker wearing a helmet was flagged: the detector gave two overlapping boxes for him, the helmet went to one, and the other "had no helmet". Absence is now inferred only when the head region contains no PPE box at all. A second case, one worker with two alerts, looked like a tracker ID switch; printing the per-frame tracks showed a second box nested on his left half with the same bottom edge. Boxes ≥ 70 % inside another one and touching the ground at the same height are now the same worker.
- *Resolution.* At 416 px, distant workers' helmets shrink to ~5 px and vanish while the workers still look large in a 1080p frame, so absence-inference flagged them. The "clearly visible" test now measures the person at the detector's input size: at low resolution the system says `unknown`.
- *Occlusion.* A bare-headed worker walking in front of helmeted colleagues was given their helmets for a moment, which re-armed his alert. A helmet must now be seen for 2 s before an alert re-arms, and voting uses a fixed 1.5 s window (15 frames was 0.5 s at 30 fps).
- *Crowds.* A bare-headed man close to the camera got the helmets of workers behind him: his large box made his head region large. Those helmets were only 0.11–0.26 of his width (a worker's own: ≥ 0.29), hence `--min-ppe-width`.
- *Vests on video.* Every worker wore a vest, yet some got alerts: the vest was detected in only 40–70 % of frames. Since a vest does not come off in 1.5 s, "no vest" now needs ≥ 90 % of the window without one (false alerts 6 → 2). On photos, half of the false vest alarms came from close-ups where the vest sits low in the box, hence the adaptive torso region (21 % → 12 %).
- *Machine proximity.* False alarms came from workers far behind a machine, operators in a cab and people whose feet were not visible, hence the ground-gap, footprint, cab and feet checks.

**3. Non-work headwear: `other_headwear`.** Test clips showed **a straw sun hat and a bicycle helmet accepted as hard hats**: a model that knows only "hard hat" and "bare head" takes anything rigid on a head for a helmet, and the VLM cannot catch an accepted helmet since only alerts are sent to it. `site11` adds an `other_headwear` class from Open Images (bicycle helmets, sun hats, cowboy hats, swim caps...; images with Open Images' mixed "Helmet" class are skipped), plus `no_vest`, `mask`, `no_mask` from Construction Site Safety and `machinery`, `vehicle`, `safety_cone`. Fine-tuning it at 960 px instead of 640 px (`site11_960`) recognised more hard hats (80 % → 83 %) and caught more bare heads (62 % → 68 %), at about twice the inference time.

**4. New sites: Hard Hat Workers** (section above): coloured hard hats, pseudo-labels, and the person threshold that made v2.

**5. Coloured shirts accepted as vests.** Drawing the full decision on the external before / after images showed two workers without vests marked `OK`: a red and a pink shirt detected as vests. This is the most dangerous error (a missing item accepted), and the test split had not shown it (0 %). `scripts/ppe_scores.py` gave the two boxes scores of **0.43 and 0.57**, below the real detections in the image (0.67–0.79). A minimum vest score was then swept on the test split (`eval_safety.py --sweep`):

| Minimum vest score | none | 0.4 | 0.5 | **0.6** | 0.7 |
|---|---:|---:|---:|---:|---:|
| Missing vests accepted ↓ | 0 % | 0 % | 0 % | **0 %** | 0 % |
| False alarms on vests ↓ | 2 % | 2 % | 2 % | **2 %** | 2 % |
| Real vests recognised (rest: `?`) ↑ | 87 % | 87 % | 84 % | **67 %** | 56 % |
| The two shirts | `OK` | `OK` | 1 `OK` | **`?`** | `?` |

0.6 is the lowest value that removes both errors. The sweep was run on the test split, but the value was chosen to remove the two external errors, and it lowers the test score instead of raising it, so the test numbers are not flattered by the choice. Because a weak vest becomes `unknown` and not "no vest", false alarms do not change; the cost is more `?` on single images. In a safety system an uncertain "I don't know", which goes to review (or to the VLM), is preferable to a wrong `OK`, which nobody looks at.

**6. Real video: orange vests called "no vest".** On the real test video, `site11hh_v2` raised 27 false alerts out of 69, most of them on orange vests. `scripts/ppe_color_stats.py` gave the reason on photos: vests in training were 44 % yellow and 12 % orange, the original test split has only 2 orange vests, and on 1,575 held-out images of another dataset v2 found 29 % of orange vests. **Adding [Safety Helmet and Reflective Jacket](https://www.kaggle.com/datasets/niravnaik/safety-helmet-and-reflective-jacket)** (`scripts/prepare_reflective.py`) fixed the photos (orange 29 % → 89 %) but a first version lost people: the dataset labels only helmets and vests, the current model's pseudo-labels missed some workers, and those were learned as background (hard-hat workers not detected: 20 of 101 on the test split). The fix keeps an image only if every labelled helmet and vest lies inside a detected person (`rj2`). A larger zoom augmentation (`scale 0.9`) was also tried and changed nothing useful, so it was dropped.

**7. Video frames are not photos.** `rj2` found 85 % of close-up vests in photos and still missed them on video. The same held-out photos were degraded like video frames (`ppe_color_stats.py --degrade jpeg:30,blur:9`): orange vests found **70 % → 35 %**. Training on **video-like copies** of the same licensed images (`scripts/make_video_like.py`: motion blur, lower resolution, JPEG 15–60, on half of the training images; no new images, no new licence) gave `site11hhrj2v`: orange vests 74 % on the degraded photos, 76 % on the clean ones, and 0 % false alarms on vests on the test split. Two ideas were measured and dropped on the way: labelling missed vests in other videos through the tracker (`scripts/mine_vest_frames.py`: only 35 frames from 14 clips, because a vest the model never sees cannot be copied along its track), and a rule for heads hidden at the top of the box (no change on the video, one bare head lost on the test split).

**8. Evidence the rules threw away.** `scripts/probe_frames.py` on the remaining false alerts showed that the model **did see the orange vests, at scores 0.3–0.7**. Below 0.6 a vest was ignored, so the frames that remained were the ones where it was missed, and "no vest" won the vote. A weak vest now counts against an inferred "no vest", still without making the worker `OK`: 5 alerts removed on the video, all false, none added. Single images are unchanged (a weak vest already gave `?`). The same review showed that on video every inferred "no hard hat" was false, so on video a missing hard hat now needs a detected bare head or cap (test split, single images: inference stays on; turned off it would lose 2 of 40 bare heads).

**9. Workers cut by the top edge of the frame.** Three new Pexels clips (videos 10810476 and 10294766 by This Viktọ, 6684690 by Casey Whalen) gave 3 new alerts: one plausible, two false, both on a worker whose head or torso was outside the top of the frame (a partial head read as bare, a vest inferred missing from the legs). On video, a person box starting within 3 % of the frame height from the top now gets no "no hard hat" and no inferred "no vest" (`--top-cut`, 0 = off); a seen hard hat or vest still counts. Same model, same settings, with and without the rule (`experiments/top_cut.sh`, `scripts/compare_runs.py`): on the new clips 20 → 18 alerts, the 2 removed are the 2 false ones; on the 105-second test video 38 → 38, nothing removed or added (the same at 6 %).

**10. A worker hidden in a crowd and back with another person's votes.** An outside code review pointed out that a worker's votes were kept when he disappeared and came back under the same track ID. The tracker keeps an ID for about one second, so the gap is short, but in a crowd that is enough for the ID to move to another person. Votes are now cleared when a worker was unseen for more than 1 s (`--vote-reset-gap`, 0 = off). Same model, same settings, rule off vs on (`experiments/vote_gap.sh`): on the test video 38 → 37 alerts, nothing added; on the new clips 18 → 18. The removed alert (track 289, "no hard hat") is the case: its earlier evidence image shows a bare-headed worker carrying his hard hat, its alert image a different worker wearing one, after both had been hidden behind others. Neither run gives the bare-headed worker a hard-hat alert of his own.

---

## Data and licenses

| Data | License | Used for |
|---|---|---|
| [Construction Site Safety](https://www.kaggle.com/datasets/snehilsanyal/construction-site-safety-image-dataset-roboflow) (Roboflow) | CC BY 4.0 | training and test (released model) |
| [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | annotations CC BY 4.0, images CC BY 2.0 | non-work headwear and vehicles |
| [Hard Hat Workers](https://huggingface.co/datasets/Voxel51/hard-hat-detection) (Make ML; Kaggle andrewmvd; Voxel51) | CC0 | training + 500 held-out images (external test) |
| [Safety Helmet and Reflective Jacket](https://www.kaggle.com/datasets/niravnaik/safety-helmet-and-reflective-jacket) (Kaggle, niravnaik) | Apache 2.0 | training (helmet and vest labels) + 1,575 held-out test images |
| [Construction-PPE](https://docs.ultralytics.com/datasets/detect/construction-ppe/) (Ultralytics) | AGPL-3.0 | first model only (`ppe3`), not the released one |
| Eight construction clips from [Pexels](https://www.pexels.com/license/) (videos 19832492, 19832481, 18689366, 13921039, 32245123, 8964768, 19832500, 8965526) | Pexels license | evaluation only, not trained on; four annotated frames shown in the first figure, the videos themselves not redistributed |
| Three more construction clips from [Pexels](https://www.pexels.com/license/) (videos 10810476 and 10294766 by This Viktọ, 6684690 by Casey Whalen) | Pexels license | evaluation only (*Development history*, step 9), not trained on, not redistributed |
| [YOLOv8n](https://github.com/ultralytics/ultralytics) COCO weights (Ultralytics) | AGPL-3.0 | privacy pass only: finds people to blur, takes no safety decision |

The only photographs shown in this README are frames of the Pexels test videos, whose license allows them to be shown and modified; the boxes and labels on them are drawn by this project, and faces are blurred. No image of the training or test datasets is redistributed here. The training plots are produced by this project.

Training uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), so this project, including the released models, is distributed under the same license.

---

## Project structure

```
src/epa/
  detector_onnx.py   hand-written ONNX Runtime inference (pre/post-processing, NMS)
  pipeline.py        video pipeline: detection -> ByteTrack -> zones -> safety rules -> outputs
  safety.py          hard hat / vest / mask association, inference from absence, voting, zone rules, evidence
  hazards.py         worker-machine proximity, machine motion, coned-off areas
  zones.py           polygon zones, enter/exit events
  agent.py           scene agent: tool schemas + LLM tool-calling loop
  scene_store.py     query layer over a run (the agent's tools)
  llm.py             OpenAI-compatible client (chat with tools, vision)
  api.py             FastAPI service
app/web_app.py       web platform (Gradio): upload a video, get the analysed video (console or annotated), violations and evidence
cpp/main.cpp         C++ inference engine (ONNX Runtime C++ API + OpenCV)
configs/             zones and the PPE each zone requires
scripts/
  prepare_site_safety.py  Construction Site Safety + Open Images -> 11 classes
  prepare_hardhat.py      Hard Hat Workers -> training, with a held-out part
  prepare_ppe_dataset.py  Construction-PPE -> first models (ppe3 / ppe4)
  train_ppe.py            fine-tune, test-split metrics, ONNX export
  eval_safety.py          per-worker evaluation of the hard hat / vest / mask decisions
  external_test.py        evaluation on the held-out Hard Hat Workers images
  compare_models.py       before / after per image, most improved and most degraded
  prepare_reflective.py   Safety Helmet and Reflective Jacket -> training, with a held-out part
  make_video_like.py      compressed / blurred copies of the training images
  ppe_color_stats.py      vests and hard hats by colour or size, recall per group (--degrade: video-like)
  probe_frames.py         detector scores on chosen video frames
  mine_vest_frames.py     vest labels copied along a track (experiment, not used for the release)
  detect_images.py        rules on still images
  training_report.py      per-epoch table, loss curves, TensorBoard logs
  collect_assets.py       copy README figures and tables out of runs/ (git-ignored)
  export_onnx.py, quantize_int8.py, compare_int8.py, benchmark.py, latency_onnx.py
  ppe_scores.py           scores of every PPE box in an image (used to find the vest threshold)
  compare_runs.py         alerts removed / added between two runs of the same video (rule experiments)
  parity_cpp.py           Python and C++ engines on the same images: same detections?
  make_panel.py, find_panel_sources.py   README figures
  render_dashboard.py     re-draws a run as an operator console (incident feed, decision over time)
  concat_videos.py, to_h264.py, make_gif.py, zone_helper.py   video and zone utilities
tests/               unit tests (pytest)
experiments/         scripts that reproduce the rule experiments (top_cut.sh, vote_gap.sh)
docs/training/       per-epoch tables and evaluation results
```

---

## Roadmap

- [ ] An INT8 model without extra false alarms (mixed precision or quantization-aware training)
- [ ] Workers very close to the camera or half hidden: video frames of these cases in training
- [ ] Fewer repeated alerts for one worker when the tracker gives him a new ID (re-identification)
- [ ] Benchmarks on ARM (Raspberry Pi / Jetson) and with TensorRT
- [ ] Zone logic, safety rules and tracking in the C++ engine
- [ ] Ground-plane calibration (homography) for distances in metres
- [ ] More on-site bare heads, machines and cones in the training data; motorcycle helmets
- [ ] Pose estimation (YOLOv8-pose) for falls and unsafe postures
- [ ] A full agent transcript on a real construction video
- [ ] Video streams and the scene agent in the REST API

## License

[AGPL-3.0](LICENSE), the license of Ultralytics YOLOv8, which this project builds on. The datasets keep their own licenses (see *Data and licenses* above).
