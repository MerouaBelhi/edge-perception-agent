"""Web platform: upload any video, get it back analysed.

    pip install gradio
    python app/web_app.py                      # http://localhost:7860
    python app/web_app.py --port 6123          # through an SSH tunnel (ssh -L 6123:localhost:6123 ...)
    python app/web_app.py --share              # temporary public link from Gradio

The video goes through the same pipeline as `python -m epa.pipeline` (detection,
ByteTrack, per-worker PPE decisions with temporal voting, hazards), with one zone
covering the whole frame that requires the PPE ticked in the form. Returned:
the annotated video (H.264, plays in the browser), a table of violations, their
evidence crops, a summary and the raw JSON files of the run.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from epa.pipeline import alert_message, run  # noqa: E402
from to_h264 import ffmpeg_exe  # noqa: E402
from render_dashboard import PrivacyGuard, blur_evidence, blur_video, render as render_console  # noqa: E402

_GUARD = None


def privacy_guard():
    """Generic person detector for blurring people the PPE run did not track (loaded once)."""
    global _GUARD
    if _GUARD is None:
        _GUARD = PrivacyGuard(str(ROOT / "models" / "yolov8n.pt")
                              if (ROOT / "models" / "yolov8n.pt").exists() else "yolov8n.pt")
    return _GUARD

MODELS = {                                   # first available one is the default
    "site11hhrj2v (released)": "models/site11hhrj2v.onnx",
    "site11hh_v2 (previous release)": "models/site11hh_v2.onnx",
    "site11hh_v2 INT8 (faster, more false vest alarms)": "models/site11hh_v2_int8.onnx",
}
VIEWS = ["Console: decision over time", "Annotated video"]
RULE_NAMES = {"helmet_required": "No hard hat", "vest_required": "No high-visibility vest",
              "mask_required": "No mask", "machine_proximity": "Too close to a machine",
              "cone_area_entry": "Inside a coned-off area"}
MAX_SECONDS_LIMIT = 120          # keeps a CPU run to a few minutes
WORK = Path(tempfile.gettempdir()) / "epa_web"


def available_models() -> list[str]:
    return [k for k, v in MODELS.items() if (ROOT / v).exists()]


def whole_frame_zone(requires: list[str]) -> dict:
    return {"zones": [{"name": "site", "normalized": True,
                       "polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
                       "classes": ["person"], "requires": requires}]}


def to_browser_mp4(src: Path, dst: Path, max_width: int = 1280) -> Path:
    """OpenCV writes 'mp4v', which browsers do not play: re-encode to H.264."""
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-vf", f"scale='min({max_width},iw)':-2", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", str(dst)]
    subprocess.run(cmd, check=True)
    return dst


def describe(v: dict) -> dict:
    who = f"worker #{v.get('track_id', '?')}"
    return {"Time (s)": round(v.get("t", 0.0), 1),
            "Missing since (s)": round(v["t_start"], 1) if "t_start" in v else "",
            "Who": who,
            "Rule": RULE_NAMES.get(v.get("rule"), v.get("rule", "")),
            "Details": alert_message(v),
            "Decided by": {"detected": "detection", "inferred_from_absence": "absence on a visible body part"}
            .get(v.get("evidence_type"), v.get("evidence_type", "") or "")}


def summary_markdown(s: dict, violations: list[dict], seconds: float) -> str:
    people = s.get("tracks_per_class", {}).get("person", 0)
    lines = [f"**{s['frames']} frames ({s['duration_s']} s of video) analysed in {seconds:.0f} s** "
             f"({s['fps_mean']:.1f} frames/s on this machine)",
             f"- People tracked: **{people}**",
             f"- Violations: **{len(violations)}**"]
    by_rule: dict[str, int] = {}
    for v in violations:
        name = RULE_NAMES.get(v.get("rule"), v.get("rule"))
        by_rule[name] = by_rule.get(name, 0) + 1
    lines += [f"  - {k}: {n}" for k, n in by_rule.items()]
    machines = sum(n for c, n in s.get("tracks_per_class", {}).items() if c in ("machinery", "vehicle"))
    if machines:
        lines.append(f"- Machines and vehicles tracked: **{machines}**")
    lines.append("\nA worker is flagged only after the item has been missing for about 1 s; "
                 "`?` means the system could not judge (too small, hidden, low confidence).")
    return "\n".join(lines)


def analyse(video, model_name, requires, hazards, max_seconds, conf, progress=None, view=VIEWS[0],
            blur=True):
    if not video:
        raise ValueError("Upload a video first.")
    if not requires and not hazards:
        raise ValueError("Tick at least one item to check, or the hazards.")
    run_dir = WORK / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    zones = run_dir / "zones.json"
    zones.write_text(json.dumps(whole_frame_zone(list(requires))))

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.release()
    max_frames = int(min(float(max_seconds), MAX_SECONDS_LIMIT) * fps)

    def report(done, total):
        if progress is not None and total:
            progress(min(done / total, 1.0), desc=f"frame {done} / {total}")

    t0 = time.time()
    summary = run(str(video), str(ROOT / MODELS[model_name]), str(zones), str(run_dir),
                  conf=float(conf), imgsz=960, max_frames=max_frames,
                  safety=bool(requires), hazards=bool(hazards), progress=report)
    seconds = time.time() - t0

    if view == VIEWS[0]:
        # the same decisions, re-drawn as an operator console (incident feed + decision over time)
        def report_draw(done, total):
            if progress is not None and total:
                progress(min(done / total, 1.0), desc=f"drawing the console: frame {done} / {total}")
        video_out = render_console(run_dir, run_dir / "console.mp4", video=str(video),
                                   max_frames=summary.get("frames"), progress=report_draw, blur=blur,
                                   guard=privacy_guard() if blur else None)
    elif blur:
        def report_blur(done, total):
            if progress is not None and total:
                progress(min(done / total, 1.0), desc=f"blurring faces: frame {done} / {total}")
        video_out = blur_video(run_dir, run_dir / "annotated.mp4", run_dir / "annotated_blur.mp4", report_blur,
                               guard=privacy_guard())
    else:
        if progress is not None:
            progress(1.0, desc="encoding the video")
        video_out = to_browser_mp4(run_dir / "annotated.mp4", run_dir / "annotated_h264.mp4")
    vfile = run_dir / "violations.jsonl"
    violations = [json.loads(l) for l in vfile.read_text().splitlines() if l.strip()] if vfile.exists() else []
    table = [describe(v) for v in violations]
    evidence = sorted(str(p) for p in (run_dir / "evidence").glob("*.jpg")) if (run_dir / "evidence").exists() else []
    if blur and evidence:
        w, h = summary.get("resolution", [0, 0])[:2]
        evidence = blur_evidence(run_dir, (int(w), int(h)), guard=privacy_guard()) or evidence
    files = [str(run_dir / f) for f in ("summary.json", "violations.jsonl", "tracks.jsonl")
             if (run_dir / f).exists() and (run_dir / f).stat().st_size > 0]
    return str(video_out), table, evidence, summary_markdown(summary, violations, seconds), files


def build_ui():
    import gradio as gr
    import pandas as pd

    models = available_models()
    if not models:
        raise SystemExit("No model in models/: download site11hhrj2v.onnx (or site11hh_v2.onnx) "
                         "from the GitHub Releases page.")

    def on_run(video, model_name, requires, hazards, max_seconds, conf, view, blur, progress=gr.Progress()):
        try:
            vid, table, evidence, md, files = analyse(video, model_name, requires, hazards,
                                                      max_seconds, conf, progress, view, blur)
        except ValueError as e:
            raise gr.Error(str(e))
        df = pd.DataFrame(table) if table else pd.DataFrame(
            columns=["Time (s)", "Missing since (s)", "Who", "Rule", "Details", "Decided by"])
        return vid, df, evidence, md, files

    with gr.Blocks(title="Edge Perception Agent: worker-safety video analysis") as demo:
        gr.Markdown("# Edge Perception Agent\n"
                    "Upload a construction-site video. Every worker is tracked and checked for a hard hat, "
                    "a high-visibility vest and, if ticked, a mask; workers too close to machines and people "
                    "inside coned-off areas are flagged. "
                    "[Code and evaluation](https://github.com/MerouaBelhi/edge-perception-agent)")
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Video (mp4, mov...)", sources=["upload"])
                requires = gr.CheckboxGroup(["helmet", "vest", "mask"], value=["helmet", "vest"],
                                            label="Required on site")
                hazards = gr.Checkbox(value=True, label="Hazards: machine proximity and coned-off areas")
                view = gr.Radio(VIEWS, value=VIEWS[0], label="Result view")
                blur = gr.Checkbox(value=True, label="Blur faces (hard hats and caps stay visible)")
                with gr.Accordion("Settings", open=False):
                    model_name = gr.Radio(models, value=models[0], label="Model")
                    max_seconds = gr.Slider(5, MAX_SECONDS_LIMIT, value=20, step=5,
                                            label="Analyse the first ... seconds")
                    conf = gr.Slider(0.1, 0.8, value=0.3, step=0.05, label="Detection confidence")
                go = gr.Button("Analyse", variant="primary")
            with gr.Column(scale=2):
                out_video = gr.Video(label="Result")
                summary = gr.Markdown()
        violations = gr.Dataframe(label="Violations", wrap=True,
                                  headers=["Time (s)", "Missing since (s)", "Who", "Rule", "Details", "Decided by"])
        evidence = gr.Gallery(label="Evidence (the worker when the violation was raised)", columns=6,
                              height="auto")
        files = gr.File(label="Run files (JSON)", file_count="multiple")
        gr.Markdown("Green `helmet | vest`: worn. Red `no helmet`, `not a hard hat`, `no vest`: missing. "
                    "Grey `? helmet`, `? vest`: cannot be judged. Yellow: machines and vehicles. "
                    "In the console, *decision over time* shows each worker's helmet and vest decision over "
                    "the last 6 s; the white marker is where the alert was raised.\n\n"
                    "**Known limits:** the model is trained on construction-site images; on other scenes the "
                    "results are not meaningful. Workers very close to the camera or half hidden (behind a "
                    "plank, bent over) can still get a false *no vest*; a weak vest detection gives `?`, "
                    "never *OK*. "
                    "A video, unlike a photo, gives a worker many chances to be seen with the item.")
        go.click(on_run, [video, model_name, requires, hazards, max_seconds, conf, view, blur],
                 [out_video, violations, evidence, summary, files])
    return demo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--share", action="store_true", help="temporary public gradio.live link")
    a = p.parse_args()
    build_ui().queue(max_size=4).launch(server_name=a.host, server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()
