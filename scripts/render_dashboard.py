"""Re-draw a pipeline run as a monitoring dashboard video (for demos / LinkedIn).

Reads what `python -m epa.pipeline --safety` wrote (tracks.jsonl, violations.jsonl,
summary.json) and the original video, and draws on the clean frames:
  - per worker: corner brackets + chips  "#id | HELMET | VEST", same words as the image labels
  - top-left: monitor badge with the video time
  - top-centre: alert banner for 2.5 s after each new violation
  - right: live compliance ring, workers in view, incidents so far, last incidents
  - bottom: incident timeline of the whole video with a playhead
Nothing is re-detected: the decisions are exactly those of the run.

    python scripts/render_dashboard.py results/site_rj2v --out results/site_rj2v/dashboard.mp4
    python scripts/render_dashboard.py results/site_rj2v --out demo.mp4 \\
        --segments 16.17-27.79,57.83-87.08,91.96-104.54
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from to_h264 import ffmpeg_exe

# colours (RGB)
GREEN, RED, ORANGE, AMBER, GREY = (34, 197, 94), (239, 68, 68), (249, 115, 22), (234, 179, 8), (148, 163, 184)
PANEL, CHIP_DARK, WHITE, MUTED = (17, 24, 39), (15, 23, 42), (255, 255, 255), (156, 163, 175)

# same words as the still-image labels (ppe_summary): helmet / no helmet / not a hard hat / ? helmet
HELMET_CHIP = {"helmet": ("HELMET", GREEN), "no_helmet": ("NO HELMET", RED),
               "other_headwear": ("NOT A HARD HAT", RED), "unknown": ("? HELMET", GREY)}
VEST_CHIP = {"vest": ("VEST", GREEN), "no_vest": ("NO VEST", RED), "unknown": ("? VEST", GREY)}

# incident kinds: key -> (panel label, banner title, colour)
KINDS = {"no_helmet": ("No helmet", "NO HELMET", RED),
         "other_headwear": ("Not a hard hat", "NOT A HARD HAT", RED),
         "no_vest": ("No vest", "NO VEST", ORANGE),
         "machine": ("Near machine", "WORKER NEAR MACHINE", AMBER),
         "cone": ("In coned-off area", "INSIDE CONED-OFF AREA", AMBER)}


def kind_of(v: dict) -> str:
    if v["rule"] == "machine_proximity":
        return "machine"
    if v["rule"] == "cone_area_entry":
        return "cone"
    if v.get("missing") == "helmet":
        return "other_headwear" if v.get("headwear") == "other_headwear" else "no_helmet"
    return "no_vest" if v.get("missing") == "vest" else "no_helmet"


def font(bold: bool, size: int):
    try:
        from matplotlib import font_manager as fm   # ships DejaVu Sans, found on any machine
    except ImportError:
        return ImageFont.load_default()
    for fam in ("Inter", "DejaVu Sans"):
        try:
            path = fm.findfont(fm.FontProperties(family=fam, weight="bold" if bold else "normal"),
                               fallback_to_default=False)
            return ImageFont.truetype(path, size)
        except Exception:
            continue
    return ImageFont.load_default()


def fmt_t(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:04.1f}"


class Dashboard:
    def __init__(self, W: int, H: int, duration: float, violations: list[dict]):
        self.W, self.H, self.dur = W, H, max(duration, 1e-3)
        s = self.s = W / 1280
        self.f = {k: font(b, round(sz * s)) for k, (b, sz) in {
            "chip": (True, 11), "badge": (True, 17), "sub": (False, 12), "small": (True, 11),
            "row": (False, 13), "num": (True, 15), "ring": (True, 22), "banner": (True, 19),
            "banner2": (False, 13)}.items()}
        self.viol = sorted(violations, key=lambda v: v["t"])
        self.shown = lambda tt: True     # with --segments: count only incidents inside the kept parts
        for v in self.viol:
            v["_kind"] = kind_of(v)

    # ------------------------------------------------------------------ helpers
    def chip(self, d, x, y, text, bg, fg=WHITE):
        f = self.f["chip"]
        px, py = round(6 * self.s), round(3 * self.s)
        w = d.textlength(text, font=f) + 2 * px
        h = f.size + 2 * py
        d.rounded_rectangle([x, y, x + w, y + h], radius=round(3 * self.s), fill=bg + (235,))
        d.text((x + px, y + py - round(1 * self.s)), text, font=f, fill=fg)
        return x + w + round(3 * self.s), h

    def brackets(self, d, box, col, width):
        x1, y1, x2, y2 = box
        L = max(8, min(x2 - x1, y2 - y1) * 0.22)
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            d.line([(cx, cy), (cx + dx * L, cy)], fill=col + (255,), width=width)
            d.line([(cx, cy), (cx, cy + dy * L)], fill=col + (255,), width=width)

    # ------------------------------------------------------------------- layers
    def workers(self, d, tracks, sx, sy):
        by_id = {tr["id"]: tr for tr in tracks}
        w = max(2, round(2.5 * self.s))
        todo = []
        for tr in tracks:
            box = [tr["box"][0] * sx, tr["box"][1] * sy, tr["box"][2] * sx, tr["box"][3] * sy]
            if tr["class"] in ("machinery", "vehicle"):
                # the proximity rule measures on the ground: show the machine's footprint area
                cx, rx = (box[0] + box[2]) / 2, (box[2] - box[0]) * 0.62
                cy, ry = box[3] - (box[3] - box[1]) * 0.08, max(6, (box[2] - box[0]) * 0.13)
                d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=AMBER + (45,),
                          outline=AMBER + (220,), width=max(1, round(2 * self.s)))
                self.brackets(d, box, AMBER, w)
                self.chip(d, box[0], box[1] - round(22 * self.s), f'#{tr["id"]} {"MACHINE" if tr["class"] == "machinery" else "VEHICLE"}'
                          + (" · MOVING" if tr.get("moving") else ""), CHIP_DARK)
                continue
            if tr["class"] != "person" or "ppe" not in tr:
                continue                                     # PPE evidence boxes are not drawn
            h_txt, h_col = HELMET_CHIP.get(tr["ppe"], HELMET_CHIP["unknown"])
            chips = [(h_txt, h_col)]
            if "vest" in tr:
                chips.append(VEST_CHIP.get(tr["vest"], VEST_CHIP["unknown"]))
            if tr.get("hazard"):
                chips.append(("NEAR MACHINE" if tr["hazard"] == "near_machine" else "CONE AREA", AMBER))
                m = by_id.get(tr.get("near_machine"))
                if m is not None:
                    fx, fy = (box[0] + box[2]) / 2, box[3]
                    mx = min(max(fx, m["box"][0] * sx), m["box"][2] * sx)
                    d.line([(fx, fy), (mx, m["box"][3] * sy)], fill=AMBER + (255,), width=w)
            cols = [c for _, c in chips]
            col = RED if RED in cols or AMBER in cols else GREEN if all(c == GREEN for c in cols) else GREY
            todo.append((box, col, chips, tr["id"]))
        # red first in the list = drawn last (on top); labels are moved up when they collide
        todo.sort(key=lambda z: (z[1] == RED, -z[0][3]))
        f, pad = self.f["chip"], round(6 * self.s)
        ch = f.size + round(6 * self.s)
        placed = []
        for box, col, chips, tid in todo:
            self.brackets(d, box, col, w + (1 if col == RED else 0))
            texts = [f"#{tid}"] + [t for t, _ in chips]
            lw = sum(d.textlength(t, font=f) + 2 * pad + round(3 * self.s) for t in texts)
            x0 = min(max(0, box[0]), self.W - lw)
            y0 = box[1] - ch - round(5 * self.s)
            y = y0
            for _ in range(4):
                if not any(x0 < px2 and px1 < x0 + lw and y < py2 and py1 < y + ch
                           for px1, py1, px2, py2 in placed):
                    break
                y -= ch + round(2 * self.s)
            y = max(0, y)
            if y < y0:                                   # moved: thin leader to the box
                d.line([(x0 + 4 * self.s, y + ch), (x0 + 4 * self.s, box[1])], fill=col + (200,), width=1)
            placed.append((x0, y, x0 + lw, y + ch))
            x, _ = self.chip(d, x0, y, f"#{tid}", CHIP_DARK)
            for txt, c in chips:
                x, _ = self.chip(d, x, y, txt, c)

    def badge(self, d, t):
        s = self.s
        sub = f"YOLOv8n · ByteTrack · ONNX on CPU  ·  {fmt_t(t)}"
        x, y, h = round(16 * s), round(14 * s), round(46 * s)
        w = round(36 * s) + max(d.textlength("EDGE PERCEPTION AGENT", font=self.f["badge"]),
                                d.textlength("YOLOv8n · ByteTrack · ONNX on CPU  ·  00:00.0", font=self.f["sub"]))
        d.rounded_rectangle([x, y, x + w, y + h], radius=round(7 * s), fill=PANEL + (215,))
        r = round(5 * s)
        on = int(t * 2) % 2 == 0
        d.ellipse([x + 12 * s - r, y + 15 * s - r, x + 12 * s + r, y + 15 * s + r],
                  fill=(RED if on else (127, 29, 29)) + (255,))
        d.text((x + 24 * s, y + 5 * s), "EDGE PERCEPTION AGENT", font=self.f["badge"], fill=WHITE)
        d.text((x + 24 * s, y + 26 * s), sub, font=self.f["sub"], fill=MUTED)

    def banner(self, d, t):
        recent = [v for v in self.viol if 0 <= t - v["t"] <= 2.5 and self.shown(v["t"])]
        if not recent:
            return
        v = recent[-1]
        _, title, col = KINDS[v["_kind"]]
        sub = f'Worker #{v["track_id"]}' + (f'  ·  +{len(recent) - 1} more' if len(recent) > 1 else "")
        s = self.s
        tw = max(d.textlength(title, font=self.f["banner"]), d.textlength(sub, font=self.f["banner2"]))
        w, h = tw + round(72 * s), round(52 * s)
        x, y = (self.W - w) / 2, round(14 * s)
        d.rounded_rectangle([x, y, x + w, y + h], radius=round(7 * s), fill=col + (240,))
        # warning triangle
        cx, cy, a = x + 26 * s, y + h / 2, 13 * s
        d.polygon([(cx, cy - a), (cx - a, cy + a * 0.8), (cx + a, cy + a * 0.8)], fill=WHITE)
        d.text((cx - 2 * s, cy - 8 * s), "!", font=self.f["small"], fill=col)
        d.text((x + 50 * s, y + 6 * s), title, font=self.f["banner"], fill=WHITE)
        d.text((x + 50 * s, y + 30 * s), sub, font=self.f["banner2"], fill=WHITE)

    def panel(self, d, t, tracks):
        s = self.s
        w = round(250 * s)
        x, y = self.W - w - round(16 * s), round(14 * s)
        persons = [tr for tr in tracks if tr["class"] == "person" and "ppe" in tr]
        ok = bad = 0
        for tr in persons:
            st = [tr["ppe"]] + ([tr["vest"]] if "vest" in tr else [])
            if any(v in ("no_helmet", "other_headwear", "no_vest") for v in st) or tr.get("hazard"):
                bad += 1
            elif all(v in ("helmet", "vest") for v in st):
                ok += 1
        past = [v for v in self.viol if v["t"] <= t and self.shown(v["t"])]
        kinds = [k for k in KINDS if k in {v["_kind"] for v in self.viol}] or ["no_helmet", "no_vest"]
        log = past[-2:][::-1]
        h = round((150 + 24 * len(kinds) + 22 * max(1, len(log)) + 46) * s)
        d.rounded_rectangle([x, y, x + w, y + h], radius=round(8 * s), fill=PANEL + (215,))
        px = x + round(14 * s)
        d.text((px, y + 10 * s), "LIVE COMPLIANCE", font=self.f["small"], fill=(209, 213, 219))
        # ring
        R, cx, cy = round(34 * s), px + round(36 * s), y + round(72 * s)
        lw = round(6 * s)
        d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=(55, 65, 81, 255), width=lw)
        judged = ok + bad
        if judged:
            pct = ok / judged
            col = GREEN if pct >= 0.999 else AMBER if pct >= 0.5 else RED
            if pct > 0:
                d.arc([cx - R, cy - R, cx + R, cy + R], -90, -90 + 360 * pct, fill=col + (255,), width=lw)
            txt = f"{round(100 * pct)}%"
        else:
            txt = "–"
        tw = d.textlength(txt, font=self.f["ring"])
        d.text((cx - tw / 2, cy - self.f["ring"].size * 0.62), txt, font=self.f["ring"], fill=WHITE)
        rows = [("Workers in view", len(persons), WHITE), ("Compliant", ok, GREEN),
                ("Active alerts", bad, RED if bad else WHITE)]
        rx, rr = px + round(86 * s), x + w - round(14 * s)
        for i, (lab, n, c) in enumerate(rows):
            yy = y + round((40 + 22 * i) * s)
            d.text((rx, yy + 1 * s), lab, font=self.f["sub"], fill=MUTED)
            nt = str(n)
            d.text((rr - d.textlength(nt, font=self.f["num"]), yy - 1 * s), nt, font=self.f["num"], fill=c)
        yy = y + round(122 * s)
        d.line([(px, yy), (rr, yy)], fill=(55, 65, 81, 255), width=1)
        d.text((px, yy + 8 * s), "INCIDENTS SO FAR", font=self.f["small"], fill=(209, 213, 219))
        yy += round(30 * s)
        for k in kinds:
            lab, _, c = KINDS[k]
            n = sum(v["_kind"] == k for v in past)
            sq = round(11 * s)
            d.rounded_rectangle([px, yy + 3 * s, px + sq, yy + 3 * s + sq], radius=round(2 * s), fill=c + (255,))
            d.text((px + sq + 9 * s, yy), lab, font=self.f["row"], fill=WHITE)
            nt = str(n)
            d.text((rr - d.textlength(nt, font=self.f["num"]), yy - 1 * s), nt, font=self.f["num"],
                   fill=c if n else WHITE)
            yy += round(24 * s)
        d.line([(px, yy + 2 * s), (rr, yy + 2 * s)], fill=(55, 65, 81, 255), width=1)
        yy += round(10 * s)
        if not log:
            d.text((px, yy), "No incidents yet", font=self.f["sub"], fill=MUTED)
        for v in log:
            lab, _, c = KINDS[v["_kind"]]
            d.text((px, yy), fmt_t(v["t"]), font=self.f["sub"], fill=MUTED)
            d.text((px + 58 * s, yy - 1 * s), f'{lab} #{v["track_id"]}', font=self.f["row"], fill=c)
            yy += round(22 * s)
        if not log:
            yy += round(22 * s)
        d.line([(px, yy + 2 * s), (rr, yy + 2 * s)], fill=(55, 65, 81, 255), width=1)
        yy += round(10 * s)
        xx = px
        for lab, c in (("worn", GREEN), ("missing", RED), ("? can't judge", GREY)):
            sq = round(9 * s)
            d.rounded_rectangle([xx, yy + 3 * s, xx + sq, yy + 3 * s + sq], radius=round(2 * s), fill=c + (255,))
            d.text((xx + sq + 5 * s, yy), lab, font=self.f["sub"], fill=MUTED)
            xx += sq + 5 * s + d.textlength(lab, font=self.f["sub"]) + 12 * s

    def evidence(self, d, t):
        """Card with the crop saved for the latest alert and how the decision was reached."""
        recent = [v for v in self.viol if 0 <= t - v["t"] <= 3.5 and v.get("_crop") is not None
                  and self.shown(v["t"])]
        if not recent:
            return None
        v = recent[-1]
        s = self.s
        lab, _, col = KINDS[v["_kind"]]
        crop = v["_crop"]
        th = round(118 * s)
        tw = max(1, round(crop.width * th / crop.height))
        tw = min(tw, round(110 * s))
        thumb = crop.resize((tw, th))
        how = {"detected": "seen by the detector",
               "detected_other_headwear": "non-work headwear seen",
               "inferred_from_absence": "no vest seen on the torso"}.get(v.get("evidence_type"), "")
        if v["_kind"] == "machine":
            g = v.get("gap_person_heights")
            how = f"{g:.1f} body heights from {'a moving ' if v.get('machine_moving') else 'a '}machine" \
                if g is not None else "close to a machine"
        held = v["t"] - v.get("t_start", v["t"])
        lines = [(f'{lab}  #{v["track_id"]}', self.f["row"], col),
                 (how, self.f["sub"], WHITE),
                 (f"held {held:.1f} s before alerting" if held > 0 else "", self.f["sub"], MUTED),
                 (f"evidence saved  ·  {fmt_t(v['t'])}", self.f["sub"], MUTED)]
        textw = max(d.textlength(tx, font=f) for tx, f, _ in lines)
        w, h = tw + textw + round(36 * s), th + round(36 * s)
        x = round(16 * s)
        y = self.H - round(34 * s) - round(12 * s) - h - round(10 * s)
        d.rounded_rectangle([x, y, x + w, y + h], radius=round(8 * s), fill=PANEL + (225,))
        d.text((x + 12 * s, y + 7 * s), "EVIDENCE", font=self.f["small"], fill=(209, 213, 219))
        ix, iy = x + round(12 * s), y + round(26 * s)
        ty = iy + round(4 * s)
        for tx, f, c in lines:
            if tx:
                d.text((ix + tw + 12 * s, ty), tx, font=f, fill=c)
                ty += round(24 * s)
        return thumb, (ix, iy), col

    def timeline(self, d, t):
        s = self.s
        x, w, h = round(16 * s), self.W - round(32 * s), round(34 * s)
        y = self.H - h - round(12 * s)
        d.rounded_rectangle([x, y, x + w, y + h], radius=round(6 * s), fill=PANEL + (215,))
        d.text((x + 12 * s, y + 10 * s), "INCIDENT TIMELINE", font=self.f["small"], fill=MUTED)
        lx1, lx2, ly = x + round(140 * s), x + w - round(16 * s), y + h / 2
        d.line([(lx1, ly), (lx2, ly)], fill=(75, 85, 99, 255), width=max(1, round(2 * s)))
        px = lambda tt: lx1 + (lx2 - lx1) * min(max(tt / self.dur, 0), 1)
        d.line([(lx1, ly), (px(t), ly)], fill=(209, 213, 219, 255), width=max(1, round(2 * s)))
        for v in self.viol:
            c = KINDS[v["_kind"]][2]
            a = 255 if v["t"] <= t else 110
            xx = px(v["t"])
            d.rounded_rectangle([xx - 2 * s, ly - 8 * s, xx + 2 * s, ly + 8 * s], radius=round(1 * s), fill=c + (a,))
        r = round(6 * s)
        d.ellipse([px(t) - r, ly - r, px(t) + r, ly + r], fill=WHITE)

    def render(self, frame_bgr, t, tracks, sx, sy):
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        self.workers(d, tracks, sx, sy)
        img = Image.alpha_composite(img, ov)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))     # HUD on top of the boxes
        d = ImageDraw.Draw(ov)
        self.timeline(d, t)
        self.panel(d, t, tracks)
        self.badge(d, t)
        self.banner(d, t)
        img = Image.alpha_composite(img, ov)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        thumb = self.evidence(d, t)
        img = Image.alpha_composite(img, ov)
        if thumb:
            im, (ix, iy), col = thumb
            img.paste(im.convert("RGBA"), (int(ix), int(iy)))
            ImageDraw.Draw(img).rectangle([ix, iy, ix + im.width, iy + im.height], outline=col,
                                          width=max(1, round(2 * self.s)))
        return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------ console layout
WORD_H = {"helmet": "helmet", "no_helmet": "no helmet", "other_headwear": "not a hard hat", "unknown": "? helmet"}
WORD_V = {"vest": "vest", "no_vest": "no vest", "unknown": "? vest"}
BG = (11, 15, 25)


def verdict(tr) -> tuple:
    st = [tr["ppe"]] + ([tr["vest"]] if "vest" in tr else [])
    if any(v in ("no_helmet", "other_headwear", "no_vest") for v in st) or tr.get("hazard"):
        return RED
    if all(v in ("helmet", "vest") for v in st):
        return GREEN
    return GREY


class Console(Dashboard):
    """Operator console: the video with the project's own labels (as in the README images),
    a feed of incidents with their evidence crops on the right, and below the video, for each
    worker in view, his helmet / vest decision over the last seconds: the decision is held
    over time before an alert, so one bad frame never raises one."""

    CW, CH, M = 1280, 720, 16
    LANE_S = 6.0                                     # seconds of history per worker

    def __init__(self, vw, vh, duration, violations):
        super().__init__(1280, 720, duration, violations)   # fonts at full size whatever the video size
        self.s = 1.0
        self.f.update({k: font(b, sz) for k, (b, sz) in {
            "label": (False, 15), "lane": (True, 15), "title": (True, 13), "big": (True, 28),
            "row": (True, 16), "sub": (False, 14), "small": (True, 12)}.items()})
        self.vw, self.vh = vw, vh
        self.hist: dict[int, list] = {}              # tid -> [(t, helmet, vest)]

    def observe(self, t, tracks):
        for tr in tracks:
            if tr["class"] == "person" and "ppe" in tr:
                h = self.hist.setdefault(tr["id"], [])
                h.append((t, tr["ppe"], tr.get("vest", "unknown")))
                while h and h[0][0] < t - self.LANE_S - 1:
                    h.pop(0)

    def boxes(self, d, tracks, sx, sy, ox, oy):
        placed = []
        # red last = on top
        tracks = sorted(tracks, key=lambda tr: tr["class"] == "person" and "ppe" in tr and verdict(tr) == RED)
        for tr in tracks:
            if tr["class"] in ("machinery", "vehicle"):
                b = [ox + tr["box"][0] * sx, oy + tr["box"][1] * sy, ox + tr["box"][2] * sx, oy + tr["box"][3] * sy]
                d.rectangle(b, outline=AMBER + (255,), width=2)
                continue
            if tr["class"] != "person" or "ppe" not in tr:
                continue
            b = [ox + tr["box"][0] * sx, oy + tr["box"][1] * sy, ox + tr["box"][2] * sx, oy + tr["box"][3] * sy]
            col = verdict(tr)
            d.rectangle(b, outline=col + (255,), width=3 if col == RED else 2)
            words = [WORD_H.get(tr["ppe"], "? helmet")] + ([WORD_V.get(tr["vest"], "? vest")] if "vest" in tr else [])
            if tr.get("hazard"):
                words.append("near machine" if tr["hazard"] == "near_machine" else "in cone area")
            txt = f'#{tr["id"]} ' + " | ".join(words)
            f = self.f["label"]
            tw = d.textlength(txt, font=f)
            x = min(max(b[0], ox), ox + self.vw - tw - 8)
            lh = f.size + 6
            y = b[1] - lh
            for _ in range(4):
                if not any(x < q[2] and q[0] < x + tw + 8 and y < q[3] and q[1] < y + lh for q in placed):
                    break
                y -= lh + 2
            y = max(oy, y)
            if y < b[1] - lh:
                d.line([(x + 3, y + lh), (x + 3, b[1])], fill=col + (220,), width=1)
            placed.append((x, y, x + tw + 8, y + lh))
            d.rectangle([x, y, x + tw + 8, y + f.size + 6], fill=col + (235,))
            d.text((x + 4, y + 2), txt, font=f, fill=WHITE)

    def lanes(self, d, t, tracks, x, y, w, h):
        d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=PANEL + (255,))
        d.text((x + 12, y + 8), "DECISION OVER TIME  ·  per worker, last 6 s", font=self.f["title"], fill=(209, 213, 219))
        ids = sorted({tr["id"] for tr in tracks if tr["class"] == "person" and "ppe" in tr},
                     key=lambda i: (verdict(next(tr for tr in tracks if tr["id"] == i)) != RED, i))[:4]
        lx1, lx2 = x + 120, x + w - 14
        ty = y + 32
        rh = (h - 44) / 4
        if not ids:
            d.text((x + 12, ty + 6), "no worker in view", font=self.f["sub"], fill=MUTED)
        px = lambda tt: lx1 + (lx2 - lx1) * (1 - (t - tt) / self.LANE_S)
        col_h = {"helmet": GREEN, "no_helmet": RED, "other_headwear": RED}
        col_v = {"vest": GREEN, "no_vest": RED}
        for k, tid in enumerate(ids):
            ry = ty + k * rh
            d.text((x + 12, ry + rh / 2 - 10), f"#{tid}", font=self.f["lane"], fill=WHITE)
            bh = (rh - 10) / 2
            for j, (lab, cmap, idx) in enumerate((("helmet", col_h, 1), ("vest", col_v, 2))):
                by = ry + 3 + j * (bh + 2)
                d.rectangle([lx1, by, lx2, by + bh], fill=(31, 41, 55, 255))
                pts = [p for p in self.hist.get(tid, []) if p[0] >= t - self.LANE_S]
                for a_, b_ in zip(pts, pts[1:] + [(t, None, None)]):
                    c = cmap.get(a_[idx], GREY)
                    d.rectangle([px(a_[0]), by, max(px(a_[0]) + 1, px(b_[0])), by + bh], fill=c + (255,))
                d.text((lx1 - 52, by + bh / 2 - 8), lab, font=self.f["small"], fill=MUTED)
            for v in self.viol:                      # where the alert fired
                if v["track_id"] == tid and t - self.LANE_S <= v["t"] <= t and self.shown(v["t"]):
                    xx = px(v["t"])
                    d.polygon([(xx, ry + 1), (xx - 6, ry - 9), (xx + 6, ry - 9)], fill=WHITE)
                    d.line([(xx, ry), (xx, ry + rh - 6)], fill=WHITE, width=2)
        d.text((lx2 - 130, y + 8), "▼ alert raised", font=self.f["sub"], fill=(209, 213, 219))

    def feed(self, d, t, x, y, w, h):
        d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=PANEL + (255,))
        d.text((x + 12, y + 8), "INCIDENTS", font=self.f["title"], fill=(209, 213, 219))
        past = [v for v in self.viol if v["t"] <= t and self.shown(v["t"])]
        n = str(len(past))
        d.text((x + w - 12 - d.textlength(n, font=self.f["big"]), y + 2), n, font=self.f["big"], fill=WHITE)
        # one card per worker and moment: "not a hard hat | no vest" together, like the box labels
        groups = []
        for v in reversed(past):
            g = next((g for g in groups if g[0]["track_id"] == v["track_id"]
                      and abs(g[0]["t"] - v["t"]) <= 2.0), None)
            if g is not None:
                g.append(v)
            else:
                groups.append([v])
        thumbs = []
        cy = y + 40
        card_h = 108
        HOW = {"detected": "seen by the detector", "detected_other_headwear": "non-work headwear seen",
               "inferred_from_absence": "no vest seen on the torso"}
        for g in groups:
            if cy + card_h > y + h - 6:
                break
            g = sorted(g, key=lambda v: list(KINDS).index(v["_kind"]))     # helmet first, then vest
            v0 = max(g, key=lambda v: v["t"])
            col = RED if any(KINDS[v["_kind"]][2] == RED for v in g) else KINDS[g[0]["_kind"]][2]
            fresh = t - v0["t"] < 2.5
            d.rounded_rectangle([x + 8, cy, x + w - 8, cy + card_h - 6], radius=6,
                                fill=((55, 65, 81) if fresh else (31, 41, 55)) + (255,),
                                outline=col + (255,) if fresh else None, width=2)
            tx = x + 16
            crop = next((v["_crop"] for v in g if v.get("_crop") is not None), None)
            if crop is not None:
                th = card_h - 18
                tw = min(round(crop.width * th / crop.height), 80)
                thumbs.append((crop.resize((tw, th)), (x + 14, cy + 6), col))
                tx = x + 14 + tw + 10
            room = x + w - 14 - tx
            labs = [KINDS[v["_kind"]][0].lower() for v in g]
            title = f'#{v0["track_id"]}  ' + " | ".join(labs)
            ft = self.f["row"]
            if d.textlength(title, font=ft) > room:
                ft = font(True, 14)
            if d.textlength(title, font=ft) > room:                # two lines: id, then the words
                d.text((tx, cy + 4), f'#{v0["track_id"]}', font=ft, fill=col)
                d.text((tx, cy + 22), " | ".join(labs), font=ft, fill=col)
                ly = cy + 44
            else:
                d.text((tx, cy + 6), title, font=ft, fill=col)
                ly = cy + 30
            hows = []
            for v in g:
                hw = HOW.get(v.get("evidence_type"), "")
                if v["_kind"] == "machine" and v.get("gap_person_heights") is not None:
                    hw = f'{v["gap_person_heights"]:.1f} body heights away'
                if hw and hw not in hows:
                    hows.append(hw)
            fs = self.f["sub"]
            for hw in hows[: 2 if ly < cy + 40 else 1]:
                while d.textlength(hw, font=fs) > room and len(hw) > 4:
                    hw = hw[:-2]
                d.text((tx, ly), hw, font=fs, fill=WHITE)
                ly += 20
            held = max(v["t"] - v.get("t_start", v["t"]) for v in g)
            d.text((tx, max(ly + 2, cy + 56) if len(hows) < 2 else ly + 2),
                   fmt_t(v0["t"]) + (f"  ·  held {held:.1f} s" if held > 0 else ""), font=fs, fill=MUTED)
            cy += card_h
        if not past:
            d.text((x + 12, cy), "no incident yet", font=self.f["sub"], fill=MUTED)
        return thumbs

    def header(self, d, t, tracks, x, y, w, h):
        d.rounded_rectangle([x, y, x + w, y + h], radius=8, fill=PANEL + (255,))
        on = int(t * 2) % 2 == 0
        d.ellipse([x + 12, y + 14, x + 22, y + 24], fill=(RED if on else (127, 29, 29)) + (255,))
        d.text((x + 30, y + 9), "EDGE PERCEPTION AGENT", font=self.f["title"], fill=WHITE)
        tt = fmt_t(t)
        d.text((x + w - 12 - d.textlength(tt, font=self.f["sub"]), y + 9), tt, font=self.f["sub"], fill=MUTED)
        d.text((x + 12, y + 32), "YOLOv8n · ByteTrack · ONNX on CPU", font=self.f["sub"], fill=MUTED)
        persons = [tr for tr in tracks if tr["class"] == "person" and "ppe" in tr]
        vs = [verdict(tr) for tr in persons]
        cells = [("in view", len(persons), WHITE), ("OK", vs.count(GREEN), GREEN),
                 ("alert", vs.count(RED), RED if RED in vs else WHITE), ("?", vs.count(GREY), GREY)]
        cw = (w - 24) / 4
        for k, (lab, n, c) in enumerate(cells):
            cx = x + 12 + k * cw
            d.text((cx, y + 54), str(n), font=self.f["big"], fill=c)
            d.text((cx, y + 88), lab, font=self.f["sub"], fill=MUTED)

    def render(self, frame_bgr, t, tracks, sx, sy):
        M, AW, AH = self.M, 928, 522                  # fixed video area; the video is centred in it
        ox, oy = M + (AW - self.vw) // 2, M + (AH - self.vh) // 2
        canvas = Image.new("RGBA", (self.CW, self.CH), BG + (255,))
        ImageDraw.Draw(canvas).rectangle([M, M, M + AW, M + AH], fill=(0, 0, 0, 255))
        vid = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
        canvas.paste(vid, (ox, oy))
        ov = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        self.boxes(d, tracks, sx, sy, ox, oy)
        recent = [v for v in self.viol if 0 <= t - v["t"] <= 2.5 and self.shown(v["t"])]
        if recent:
            v = recent[-1]
            same = sorted({r["_kind"] for r in recent if r["track_id"] == v["track_id"]}, key=list(KINDS).index)
            title = " | ".join(KINDS[k][1] for k in same)
            col = RED if any(KINDS[k][2] == RED for k in same) else KINDS[same[0]][2]
            txt = f'ALERT  ·  worker #{v["track_id"]}  ·  {title}'
            d.rectangle([M, M + AH - 40, M + AW, M + AH], fill=col + (235,))
            d.text((M + 14, M + AH - 31), txt, font=self.f["banner"], fill=WHITE)
        rx, rw = M + AW + M, self.CW - (M + AW + M) - M
        self.header(d, t, tracks, rx, M, rw, 110)
        thumbs = self.feed(d, t, rx, M + 110 + 10, rw, self.CH - M - (M + 120))
        ly = M + AH + 10
        self.lanes(d, t, tracks, M, ly, AW, self.CH - M - ly)
        canvas = Image.alpha_composite(canvas, ov)
        dd = ImageDraw.Draw(canvas)
        for im, (ix, iy), col in thumbs:
            canvas.paste(im.convert("RGBA"), (int(ix), int(iy)))
            dd.rectangle([ix, iy, ix + im.width, iy + im.height], outline=col, width=2)
        return cv2.cvtColor(np.asarray(canvas.convert("RGB")), cv2.COLOR_RGB2BGR)

def parse_segments(s: str | None):
    if not s:
        return None
    return [tuple(float(x) for x in part.split("-")) for part in s.split(",")]


HEAD_CLASSES = {"helmet", "no_helmet", "head", "mask", "no_mask", "face", "other_headwear"}


def blur_faces(img, tracks, sx, sy, persist=None):
    """Blur every face in place, below the headwear so that hard hats and caps stay visible: the
    lower part of the head / helmet boxes the detector found, the mask boxes, and the face zone at
    the top of every person box (so a face is blurred even in frames where no head box was found).
    `persist` keeps each track's last head region for a few frames to avoid flicker."""
    H, W = img.shape[:2]
    regions = []
    for tr in tracks:
        x1, y1, x2, y2 = tr["box"]
        if tr["class"] in ("mask", "no_mask", "face"):
            regions.append((x1, y1, x2, y2))
        elif tr["class"] in ("helmet", "other_headwear"):  # box around the headwear: the face is below it
            h = y2 - y1
            regions.append((x1, y2 - 0.05 * h, x2, y2 + 1.0 * h))
        elif tr["class"] in HEAD_CLASSES:                  # bare-head box: blur its lower part
            regions.append((x1, y1 + 0.38 * (y2 - y1), x2, y2))
        elif tr["class"] == "person":
            h, w = y2 - y1, x2 - x1
            cx = (x1 + x2) / 2
            if h >= 2.0 * w:                              # full body: head ~ 1/7 of the height
                hh = min(0.24 * h, 1.1 * w)
                top, bot = 0.42, 1.05
            else:                                         # upper body / close-up: bigger head
                hh = min(0.45 * h, 0.9 * w)
                top, bot = 0.30, 1.0
            hw = max(0.36 * w, 0.55 * hh)
            regions.append((cx - 0.8 * hw, y1 + top * hh, cx + 0.8 * hw, y1 + bot * hh))
            if persist is not None:
                persist[tr.get("id")] = [regions[-1], 6]
    if persist is not None:
        live = {tr.get("id") for tr in tracks}
        for tid in list(persist):
            if tid not in live:
                persist[tid][1] -= 1
                if persist[tid][1] <= 0:
                    del persist[tid]
                else:
                    regions.append(persist[tid][0])
    for x1, y1, x2, y2 in regions:
        px, py = 0.10 * (x2 - x1), 0.04 * (y2 - y1)
        a, b = int(max(0, (x1 - px) * sx)), int(max(0, (y1 - py) * sy))
        c, d = int(min(W, (x2 + px) * sx)), int(min(H, (y2 + py) * sy))
        if c - a < 3 or d - b < 3:
            continue
        roi = img[b:d, a:c]
        k = max(3, (max(c - a, d - b) // 3) | 1)
        small = cv2.resize(roi, (max(1, (c - a) // 10), max(1, (d - b) // 10)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_LINEAR), (k, k), 0)
        mask = np.zeros((d - b, c - a), np.uint8)
        cv2.ellipse(mask, ((c - a) // 2, (d - b) // 2), ((c - a) // 2, (d - b) // 2), 0, 0, 360, 255, -1)
        roi[mask > 0] = blurred[mask > 0]
    return img


class PrivacyGuard:
    """Second, independent person detector used only for blurring: a generic COCO model at a
    low threshold also finds the people the PPE run did not track (behind a wall, far away,
    partly hidden), so their faces are blurred too. Needs ultralytics; off if it cannot load."""

    def __init__(self, weights="yolov8n.pt", conf=0.15):
        self.model = None
        try:
            from ultralytics import YOLO
            self.model = YOLO(weights)
        except Exception as e:                            # no ultralytics / no download: skip
            print(f"WARNING: privacy guard off, untracked people will not be blurred ({e})")
        else:
            print(f"privacy guard on: {weights}")
        self.conf = conf
        self.recent = []                                  # face zones of the last frames

    def hold(self, faces, frames=8):
        """Keep each bystander zone for a few frames: the guard can miss someone for a frame."""
        self.recent = [(f, n - 1) for f, n in self.recent if n > 1] + [(f, frames) for f in faces]
        return [f for f, _ in self.recent]

    def persons(self, img):
        if self.model is None:
            return []
        r = self.model.predict(img, conf=self.conf, classes=[0], imgsz=1280, verbose=False)[0]
        return [{"class": "person", "box": b} for b in r.boxes.xyxy.tolist()]


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def blur_all(img, tracks, sx, sy, persist=None, guard=None):
    """Blur the tracked workers' faces, then those of the people only the privacy guard found
    (a guard box matching a tracked worker is skipped: his face zone, which keeps the hard hat
    visible, is already done)."""
    blur_faces(img, tracks, sx, sy, persist)
    if guard is not None:
        known = [[t["box"][0] * sx, t["box"][1] * sy, t["box"][2] * sx, t["box"][3] * sy]
                 for t in tracks if t["class"] == "person"]
        extra = [g for g in guard.persons(img) if all(_iou(g["box"], k) < 0.4 for k in known)]
        blur_faces(img, guard.hold([bystander_face(g["box"]) for g in extra]), 1.0, 1.0)
    return img


def bystander_face(box):
    """Generous face zone for a person only the guard found (no hard-hat decision to keep
    readable): the full width of the box, from just under the top to below the chin."""
    x1, y1, x2, y2 = box
    h, w = y2 - y1, x2 - x1
    hh = min(0.24 * h, 1.1 * w) if h >= 2.0 * w else min(0.5 * h, 1.0 * w)
    return {"class": "face", "box": [x1, y1 + 0.12 * hh, x2, y1 + 1.15 * hh]}


def blur_evidence(run, frame_size, guard=None):
    """Blurred copies of the evidence crops of a run, in evidence_blur/ (crop margins as in
    SafetyMonitor._save_crop). Returns the list of written paths."""
    run = Path(run)
    W, H = frame_size
    tracks = {}
    with open(run / "tracks.jsonl") as f:
        for line in f:
            r = json.loads(line)
            tracks[r["frame"]] = r["tracks"]
    out_dir = run / "evidence_blur"
    out_dir.mkdir(exist_ok=True)
    written = []
    vfile = run / "violations.jsonl"
    for line in (open(vfile) if vfile.exists() else []):
        if not line.strip():
            continue
        v = json.loads(line)
        src = run / "evidence" / str(v.get("evidence", ""))
        if not v.get("evidence") or not src.exists():
            continue
        img = cv2.imread(str(src))
        x1, y1, x2, y2 = v["box"]
        mx, my = 0.25 * (x2 - x1), 0.15 * (y2 - y1)
        ox, oy = int(max(0, x1 - mx)), int(max(0, y1 - my))
        shifted = [dict(tr, box=[tr["box"][0] - ox, tr["box"][1] - oy, tr["box"][2] - ox, tr["box"][3] - oy])
                   for tr in tracks.get(v["frame"], [])]
        if not any(tr["class"] == "person" for tr in shifted):     # always cover the worker himself
            shifted.append({"class": "person", "box": [x1 - ox, y1 - oy, x2 - ox, y2 - oy]})
        blur_all(img, shifted, 1.0, 1.0, guard=guard)
        dst = out_dir / src.name
        cv2.imwrite(str(dst), img)
        written.append(str(dst))
    return sorted(written)


def blur_video(run, video, out, progress=None, guard=None):
    """Blur the faces of an already annotated video of a run (same frames as tracks.jsonl)."""
    run = Path(run)
    tracks = {}
    with open(run / "tracks.jsonl") as f:
        for line in f:
            r = json.loads(line)
            tracks[r["frame"]] = r["tracks"]
    cap = cv2.VideoCapture(str(video))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    proc = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                             "-s", f"{W}x{H}", "-r", f"{fps}", "-i", "-", "-c:v", "libx264", "-preset",
                             "veryfast", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                             str(out)], stdin=subprocess.PIPE)
    persist, i = {}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        blur_all(frame, tracks.get(i, []), 1.0, 1.0, persist, guard)
        proc.stdin.write(frame.tobytes())
        if progress is not None and i % 10 == 0:
            progress(i, n)
        i += 1
    cap.release()
    proc.stdin.close()
    proc.wait()
    return out


def render(run, out, video=None, layout="console", width=1280, segments=None, frames=None,
           max_frames=None, progress=None, blur=True, guard=None):
    """Draw a run folder of epa.pipeline as a dashboard video (or PNG previews with `frames`)."""
    run = Path(run)
    summary = json.loads((run / "summary.json").read_text())
    video = video or summary["source"]
    tracks = {}
    with open(run / "tracks.jsonl") as f:
        for line in f:
            r = json.loads(line)
            tracks[r["frame"]] = r
    vfile = run / "violations.jsonl"
    viol = [json.loads(l) for l in open(vfile) if l.strip()] if vfile.exists() else []

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or summary.get("fps_source", 25)
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if max_frames is None:
        max_frames = summary.get("frames") or n_total or 10 ** 9
    dur = summary.get("duration_s") or len(tracks) / fps
    if layout == "console":
        W = 928                                       # video area inside the 1280x720 canvas
        H = round(H0 * W / W0 / 2) * 2
        if H > 522:                                   # portrait / tall video: fit the height
            H = 522
            W = round(W0 * H / H0 / 2) * 2
        dash = Console(W, H, dur, viol)
        OW, OH = Console.CW, Console.CH
    else:
        W = width
        H = round(H0 * W / W0 / 2) * 2
        dash = Dashboard(W, H, dur, viol)
        OW, OH = W, H
    sx, sy = W / W0, H / H0

    previews = [float(x) for x in frames.split(",")] if frames else None
    segs = parse_segments(segments)
    keep = (lambda t: any(s0 <= t < s1 for s0, s1 in segs)) if segs else (lambda t: True)
    dash.shown = keep

    proc = None
    if previews is None:
        proc = subprocess.Popen([ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo",
                                 "-pix_fmt", "bgr24", "-s", f"{OW}x{OH}", "-r", f"{fps}", "-i", "-",
                                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                                stdin=subprocess.PIPE)
    by_frame = {}
    for v in dash.viol:
        by_frame.setdefault(v["frame"], []).append(v)

    def grab(small, i):                     # crop of each worker at the moment of his alert
        for v in by_frame.get(i, []):
            x1, y1, x2, y2 = v["box"]
            px, py = 0.12 * (x2 - x1), 0.06 * (y2 - y1)
            b = (max(0, (x1 - px) * sx), max(0, (y1 - py) * sy), min(W, (x2 + px) * sx), min(H, (y2 + py) * sy))
            if b[2] - b[0] > 4 and b[3] - b[1] > 4:
                v["_crop"] = Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)).crop(tuple(map(int, b)))

    persist = {}
    i, n_out = 0, 0
    while i < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        small = cv2.resize(frame, (W, H))
        trk = tracks.get(i, {}).get("tracks", [])
        if blur:
            blur_all(small, trk, sx, sy, persist, guard)
        grab(small, i)                                  # evidence crops are taken after the blur
        if hasattr(dash, "observe"):
            dash.observe(t, trk)
        if previews is not None:
            hit = [pt for pt in previews if abs(pt - t) < 0.5 / fps]
            if hit:
                vis = dash.render(small, t, trk, sx, sy)
                name = Path(out).with_suffix("").as_posix() + f"_{hit[0]:.1f}.png"
                cv2.imwrite(name, vis)
                print("wrote", name)
            if t > max(previews) + 1:
                break
        elif keep(t):
            vis = dash.render(small, t, trk, sx, sy)
            proc.stdin.write(vis.tobytes())
            n_out += 1
        if progress is not None and i % 10 == 0:
            progress(i, min(max_frames, n_total or max_frames))
        i += 1
    cap.release()
    if proc:
        proc.stdin.close()
        proc.wait()
        print(f"wrote {out}: {n_out} frames, {n_out / fps:.1f} s")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", help="output folder of epa.pipeline (tracks.jsonl, violations.jsonl, summary.json)")
    p.add_argument("--video", default=None, help="original video (default: 'source' in summary.json)")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--layout", choices=["console", "overlay"], default="console",
                   help="console: video + incident feed + per-worker decision lanes; overlay: HUD on the video")
    p.add_argument("--segments", default=None, help="keep only these seconds, e.g. 16.2-27.8,57.8-87.1")
    p.add_argument("--frames", default=None, help="save PNG previews at these seconds instead, e.g. 20,60")
    p.add_argument("--no-blur", action="store_true", help="keep faces visible (faces are blurred by default)")
    p.add_argument("--privacy-model", default="yolov8n.pt",
                   help="extra person detector for blurring untracked people ('none' to skip)")
    a = p.parse_args()
    guard = PrivacyGuard(a.privacy_model) if not a.no_blur and a.privacy_model != "none" else None
    render(a.run, a.out, a.video, a.layout, a.width, a.segments, a.frames, blur=not a.no_blur, guard=guard)


if __name__ == "__main__":
    main()
