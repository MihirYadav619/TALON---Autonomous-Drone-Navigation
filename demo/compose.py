"""Edit recorded takes into the final demo video (1920x1080, 30 fps, H.264, no audio).

Everything shown comes from the take's own logs:
  * main view     the AirSim window (airsim.mp4)
  * inset         the stack's onboard perception feed (feed.mp4)
  * HUD           telemetry.jsonl (mode, altitude, speed, target)
  * mini-map      telemetry positions + landmarks.jsonl (what memory holds at that moment)
  * captions      cues.jsonl (operator command) + narrations.jsonl (stack's reply)
Transit stretches are sped up per scenario step and labelled on screen ("3x").

Usage:
    python demo/compose.py --take ../demo_output/runs/city_take3:City \
                           --take ../demo_output/runs/nh_take2:Neighborhood \
                           --out ../demo_output/TALON_demo.mp4
"""

import argparse
import bisect
import json
import math
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from record import FFMPEG  # noqa: E402

W, H, FPS = 1920, 1080, 30
FONT_DIR = r"C:\Windows\Fonts"


def font(name, size):
    return ImageFont.truetype(os.path.join(FONT_DIR, name), size)


F_TITLE = font("segoeuib.ttf", 76)
F_SUB = font("segoeuisl.ttf", 36)
F_SEC = font("segoeuib.ttf", 58)
F_CAP = font("seguisb.ttf", 34)
F_REPLY = font("segoeui.ttf", 26)
F_HUD = font("consola.ttf", 24)
F_HUDB = font("consolab.ttf", 24)
F_SMALL = font("segoeui.ttf", 22)
F_BADGE = font("segoeuib.ttf", 30)

ACCENT = (64, 200, 255)
WHITE = (240, 244, 248)
DIM = (160, 170, 182)
PANEL = (12, 16, 22, 238)
GEMINI = (178, 150, 255)          # Gemini copilot lines
LISTEN = 2.4                      # s of "listening" shown before each voice command is sent

# Replies worth surfacing as captions; cadence / obstacle chatter is left out.
REPLY_EVENTS = ("INTERRUPTION_HANDLED", "ORBIT_COMPLETED", "WAYPOINT_REACHED",
                "EMERGENCY_HOVER", "ALTITUDE_ADJUSTED", "TAKEOFF_COMPLETED",
                # camera-grounded tasks (Neighborhood)
                "TASK_PLAN", "TASK_STARTED", "TARGET_SEARCH", "TARGET_FOUND", "TASK_PROGRESS",
                "TASK_COMPLETE", "TASK_FAILED", "TARGET_NOT_FOUND", "QUERY_REPLY", "TASK_ALTITUDE",
                "TASK_HEADING", "TASK_UNKNOWN", "TASK_STOPPED", "TASK_PHOTO",
                # map mission
                "OVERHEAD_SNAPSHOT", "ROUTE_PLANNED", "MAP_READY", "LANE_START", "LANE_DONE", "COUNT_DONE",
                "COPILOT")                     # Gemini copilot remarks (live Gemini output)


HOUSE_WORD = "house"
LOG_EVENTS = ("TARGET_SEARCH", "TARGET_FOUND", "TASK_PROGRESS", "TASK_COMPLETE", "TASK_FAILED",
              "TARGET_NOT_FOUND", "QUERY_REPLY", "ORBIT_COMPLETED", "TAKEOFF_COMPLETED",
              "OVERHEAD_SNAPSHOT", "ROUTE_PLANNED", "MAP_READY", "LANE_DONE", "COUNT_DONE")


def jl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def clean_reply(ev):
    m = ev.get("message") or ""
    if m.startswith("Operator Interruption ["):
        intent = m[len("Operator Interruption ["):m.index("]")]
        body = m[m.index("]:") + 2:].strip()
        if " (Target:" in body:
            body = body[:body.index(" (Target:")]
        return f"[{intent}] {body}"
    m = m.replace("Gemini copilot: ", "")
    return m.replace(" [Gemini]", "").replace("[Gemini] ", "").strip()


def find_subwindow(video):
    """AirSim draws the camera sub-window with a bright green border; return its inside
    (x0, y0, x1, y1) in the recording's pixels, or None."""
    cap = cv2.VideoCapture(video)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for k in (n // 2, n // 3, 2 * n // 3, n // 5):
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, f = cap.read()
        if not ok:
            continue
        h, w = f.shape[:2]
        q = f[h // 2:, :w // 2].astype(int)                      # it sits bottom-left
        g = (q[:, :, 1] > 200) & (q[:, :, 0] < 130) & (q[:, :, 2] < 130)
        rows, cols = np.nonzero(g.sum(1) > 0.5 * g.shape[1] * 0.2), np.nonzero(g.sum(0) > 0.5 * g.shape[0] * 0.2)
        if len(rows[0]) < 2 or len(cols[0]) < 2:
            continue
        y0, y1 = rows[0].min() + h // 2, rows[0].max() + h // 2
        x0, x1 = cols[0].min(), cols[0].max()
        if (x1 - x0) > 100 and (y1 - y0) > 60:
            return (x0 + 5, y0 + 5, x1 - 4, y1 - 4)
    return None


class Take:
    def __init__(self, path, label):
        self.path, self.label = path, label
        self.rec = json.load(open(os.path.join(path, "recording.json")))
        self.cues = [c for c in jl(os.path.join(path, "cues.jsonl")) if c["kind"] == "step"]
        end = [c for c in jl(os.path.join(path, "cues.jsonl")) if c["kind"] == "run_end"]
        self.verdict = end[-1].get("verdict", "?") if end else "?"
        self.tel = jl(os.path.join(path, "telemetry.jsonl"))
        self.tel_t = [r["t"] for r in self.tel]
        self.nar = [n for n in jl(os.path.join(path, "narrations.jsonl")) if n.get("event_type") in REPLY_EVENTS]
        self.lms = jl(os.path.join(path, "landmarks.jsonl"))
        self.lm_t = [r["t"] for r in self.lms]
        self.t0 = self.rec["t_start"]
        # map extent from the whole flight + landmarks
        pts = [r["position"][:2] for r in self.tel]
        for snap in self.lms[-1:]:
            pts += [l["pos"][:2] for l in snap["landmarks"]]
        pts = np.array(pts) if pts else np.zeros((1, 2))
        lo, hi = pts.min(0) - 15, pts.max(0) + 15
        span = max(hi - lo)
        c = (lo + hi) / 2
        self.map_lo, self.map_span = c - span / 2, span
        # overlay layers the stack saved during the take (boxes, labels, heading tape as RGBA)
        self.ov = jl(os.path.join(path, "overlay", "index.jsonl"))
        self.ov_t = [o["t"] for o in self.ov]
        self._ov_cache = (None, None)
        self.subwin = None          # camera sub-window rectangle in the simulator recording
        if self.ov:
            self.subwin = find_subwindow(os.path.join(path, "airsim.mp4"))

    def overlay_at(self, t):
        """Newest overlay layer drawn before t: (bgr float, alpha float, yaw) or None."""
        i = bisect.bisect_right(self.ov_t, t) - 1
        if i < 0:
            return None
        if self._ov_cache[0] != i:
            img = cv2.imread(os.path.join(self.path, "overlay", self.ov[i]["file"]), cv2.IMREAD_UNCHANGED)
            if img is None:
                return None
            self._ov_cache = (i, (img[:, :, :3].astype(np.float32), img[:, :, 3:4].astype(np.float32) / 255.0,
                                  self.ov[i]["yaw"]))
        return self._ov_cache[1]

    def yaw_at(self, t):
        """Heading interpolated between 10 Hz telemetry samples (radians)."""
        i = bisect.bisect_left(self.tel_t, t)
        if i <= 0 or i >= len(self.tel):
            return self.tel_at(t).get("yaw", 0.0)
        a, b = self.tel[i - 1], self.tel[i]
        f = (t - a["t"]) / max(b["t"] - a["t"], 1e-6)
        d = (b["yaw"] - a["yaw"] + math.pi) % (2 * math.pi) - math.pi
        return a["yaw"] + f * d

    def tel_at(self, t):
        i = bisect.bisect_left(self.tel_t, t)
        i = min(max(i, 0), len(self.tel) - 1)
        return self.tel[i] if self.tel else {}

    def landmarks_at(self, t):
        i = bisect.bisect_right(self.lm_t, t) - 1
        return self.lms[i]["landmarks"] if i >= 0 else []

    def segments(self):
        """(src_t0, src_t1, speed, cue) covering the take; gaps between steps play at 1x."""
        segs = []
        first = self.cues[0]["t"] - 1.5
        prev = first
        for c in self.cues:
            t_sent = min(c.get("t_sent", c["t"]), c["t"])
            if t_sent > prev + 0.05:
                segs.append((prev, t_sent, 1.0, None))
            if c["t"] - t_sent > 0.05:
                # command sent, stack still interpreting it: keep the caption up;
                # long waits (Gemini under load) are sped up and badged like transit
                wait = c["t"] - t_sent
                segs.append((t_sent, c["t"], 1.0 if wait < 5 else 3.0, dict(c, _waiting=True)))
            if c["do"] == "voice" and c.get("t_upload"):
                # speaking and transcription at real speed (a stalled request is shortened)
                t_heard = c["t_upload"] + (c.get("ack_latency") or c.get("transcribe_s") or 2.0)
                t_heard = min(t_heard, c["t_end"])
                wait = t_heard - c["t_upload"]
                segs.append((c["t"], c["t_upload"], 1.0, c))
                segs.append((c["t_upload"], t_heard, 1.0 if wait < 6 else wait / 4.0, dict(c, _waiting=True, section=None)))
                segs.append((t_heard, c["t_end"], float(c.get("speedup", 1.0)), dict(c, _heard=True, section=None)))
            else:
                segs.append((c["t"], c["t_end"], float(c.get("speedup", 1.0)), c))
            prev = c["t_end"]
        segs.append((prev, prev + 2.0, 1.0, None))
        # the operator speaking: LISTEN s before each voice command, always at 1x
        for c in self.cues:
            if c.get("do") != "voice":
                continue
            a, b = c.get("t_sent", c["t"]) - LISTEN, c.get("t_sent", c["t"])
            cut = []
            for (s0, s1, sp, cu) in segs:
                if s1 <= a or s0 >= b:
                    cut.append((s0, s1, sp, cu))
                    continue
                if s0 < a:
                    cut.append((s0, a, sp, cu))
                if s1 > b:
                    cut.append((b, s1, sp, cu))
            cut.append((a, b, 1.0, dict(c, _listening=True)))
            segs = sorted(cut, key=lambda g: g[0])
        return segs


# ------------------------------------------------------------------ drawing
def draw_mic(d, x, y, col, s=1.0):
    """Microphone glyph with its top-left at (x, y), about 26x40 px at s=1."""
    w, h = 14 * s, 22 * s
    d.rounded_rectangle([x + 6 * s, y, x + 6 * s + w, y + h], radius=7 * s, fill=col)
    d.arc([x, y + 8 * s, x + 26 * s, y + 32 * s], 0, 180, fill=col, width=max(2, int(3 * s)))
    d.line([x + 13 * s, y + 32 * s, x + 13 * s, y + 39 * s], fill=col, width=max(2, int(3 * s)))
    d.line([x + 6 * s, y + 39 * s, x + 20 * s, y + 39 * s], fill=col, width=max(2, int(3 * s)))


def heard_words(text, frac):
    """The words of `text` heard so far, `frac` (0..1) of the way through the utterance."""
    words = text.split()
    return " ".join(words[:int(math.ceil(len(words) * max(0.0, min(1.0, frac))))])


def rounded(draw, box, fill, r=14):
    draw.rounded_rectangle(box, radius=r, fill=fill)


def card(title, subtitle_lines, bg=(8, 12, 18)):
    img = Image.new("RGB", (W, H), bg)
    d = ImageDraw.Draw(img)
    d.rectangle([0, H // 2 - 200, 12, H // 2 + 200], fill=ACCENT)
    y = H // 2 - 150
    d.text((140, y), title, font=F_TITLE, fill=WHITE)
    y += 120
    for line in subtitle_lines:
        d.text((144, y), line, font=F_SUB, fill=DIM)
        y += 54
    return np.array(img)[:, :, ::-1]


def wrap(text, fnt, width, draw):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        trial = (cur + " " + w_).strip()
        if draw.textlength(trial, font=fnt) <= width:
            cur = trial
        else:
            lines.append(cur)
            cur = w_
    if cur:
        lines.append(cur)
    return lines


def draw_minimap(d, take, t, box):
    x0, y0, x1, y1 = box
    rounded(d, box, PANEL)
    d.text((x0 + 16, y0 + 10), "MAP  (top-down, NED x/y)", font=F_SMALL, fill=DIM)
    pad = 16
    mx0, my0, mx1, my1 = x0 + pad, y0 + 44, x1 - pad, y1 - pad
    size = min(mx1 - mx0, my1 - my0)

    def to_px(p):
        # North (x) up, East (y) right
        u = (p[1] - take.map_lo[1]) / take.map_span
        v = (p[0] - take.map_lo[0]) / take.map_span
        return (mx0 + u * size, my0 + (1 - v) * size)

    colors = {"tree": (90, 190, 110), "blue building": (80, 150, 255), "tower": (255, 200, 80),
              "fountain": (120, 230, 230), "car": (255, 120, 120), "house": (230, 170, 255),
              "stop sign": (255, 80, 80), "truck": (255, 160, 90)}
    for l in take.landmarks_at(t):
        if (l.get("count") or 0) < 3:
            continue
        px, py = to_px(l["pos"])
        col = colors.get(l["name"], (200, 200, 200))
        r = 5 if l["name"] == "tree" else 8
        d.ellipse([px - r, py - r, px + r, py + r], fill=col)
    trail = [r["position"] for r in take.tel if r["t"] <= t][::3]
    if len(trail) > 1:
        d.line([to_px(p) for p in trail], fill=ACCENT, width=3)
    cur = take.tel_at(t)
    if cur.get("position"):
        px, py = to_px(cur["position"])
        yaw = cur.get("yaw", 0.0)
        tip = (px + 14 * math.sin(yaw), py - 14 * math.cos(yaw))
        d.ellipse([px - 7, py - 7, px + 7, py + 7], fill=WHITE)
        d.line([(px, py), tip], fill=WHITE, width=3)
    # legend
    ly = y1 - 34
    lx = x0 + 16
    for name in ("blue building", "tower", "fountain", "car", "house", "tree"):
        if any(l["name"] == name and (l.get("count") or 0) >= 3 for l in take.landmarks_at(t)):
            d.ellipse([lx, ly + 6, lx + 12, ly + 18], fill=colors[name])
            d.text((lx + 18, ly), name, font=F_SMALL, fill=DIM)
            lx += 28 + int(d.textlength(name, font=F_SMALL)) + 10


def draw_hud(d, tel, box, fill=PANEL):
    x0, y0, x1, y1 = box
    if HOUSE_WORD != "house" and tel.get("active_target"):          # city takes say "building"
        tel = dict(tel, active_target=str(tel["active_target"]).replace("house", HOUSE_WORD))
    rounded(d, box, fill)
    rows = [
        ("MODE", str(tel.get("mode", "-"))),
        ("TARGET", str(tel.get("active_target") or "-")[:22]),
        ("ALT", f"{tel.get('altitude', 0):6.1f} m"),
        ("SPEED", f"{tel.get('speed', 0):6.1f} m/s"),
        ("PERCEPTION", f"{tel.get('fps', 0):4.1f} fps  {tel.get('perception_engine', '')}"),
    ]
    if tel.get("is_orbiting"):
        rows.append(("ORBIT", f"{tel.get('revolution_count', 0):.2f} rev  r={tel.get('orbit_radius') or 0:.0f} m"))
    y = y0 + 14
    for k, v in rows:
        d.text((x0 + 18, y), k, font=F_HUD, fill=DIM)
        d.text((x0 + 170, y), v, font=F_HUDB, fill=WHITE)
        y += 34


def render_frame(base, feed, take, t, cue, speed, section_alpha, env_label):
    frame = cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)
    img = Image.fromarray(frame[:, :, ::-1]).convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    tel = take.tel_at(t)

    # top-left: environment + HUD
    rounded(d, (30, 28, 470, 78), PANEL)
    d.text((48, 34), f"TALON  ·  {env_label}", font=F_BADGE, fill=ACCENT)
    draw_hud(d, tel, (30, 92, 470, 92 + 30 + 34 * (6 if tel.get("is_orbiting") else 5)))

    # top-right: mini-map
    draw_minimap(d, take, t, (W - 450, 28, W - 30, 468))

    # bottom-right: perception inset
    fw, fh = 480, 360
    fx, fy = W - fw - 30, H - fh - 150
    rounded(d, (fx - 8, fy - 40, fx + fw + 8, fy + fh + 8), PANEL)
    engine = {"segmentation": "AirSim ground-truth segmentation + depth",
              "coco": "YOLOv8n (COCO) + depth"}.get(tel.get("perception_engine"), "perception + depth")
    d.text((fx + 4, fy - 36), f"Onboard perception ({engine})", font=F_SMALL, fill=DIM)

    # speed badge
    if speed > 1.01:
        rounded(d, (W // 2 - 60, 30, W // 2 + 60, 82), (255, 180, 40, 220))
        d.text((W // 2 - 30, 36), f"{speed:g}x", font=F_BADGE, fill=(20, 20, 20))

    # bottom caption: operator command + latest stack reply within this step
    if cue is not None:
        cap = cue.get("caption") or ""
        replies = [n for n in take.nar if cue.get("t_sent", cue["t"]) - 0.5 <= n["t"] <= t]
        reply = clean_reply(replies[-1]) if replies else ""
        if cue.get("_waiting") and cue["do"] == "chat":
            reply = "interpreting command…"
        lines = wrap(cap, F_CAP, W - 700, d)[:2]
        rlines = wrap("System: " + reply, F_REPLY, W - 700, d)[:2] if reply else []
        bh = 24 + 46 * len(lines) + 36 * len(rlines) + 16
        rounded(d, (30, H - 30 - bh, W - 560, H - 30), (8, 10, 14, 215))
        y = H - 30 - bh + 16
        for ln in lines:
            d.text((56, y), ln, font=F_CAP, fill=WHITE)
            y += 46
        for ln in rlines:
            d.text((56, y), ln, font=F_REPLY, fill=ACCENT)
            y += 36

    img = Image.alpha_composite(img, over)
    out = np.array(img.convert("RGB"))[:, :, ::-1].copy()
    inset = cv2.resize(feed, (fw, fh), interpolation=cv2.INTER_LINEAR)
    out[fy:fy + fh, fx:fx + fw] = inset

    # section chapter overlay (fades out)
    if section_alpha > 0 and cue is not None and cue.get("section"):
        band = out.copy()
        cv2.rectangle(band, (0, H // 2 - 70), (W, H // 2 + 70), (10, 12, 16), -1)
        out = cv2.addWeighted(band, 0.75 * section_alpha, out, 1 - 0.75 * section_alpha, 0)
        pimg = Image.fromarray(out[:, :, ::-1])
        pd = ImageDraw.Draw(pimg)
        txt = cue["section"]
        tw = pd.textlength(txt, font=F_SEC)
        col = tuple(int(c * section_alpha + 30 * (1 - section_alpha)) for c in WHITE)
        pd.text(((W - tw) / 2, H // 2 - 40), txt, font=F_SEC, fill=col)
        out = np.array(pimg)[:, :, ::-1].copy()
    return out


def render_frame_split(base, feed, take, t, cue, speed, section_alpha, env_label):
    """Side-by-side layout for presenting: simulator view (left) and the drone's own camera
    with its detections (right), HUD + map under the camera, command caption under the sim."""
    out = np.full((H, W, 3), (18, 14, 12), np.uint8)                 # BGR of a near-black slate
    sx, sy, sw, sh = 24, 96, 1216, 684                                # simulator view, 16:9
    smooth = take.subwin is not None and take.ov
    cx, cy, cw = 1264, 96, 632
    ch = 356 if smooth else 474                                       # 16:9 sub-window / 4:3 feed
    bh0, bw0 = base.shape[:2]
    if smooth:
        # the drone camera at the simulator's frame rate (its sub-window), with the stack's
        # overlay layer on top; the layer is moved by the heading change since it was drawn
        x0, y0, x1, y1 = take.subwin
        cam = cv2.resize(base[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        ov = take.overlay_at(t)
        if ov is not None:
            col, alpha, oyaw = ov
            col = cv2.resize(col, (cw, ch), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(alpha, (cw, ch), interpolation=cv2.INTER_LINEAR)[:, :, None]
            dyaw = (take.yaw_at(t) - oyaw + math.pi) % (2 * math.pi) - math.pi
            shift = -dyaw * (cw / 2.0)                                # 90 deg FOV: cw/2 px per radian
            band = int(ch * 52 / 360)                                 # heading tape stays put
            if abs(shift) >= 1:
                M = np.float32([[1, 0, shift], [0, 1, 0]])
                col[band:] = cv2.warpAffine(col[band:], M, (cw, ch - band), borderValue=0)
                alpha[band:, :, 0] = cv2.warpAffine(alpha[band:, :, 0], M, (cw, ch - band), borderValue=0)
            cam = cam * (1 - alpha) + col * alpha
        out[cy:cy + ch, cx:cx + cw] = cam.clip(0, 255).astype(np.uint8)
    else:
        out[cy:cy + ch, cx:cx + cw] = cv2.resize(feed, (cw, ch), interpolation=cv2.INTER_LINEAR)
    base = base[:int(bh0 * 0.94), :int(bw0 * 0.94)]                   # drop AirSim's record button
    scale = sw / base.shape[1]                                        # (bottom-right corner), keep 16:9
    out[sy:sy + sh, sx:sx + sw] = cv2.resize(base, (sw, sh), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(out[:, :, ::-1]).convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    tel = take.tel_at(t)

    d.text((sx, 30), f"TALON  ·  {env_label}", font=F_BADGE, fill=ACCENT)
    d.text((sx + 360, 40), "Simulator view (AirSim)", font=F_SMALL, fill=DIM)
    d.text((cx, 40), "Drone camera: what TALON sees", font=F_SMALL, fill=DIM)
    if speed > 1.01:
        rounded(d, (sx + sw - 120, sy + 16, sx + sw - 16, sy + 64), (255, 180, 40, 220))
        d.text((sx + sw - 96, sy + 20), f"{speed:g}x", font=F_BADGE, fill=(20, 20, 20))

    hud_h = 30 + 34 * (6 if tel.get("is_orbiting") else 5)
    if smooth:
        # the HUD covers the sub-window's own copy of the camera inside the simulator view
        x0, y0, x1, y1 = take.subwin
        rx0, ry1 = sx + x0 * scale - 10, sy + y1 * scale + 10
        box = (int(rx0), int(ry1 - hud_h), int(rx0 + 540), int(ry1))
        draw_hud(d, tel, box, fill=(16, 20, 26, 255))            # opaque: hides the sub-window
        my0 = cy + ch + 16
    else:
        draw_hud(d, tel, (cx, cy + ch + 16, cx + cw, cy + ch + 16 + hud_h))
        my0 = cy + ch + 16 + 30 + 34 * 6 + 16
    # mission chat: only what has been said so far (operator, Gemini copilot, TALON), newest last;
    # nothing about commands still to come
    ly0 = my0
    rounded(d, (cx, ly0, cx + cw, H - 24), PANEL)
    d.text((cx + 18, ly0 + 10), "MISSION CHAT", font=F_SMALL, fill=DIM)
    items = [(c.get("t_sent", c["t"]), "You", c.get("text") or "") for c in take.cues
             if c.get("do") in ("voice", "chat") and c.get("t_sent", c["t"]) <= t]
    items += [(n["t"], "Gemini" if n.get("event_type") == "COPILOT" else "TALON", clean_reply(n))
              for n in take.nar if n["t"] <= t and n.get("event_type") in LOG_EVENTS + ("COPILOT",)]
    items.sort(key=lambda i: i[0])
    who_col = {"You": WHITE, "Gemini": GEMINI, "TALON": ACCENT}
    blocks = []
    for _, who, msg in items:
        body = f'"{msg}"' if who == "You" else msg
        blocks.append((who, wrap(body, F_SMALL, cw - 130, d)[:3]))
    room = H - 24 - (ly0 + 48)
    used, shown = 0, []
    for who, lines in reversed(blocks):
        need = 30 * len(lines) + 8
        if used + need > room:
            break
        shown.append((who, lines))
        used += need
    y = ly0 + 46
    for who, lines in reversed(shown):
        if who == "You":
            draw_mic(d, cx + 20, y + 3, WHITE, 0.62)
            d.text((cx + 44, y), "You", font=F_SMALL, fill=WHITE)
        else:
            d.text((cx + 18, y), who, font=F_SMALL, fill=who_col[who])
        for ln in lines:
            d.text((cx + 112, y), ln, font=F_SMALL, fill=WHITE if who == "TALON" else who_col[who])
            y += 30
        y += 8

    if cue is not None and cue.get("do") == "voice":
        # the operator speaks the command; TALON (and the Gemini copilot) answer underneath
        y0 = sy + sh + 16
        rounded(d, (sx, y0, sx + sw, H - 24), (8, 10, 14, 235))
        text = cue.get("text") or ""
        if cue.get("_listening"):
            k = (t - (cue.get("t_sent", cue["t"]) - LISTEN)) / LISTEN       # 0..1 through the window
            pulse = 0.5 + 0.5 * math.sin(t * 9.0)
            draw_mic(d, sx + 28, y0 + 22, (255, int(90 + 80 * pulse), int(90 + 80 * pulse)), 1.1)
            heard = heard_words(text, (k - 0.15) / 0.8)
            if not heard:
                line = "Listening\u2026"
            elif heard != text:
                line = '"' + heard + "\u2026"
            else:
                line = '"' + heard + '"'
            for i, ln in enumerate(wrap(line, F_CAP, sw - 120, d)[:2]):
                d.text((sx + 76, y0 + 18 + 46 * i), ln, font=F_CAP, fill=WHITE)
        else:
            draw_mic(d, sx + 28, y0 + 22, (120, 220, 140), 1.1)
            y = y0 + 18
            for ln in wrap(f'"{text}"', F_CAP, sw - 120, d)[:2]:
                d.text((sx + 76, y), ln, font=F_CAP, fill=WHITE)
                y += 46
            replies = [n for n in take.nar if cue.get("t_sent", cue["t"]) - 0.5 <= n["t"] <= t]
            if cue.get("_waiting") or not replies:
                who, reply, col = "TALON", "understanding the command\u2026", DIM
            else:
                n = replies[-1]
                gem = n.get("event_type") == "COPILOT"
                who, reply, col = ("Gemini" if gem else "TALON"), clean_reply(n), (GEMINI if gem else ACCENT)
            for ln in wrap(f"{who}: {reply}", F_REPLY, sw - 60, d)[:3]:
                d.text((sx + 28, y), ln, font=F_REPLY, fill=col)
                y += 36
    elif cue is not None:
        cap = cue.get("caption") or ""
        replies = [n for n in take.nar if cue.get("t_sent", cue["t"]) - 0.5 <= n["t"] <= t]
        reply = clean_reply(replies[-1]) if replies else ""
        if cue.get("_waiting") and cue["do"] == "chat":
            reply = "interpreting command…"
        lines = wrap(cap, F_CAP, sw - 60, d)[:2]
        rlines = wrap("TALON: " + reply, F_REPLY, sw - 60, d)[:3] if reply else []
        y0 = sy + sh + 16
        rounded(d, (sx, y0, sx + sw, H - 24), (8, 10, 14, 235))
        y = y0 + 18
        for ln in lines:
            d.text((sx + 28, y), ln, font=F_CAP, fill=WHITE)
            y += 46
        for ln in rlines:
            d.text((sx + 28, y), ln, font=F_REPLY, fill=ACCENT)
            y += 36

    img = Image.alpha_composite(img, over)
    out = np.array(img.convert("RGB"))[:, :, ::-1].copy()
    if section_alpha > 0 and cue is not None and cue.get("section"):
        band = out.copy()
        cv2.rectangle(band, (0, H // 2 - 70), (W, H // 2 + 70), (10, 12, 16), -1)
        out = cv2.addWeighted(band, 0.75 * section_alpha, out, 1 - 0.75 * section_alpha, 0)
        pimg = Image.fromarray(out[:, :, ::-1])
        pd = ImageDraw.Draw(pimg)
        txt = cue["section"]
        tw = pd.textlength(txt, font=F_SEC)
        col = tuple(int(c * section_alpha + 30 * (1 - section_alpha)) for c in WHITE)
        pd.text(((W - tw) / 2, H // 2 - 40), txt, font=F_SEC, fill=col)
        out = np.array(pimg)[:, :, ::-1].copy()
    return out


LAYOUT = {"render": render_frame}


class SourceReader:
    """Sequential reader returning the frame for a monotonically increasing source time."""

    def __init__(self, path, t0):
        self.cap = cv2.VideoCapture(path)
        self.t0, self.idx, self.frame = t0, -1, None

    def at(self, t):
        want = int(round((t - self.t0) * FPS))
        while self.idx < want:
            ok, f = self.cap.read()
            if not ok:
                break
            self.idx += 1
            self.frame = f
        return self.frame


def write_take(enc, take, stats):
    sim = SourceReader(os.path.join(take.path, "airsim.mp4"), take.t0)
    feed = SourceReader(os.path.join(take.path, "feed.mp4"), take.t0)
    for (s0, s1, speed, cue) in take.segments():
        n_out = max(1, int((s1 - s0) / speed * FPS))
        for j in range(n_out):
            t = s0 + j * speed / FPS
            base, fd = sim.at(t), feed.at(t)
            if base is None or fd is None:
                continue
            out_elapsed = j / FPS
            alpha = 0.0
            if cue is not None and cue.get("section") and not cue.get("_listening") and not cue.get("_waiting"):
                alpha = 1.0 if out_elapsed < 1.2 else max(0.0, 1 - (out_elapsed - 1.2) / 0.5)
            enc.stdin.write(LAYOUT["render"](base, fd, take, t, cue, speed, alpha, take.label).tobytes())
            stats["frames"] += 1


def take_summary(take):
    dist = sum(math.dist(take.tel[i]["position"][:2], take.tel[i + 1]["position"][:2])
               for i in range(len(take.tel) - 1))
    acks = [c["ack_latency"] for c in take.cues if c.get("ack_latency") is not None]
    fps = [r.get("fps", 0) for r in take.tel if r.get("mode") != "IDLE"]
    names = sorted({l["name"] for l in (take.lms[-1]["landmarks"] if take.lms else []) if (l.get("count") or 0) >= 3})
    return {"distance_m": dist, "duration_s": take.cues[-1]["t_end"] - take.cues[0]["t"],
            "commands": sum(1 for c in take.cues if c["do"] in ("chat", "voice")),
            "ack_median_s": float(np.median(acks)) if acks else None,
            "perception_fps_median": float(np.median(fps)) if fps else None,
            "landmark_classes": names}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", action="append", required=True, help="run_dir:Label")
    ap.add_argument("--out", required=True)
    ap.add_argument("--allow-bad", action="store_true")
    ap.add_argument("--layout", default="inset", choices=["inset", "split"],
                    help="inset: sim view full screen, camera in a corner; split: sim and camera side by side")
    a = ap.parse_args()
    if a.layout == "split":
        LAYOUT["render"] = render_frame_split
    global HOUSE_WORD
    if all(spec.rsplit(":", 1)[1].lower() == "city" for spec in a.take):
        HOUSE_WORD = "building"

    takes = []
    for spec in a.take:
        path, label = spec.rsplit(":", 1)
        tk = Take(path, label)
        if not tk.verdict.startswith("GOOD") and not a.allow_bad:
            sys.exit(f"{path}: take verdict is '{tk.verdict}'. Use --allow-bad to edit it anyway.")
        takes.append(tk)

    enc = subprocess.Popen(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out],
        stdin=subprocess.PIPE)
    stats = {"frames": 0}

    def hold(img, seconds):
        for _ in range(int(seconds * FPS)):
            enc.stdin.write(img.tobytes())
            stats["frames"] += 1

    hold(card("TALON", [
        "Language-guided autonomous drone navigation in AirSim",
        "AR511 Autonomous Mobile Robotics  ·  IIT Mandi",
        "Dharmesh Sahu (B24033)  ·  Mihir Yadav (B24341)",
    ]), 4.0)
    gemini = any("[Gemini]" in n.get("message", "") for tk in takes
                 for n in jl(os.path.join(tk.path, "narrations.jsonl")))
    parser_lines = (["Commands were understood by Gemini (language -> plan only),",
                     "with TALON's rule-based parser as the fallback."] if gemini else
                    ["Commands were interpreted by TALON's rule-based parser: the Gemini API was",
                     "returning 503 (overloaded) errors during recording."])
    hold(card("How this video was made", [
        "Real-time runs of the TALON stack in AirSim, captured from the simulator window.",
        "Commands enter through TALON's voice-command route as transcripts (no audio recorded).",
        "Gemini copilot remarks are live Gemini output, written from the drone's own measurements.",
        *parser_lines,
        "The stack plans and flies on its own; every reply shown is its own output.",
        "Long transit stretches are sped up and marked on screen (e.g. 3x).",
    ]), 9.0)

    summaries = []
    for tk in takes:
        eng = next((r.get("perception_engine") for r in tk.tel if r.get("perception_engine")), None)
        eng = {"segmentation": "segmentation camera + depth perception",
               "coco": "YOLOv8 (COCO) perception"}.get(eng, "camera perception")
        world = {"City": "AirSim CityEnviron", "Neighborhood": "AirSim Neighborhood"}.get(tk.label, tk.label)
        hold(card(tk.label, [f"{world}  ·  {eng}"]), 2.5)
        write_take(enc, tk, stats)
        summaries.append((tk.label, take_summary(tk)))

    lines = []
    for label, s in summaries:
        lines.append(f"{label}: {s['commands']} commands, {s['distance_m']:.0f} m flown in "
                     f"{s['duration_s'] / 60:.1f} min, median command handling {s['ack_median_s'] or 0:.1f} s")
    hold(card("Measured in these runs", lines + ["", "github.com/dhakkann/TALON"]), 6.0)

    enc.stdin.close()
    enc.wait()
    print(f"[compose] wrote {a.out}: {stats['frames']} frames ({stats['frames'] / FPS / 60:.1f} min)")
    with open(os.path.splitext(a.out)[0] + "_summary.json", "w") as f:
        json.dump(dict(summaries), f, indent=2)


if __name__ == "__main__":
    main()
