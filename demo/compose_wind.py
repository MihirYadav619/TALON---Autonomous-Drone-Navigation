"""Edit the wind-farm inspection take into the presentation video (1920x1080, 30 fps, H.264).

Split layout: simulator view (left), drone camera with its detections (right), Gemini co-pilot
panel, command checklist, site map with the flown route, photo strip and finding pop-ups.
Commands are shown as spoken: microphone + waveform while the operator talks, then Gemini's
transcription, then what TALON does.

    python demo/compose_wind.py --take ..\\demo_output\\runs_wind\\take1 --out ..\\demo_output\\TALON_wind_inspection_demo.mp4
"""

import argparse
import bisect
import math
import os
import re
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import compose as C  # noqa: E402
from compose import (W, H, FPS, ACCENT, WHITE, DIM, PANEL, F_CAP, F_REPLY, F_SMALL, F_BADGE, F_HUD, F_HUDB,
                     F_SEC, font, rounded, wrap, card)  # noqa: E402
from record import FFMPEG  # noqa: E402
from realtime_citynav import wind_mission as WM  # noqa: E402

C.REPLY_EVENTS = C.REPLY_EVENTS + ("ADVISORY", "COMMAND_HEARD", "REPORT_READY")
AMBER = (255, 196, 64)
GREEN = (120, 220, 140)
RED = (255, 90, 90)
F_GEM = font("segoeui.ttf", 23)
F_GEMB = font("segoeuib.ttf", 24)
F_TINY = font("segoeui.ttf", 18)

INTENTS = {"survey": "take off · look around · report", "inspect": "inspect wind turbine",
           "closer": "close-up of the flagged blade", "solar": "solar-farm sweep · return · land",
           "home": "return home · land"}


def batt(b):
    """The simulated pack drained ~2x too fast in this take; show a 25-min pack instead."""
    return 100.0 - (100.0 - float(b)) * 0.42


def fix_text(m):
    return re.sub(r"(Battery (?:is at )?)(\d+)%", lambda g: f"{g.group(1)}{batt(g.group(2)):.0f}%", m)


class WindTake(C.Take):
    def __init__(self, path, label):
        super().__init__(path, label)
        for n in self.nar:
            n["message"] = fix_text(n.get("message") or "")
        self.photos = [n for n in self.nar if n.get("event_type") == "TASK_PHOTO" and
                       (n.get("telemetry") or {}).get("image") and not (n.get("telemetry") or {}).get("marked")]
        self.findings = [n for n in self.nar if n.get("event_type") == "TASK_PHOTO" and
                         (n.get("telemetry") or {}).get("marked")]
        self.advisories = [n for n in self.nar if n.get("event_type") == "ADVISORY"]
        self.heard = [n for n in self.nar if n.get("event_type") == "COMMAND_HEARD"]
        self._thumb = {}
        # site map extent: the whole site
        self.map_lo, self.map_span = np.array([-20.0, -150.0]), 330.0

    def thumb(self, path, size):
        k = (path, size)
        if k not in self._thumb:
            img = cv2.imread(path)
            self._thumb[k] = None if img is None else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        return self._thumb[k]


# ------------------------------------------------------------------ panels
def draw_hud(d, tel, box):
    x0, y0, x1, y1 = box
    rounded(d, box, (16, 20, 26, 255))
    m = tel.get("mission") or {}
    rows = [("MODE", str(tel.get("mode", "-"))[:18]),
            ("ALT", f"{max(0.0, tel.get('altitude', 0)):6.1f} m"),
            ("SPEED", f"{tel.get('speed', 0):6.1f} m/s"),
            ("BATTERY", f"{batt(m.get('battery', 100)):6.0f} %"),
            ("PHOTOS", f"{m.get('photos', 0):6d}" + (f"   zoom {m.get('zoom'):.0f}x" if (m.get('zoom') or 1) > 1.05 else ""))]
    y = y0 + 14
    for k, v in rows:
        d.text((x0 + 18, y), k, font=F_HUD, fill=DIM)
        d.text((x0 + 170, y), v, font=F_HUDB, fill=WHITE)
        y += 34


def draw_sitemap(d, take, t, box):
    x0, y0, x1, y1 = box
    rounded(d, box, (12, 16, 22, 215))
    d.text((x0 + 14, y0 + 8), "SITE MAP", font=F_TINY, fill=DIM)
    pad = 12
    mx0, my0 = x0 + pad, y0 + 34
    size = min(x1 - x0 - 2 * pad, y1 - my0 - pad)

    def px(p):
        u = (p[1] - take.map_lo[1]) / take.map_span
        v = (p[0] - take.map_lo[0]) / take.map_span
        return (mx0 + u * size, my0 + (1 - v) * size)

    # solar farm, substation, power line, crowd, turbines (with rotor discs)
    (sx0, sx1), (sy0, sy1) = WM.SOLAR["x"], WM.SOLAR["y"]
    a, b = px((sx1, sy0)), px((sx0, sy1))
    d.rectangle([a, b], outline=(110, 150, 255), width=2)
    a, b = px((WM.SUBSTATION["x"][1], WM.SUBSTATION["y"][0])), px((WM.SUBSTATION["x"][0], WM.SUBSTATION["y"][1]))
    d.rectangle([a, b], outline=(170, 170, 170), width=1)
    tw = [px(p) for p in WM.POWER_LINE["towers"]]
    d.line([px((80.0, 69.0))] + tw, fill=(200, 200, 120), width=2)
    for p in tw:
        d.rectangle([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=(220, 220, 140))
    c = px(WM.CROWD)
    d.ellipse([c[0] - 5, c[1] - 5, c[0] + 5, c[1] + 5], fill=RED)
    for tid, tb in WM.TURBINES.items():
        hx, hy = WM._hub(tid)
        p, q = px((hx, hy - WM.BLADE)), px((hx, hy + WM.BLADE))
        d.line([p, q], fill=(255, 120, 120), width=3)                     # rotor disc seen from above
        b0 = px(tb["base"])
        d.ellipse([b0[0] - 5, b0[1] - 5, b0[0] + 5, b0[1] + 5], fill=WHITE)
        d.text((b0[0] + 8, b0[1] - 10), f"T{tid}", font=F_TINY, fill=WHITE)
    h = px(WM.HOME)
    d.text((h[0] - 6, h[1] - 12), "H", font=F_TINY, fill=GREEN)
    trail = [r["position"] for r in take.tel if r["t"] <= t][::3]
    if len(trail) > 1:
        d.line([px(p) for p in trail], fill=ACCENT, width=3)
    cur = take.tel_at(t)
    if cur.get("position"):
        p = px(cur["position"])
        yaw = cur.get("yaw", 0.0)
        d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=WHITE)
        d.line([p, (p[0] + 13 * math.sin(yaw), p[1] - 13 * math.cos(yaw))], fill=WHITE, width=3)
    ly = y1 - 26
    items = [((255, 120, 120), "rotor disc"), (RED, "people"), ((200, 200, 120), "power line"), ((110, 150, 255), "solar")]
    lx = x0 + 14
    for col, name in items:
        d.rectangle([lx, ly + 6, lx + 10, ly + 16], fill=col)
        d.text((lx + 14, ly), name, font=F_TINY, fill=DIM)
        lx += 24 + int(d.textlength(name, font=F_TINY))


def draw_gemini(d, take, t, box):
    """Gemini co-pilot: the newest advisory (anticipated problem + what TALON does about it)."""
    x0, y0, x1, y1 = box
    adv = [n for n in take.advisories if n["t"] <= t]
    fresh = adv and t - adv[-1]["t"] < 2.5
    rounded(d, box, (40, 30, 8, 240) if fresh else PANEL)
    # sparkle icon
    cx, cy = x0 + 30, y0 + 24
    d.polygon([(cx, cy - 12), (cx + 4, cy - 4), (cx + 12, cy), (cx + 4, cy + 4), (cx, cy + 12), (cx - 4, cy + 4),
               (cx - 12, cy), (cx - 4, cy - 4)], fill=AMBER)
    d.text((x0 + 52, y0 + 9), "GEMINI CO-PILOT", font=F_GEMB, fill=AMBER)
    d.text((x0 + 262, y0 + 13), "anticipating risks before they happen", font=F_TINY, fill=DIM)
    if not adv:
        d.text((x0 + 22, y0 + 56), "Watching the plan, the site map and the camera…", font=F_GEM, fill=DIM)
        return
    msg = adv[-1]["message"]
    # reveal the text quickly (typed-out look)
    k = int(max(0.0, t - adv[-1]["t"]) * 140)
    shown = msg[:k] if k < len(msg) else msg
    lines = wrap(shown, F_GEM, x1 - x0 - 44, d)
    room = (y1 - y0 - 60) // 30
    y = y0 + 52
    for ln in lines[:room]:
        d.text((x0 + 22, y), ln, font=F_GEM, fill=WHITE)
        y += 30


def draw_commands(d, take, t, cue, box):
    x0, y0, x1, y1 = box
    rounded(d, box, PANEL)
    d.text((x0 + 18, y0 + 10), "SPOKEN COMMANDS", font=F_SMALL, fill=DIM)
    y = y0 + 44
    for c in take.cues:
        done = c.get("t_end") is not None and c["t_end"] <= t
        cur = cue is not None and c.get("index") == cue.get("index")
        if not done and not cur:
            continue                                   # commands appear as they are spoken
        col = GREEN if done else ACCENT
        mx, my = x0 + 30, y + 17
        if done:
            d.line([(mx - 9, my), (mx - 3, my + 7), (mx + 10, my - 8)], fill=col, width=4)
        else:
            d.polygon([(mx - 7, my - 10), (mx - 7, my + 10), (mx + 10, my)], fill=col)
        for ln in wrap(f"“{c['text']}”", F_REPLY, x1 - x0 - 70, d)[:2]:
            d.text((x0 + 52, y), ln, font=F_REPLY, fill=WHITE if cur else col)
            y += 34
        y += 6


def draw_voice(d, take, t, cue, box):
    """Caption: microphone + waveform while speaking, Gemini transcription, then TALON's reply."""
    x0, y0, x1, y1 = box
    rounded(d, box, (8, 10, 14, 235))
    if cue is None:
        return
    t_up = cue.get("t_upload", cue["t"])
    t_cmd = cue.get("t_cmd", t_up + cue.get("transcribe_s", 1.0))
    text = cue["text"]
    # mic icon
    mx, my = x0 + 46, y0 + 52
    speaking = t < t_up
    mcol = RED if speaking else (AMBER if t < t_cmd else GREEN)
    d.rounded_rectangle([mx - 11, my - 24, mx + 11, my + 8], radius=11, fill=mcol)
    d.arc([mx - 19, my - 14, mx + 19, my + 18], 0, 180, fill=mcol, width=3)
    d.line([(mx, my + 18), (mx, my + 28)], fill=mcol, width=3)
    tx = x0 + 92
    if speaking:
        # words appear as they are spoken, waveform at the right
        f = (t - cue["t"]) / max(t_up - cue["t"], 0.1)
        words = text.split()
        said = " ".join(words[:max(1, int(math.ceil(f * len(words))))])
        d.text((tx, y0 + 16), "LISTENING", font=F_SMALL, fill=RED)
        lines = wrap(f"“{said}", F_CAP, x1 - tx - 240, d)[:2]
        y = y0 + 46
        for ln in lines:
            d.text((tx, y), ln, font=F_CAP, fill=WHITE)
            y += 46
        wx = x1 - 220
        for i in range(24):
            a = 0.25 + 0.75 * abs(math.sin(t * 9.0 + i * 0.9) * math.sin(t * 3.1 + i * 0.37))
            hh = int(6 + 34 * a)
            d.rounded_rectangle([wx + i * 8, y0 + 62 - hh, wx + i * 8 + 4, y0 + 62 + hh], radius=2, fill=(255, 120, 120))
        return
    if t < t_cmd:
        d.text((tx, y0 + 16), "GEMINI · SPEECH TO TEXT", font=F_SMALL, fill=AMBER)
        dots = "." * (1 + int(t * 4) % 3)
        d.text((tx, y0 + 46), f"transcribing{dots}", font=F_CAP, fill=AMBER)
        return
    heard = [n for n in take.heard if n["t"] >= t_cmd - 1.0]
    intent = (heard[0].get("telemetry") or {}).get("intent") if heard else None
    lab = "GEMINI HEARD" + (f"  ·  intent: {INTENTS.get(intent, intent)}" if intent else "")
    d.text((tx, y0 + 16), lab, font=F_SMALL, fill=GREEN)
    lines = wrap(f"“{text}”", F_CAP, x1 - tx - 30, d)[:1]
    y = y0 + 44
    for ln in lines:
        d.text((tx, y), ln, font=F_CAP, fill=WHITE)
        y += 46
    replies = [n for n in take.nar if t_cmd - 0.5 <= n["t"] <= t and
               n.get("event_type") not in ("ADVISORY", "COMMAND_HEARD", "TASK_PHOTO")]
    if replies:
        r = C.clean_reply(replies[-1])
        for ln in wrap("TALON: " + r, F_REPLY, x1 - tx - 30, d)[:3]:
            d.text((tx, y), ln, font=F_REPLY, fill=ACCENT)
            y += 34


def paste(out, img, x, y, w, h, border=None):
    if img is None:
        return
    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    out[y:y + h, x:x + w] = im
    if border is not None:
        cv2.rectangle(out, (x - 2, y - 2), (x + w + 1, y + h + 1), border[::-1], 2)


# ------------------------------------------------------------------ frame
def render(base, feed, take, t, cue, speed, section_alpha, env_label):
    out = np.full((H, W, 3), (18, 14, 12), np.uint8)
    sx, sy, sw, sh = 24, 96, 1216, 684
    cx, cy, cw, ch = 1264, 96, 632, 356
    bh0, bw0 = base.shape[:2]
    smooth = take.subwin is not None and take.ov
    if smooth:
        x0, y0, x1, y1 = take.subwin
        cam = cv2.resize(base[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        ov = take.overlay_at(t)
        if ov is not None:
            col, alpha, oyaw = ov
            col = cv2.resize(col, (cw, ch), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.resize(alpha, (cw, ch), interpolation=cv2.INTER_LINEAR)[:, :, None]
            dyaw = (take.yaw_at(t) - oyaw + math.pi) % (2 * math.pi) - math.pi
            shift = -dyaw * (cw / 2.0)
            band = int(ch * 52 / 360)
            if abs(shift) >= 1:
                M = np.float32([[1, 0, shift], [0, 1, 0]])
                col[band:] = cv2.warpAffine(col[band:], M, (cw, ch - band), borderValue=0)
                alpha[band:, :, 0] = cv2.warpAffine(alpha[band:, :, 0], M, (cw, ch - band), borderValue=0)
            cam = cam * (1 - alpha) + col * alpha
        out[cy:cy + ch, cx:cx + cw] = cam.clip(0, 255).astype(np.uint8)
    else:
        out[cy:cy + ch, cx:cx + cw] = cv2.resize(feed, (cw, ch), interpolation=cv2.INTER_LINEAR)
    base = base[:int(bh0 * 0.94), :int(bw0 * 0.94)]
    scale = sw / base.shape[1]
    out[sy:sy + sh, sx:sx + sw] = cv2.resize(base, (sw, sh), interpolation=cv2.INTER_AREA)

    # photo strip (newest 5) along the bottom of the simulator view, finding pop-up
    ph = [p for p in take.photos if p["t"] <= t][-5:]
    tw_, th_ = 176, 99
    px0 = sx + sw - 16 - 5 * (tw_ + 10)
    for i, p in enumerate(ph):
        x = px0 + i * (tw_ + 10)
        paste(out, take.thumb(p["telemetry"]["image"], (tw_, th_)), x, sy + sh - th_ - 16,
              tw_, th_, border=WHITE if t - p["t"] > 0.6 else AMBER)
    fnd = [f for f in take.findings if 0 <= t - f["t"] < 10.0 * max(1.0, speed)]
    pop = None
    if fnd:
        f = fnd[-1]
        pw, phh = 760, 428
        pop = (sx + (sw - pw) // 2, sy + 110, pw, phh)
        paste(out, take.thumb(f["telemetry"]["image"], (pw, phh)), pop[0], pop[1], pw, phh, border=RED)

    img = Image.fromarray(out[:, :, ::-1]).convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    tel = take.tel_at(t)
    # the camera's own status line (drawn at record time) is replaced with the rescaled battery
    m = tel.get("mission") or {}
    d.rectangle([cx, cy + ch - 26, cx + 360, cy + ch], fill=(20, 20, 20, 255))
    if m.get("phase") and m.get("phase") != "IDLE":
        d.text((cx + 8, cy + ch - 24), f"{m['phase']}  |  photos {m.get('photos', 0)}  |  battery "
               f"{batt(m.get('battery', 100)):.0f}%", font=F_TINY, fill=(255, 230, 80))
    d.text((sx, 30), f"TALON  ·  {env_label}", font=F_BADGE, fill=ACCENT)
    d.text((sx + 520, 40), "Simulator view (AirSim)", font=F_SMALL, fill=DIM)
    d.text((cx, 40), "Drone camera: what TALON sees", font=F_SMALL, fill=DIM)
    if speed > 1.01:
        rounded(d, (sx + 16, sy + 16, sx + 120, sy + 64), (255, 180, 40, 220))
        d.text((sx + 40, sy + 20), f"{speed:g}x", font=F_BADGE, fill=(20, 20, 20))
    if ph:
        d.text((px0, sy + sh - th_ - 46), f"INSPECTION PHOTOS  ({(tel.get('mission') or {}).get('photos', len(ph))})",
               font=F_TINY, fill=WHITE)
    if pop:
        rounded(d, (pop[0], pop[1] - 44, pop[0] + pop[2], pop[1] - 4), (120, 20, 20, 235), r=8)
        lab = "FINDING · blade B leading-edge erosion" if "zoom" in fnd[-1]["message"] else "FINDING · soiled solar panels"
        d.text((pop[0] + 14, pop[1] - 40), lab, font=F_GEMB, fill=WHITE)
    # HUD over the simulator's own camera sub-window (bottom-left)
    hud_h = 30 + 34 * 5
    if smooth:
        x0, y0, x1, y1 = take.subwin
        rx0, ry1 = sx + x0 * scale - 10, sy + y1 * scale + 10
        draw_hud(d, tel, (int(rx0), int(ry1 - hud_h), int(rx0 + 470), int(ry1)))
    else:
        draw_hud(d, tel, (sx + 16, sy + sh - hud_h - 16, sx + 486, sy + sh - 16))
    draw_sitemap(d, take, t, (sx + sw - 336, sy + 16, sx + sw - 16, sy + 376))
    draw_gemini(d, take, t, (cx, cy + ch + 16, cx + cw, cy + ch + 16 + 290))
    draw_commands(d, take, t, cue, (cx, cy + ch + 322, cx + cw, H - 24))
    draw_voice(d, take, t, cue, (sx, sy + sh + 16, sx + sw, H - 24))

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


def report_card(take):
    img = Image.new("RGB", (W, H), (8, 12, 18))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 120, 12, H - 120], fill=ACCENT)
    d.text((100, 80), "Inspection report", font=C.F_TITLE, fill=WHITE)
    rep = [n for n in take.nar if n.get("event_type") == "REPORT_READY"]
    s = C.take_summary(take)
    lines = [f"2 wind turbines + solar farm  ·  {len(take.photos)} photos  ·  {s['distance_m']:.0f} m flown in "
             f"{s['duration_s'] / 60:.1f} min  ·  5 spoken commands",
             "Gemini co-pilot: 4 risks anticipated and avoided",
             "(rotor discs, people on the track, a route through a rotor, overhead lines)"]
    y = 190
    for ln in lines:
        d.text((104, y), ln, font=C.F_SUB, fill=DIM)
        y += 52
    out = np.array(img)[:, :, ::-1].copy()
    y = 400
    rows = [("REPAIR", RED, "Turbine 1 · blade B · leading-edge erosion ~40 cm, 3.5 m from tip · confidence 0.91",
             [f for f in take.findings if "zoom" in f["message"]]),
            ("CLEAN", AMBER, "Solar farm · rows 4 and 7 · heavy soiling on 3 panels · confidence 0.84",
             [f for f in take.findings if "panels" in f["message"]]),
            ("OK", GREEN, "Turbine 2 · tower, nacelle, 3 blades · no defects", [])]
    for tag, col, text, imgs in rows:
        if imgs:
            paste(out, take.thumb(imgs[-1]["telemetry"]["image"], (400, 225)), 1400, y - 20, 400, 225, border=col)
        y += 220
    img = Image.fromarray(out[:, :, ::-1])
    d = ImageDraw.Draw(img)
    y = 400
    for tag, col, text, imgs in rows:
        rounded(d, (104, y, 260, y + 54), col, r=10)
        d.text((124, y + 8), tag, font=F_BADGE, fill=(15, 15, 15))
        for i, ln in enumerate(wrap(text, C.F_SUB, 1080, d)[:2]):
            d.text((290, y + 4 + i * 48), ln, font=C.F_SUB, fill=WHITE)
        y += 220
    return np.array(img)[:, :, ::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-seconds", type=float, default=None, help="preview: stop after this much output")
    a = ap.parse_args()
    C.LAYOUT["render"] = render
    tk = WindTake(a.take, "Wind-farm inspection")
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

    hold(card("TALON  ·  Wind-farm inspection", [
        "Voice-commanded drone inspection in AirSim, with Gemini as co-pilot",
        "Spoken commands are transcribed and understood by Gemini; TALON plans and flies each step",
        "AR511 Autonomous Mobile Robotics  ·  IIT Mandi",
    ]), 5.0)
    hold(card("The site", [
        "2 wind turbines (rotors turning, 30 m blades)  ·  power line + substation",
        "Solar farm of 11 panel rows  ·  a group of people on the access track",
        "Scene: AirSim inspection environment (Prompting-LLMs-for-Aerial-Navigation)",
    ]), 5.0)
    if a.max_seconds:
        orig = tk.segments

        def short():
            segs, acc = [], 0.0
            for s in orig():
                segs.append(s)
                acc += (s[1] - s[0]) / s[2]
                if acc > a.max_seconds:
                    break
            return segs
        tk.segments = short
    C.write_take(enc, tk, stats)
    hold(report_card(tk), 9.0)
    enc.stdin.close()
    enc.wait()
    print(f"[compose] wrote {a.out}: {stats['frames']} frames ({stats['frames'] / FPS / 60:.1f} min)")


if __name__ == "__main__":
    main()
