"""Edit a live voice take (record.py --scenario live + say.py) into the map-mission video.

Layout: simulator view (left) with a mini-map once the map exists, the drone camera (right)
with a VOICE panel (waveform while the operator speaks, Gemini's transcript, past commands)
and the mission panel (houses mapped / houses counted per lane). The overhead picture, the
route, the finished map and the final count are shown as full-screen inserts at the moment
the stack reports them (the take is paused there; the drone is hovering).

    python demo/compose_voice.py --take ../demo_output/runs_map/take1 --out ../demo_output/TALON_map_demo.mp4
"""

import argparse
import bisect
import json
import math
import os
import subprocess
import sys
import wave

import cv2
import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compose as C  # noqa: E402
from compose import (W, H, FPS, F_BADGE, F_CAP, F_REPLY, F_SMALL, F_SEC, F_TITLE, F_SUB, ACCENT, WHITE,  # noqa: E402
                     DIM, PANEL, rounded, wrap, card, clean_reply, draw_hud, Take, SourceReader, jl)

GREEN = (120, 220, 140)
LANE_COLOURS = [(255, 179, 71), (102, 204, 255), (153, 230, 140), (255, 128, 160), (200, 160, 255),
                (255, 230, 110), (110, 230, 210)]
F_BIG = C.font("segoeuib.ttf", 40)
F_MID = C.font("seguisb.ttf", 26)
F_TAB = C.font("segoeui.ttf", 24)
F_TABB = C.font("segoeuib.ttf", 24)


class VoiceTake(Take):
    def __init__(self, path, label):
        super().__init__(path, label)
        self.allnar = jl(os.path.join(path, "narrations.jsonl"))
        self.env = {}
        for c in self.cues:
            if c.get("wav") and os.path.exists(c["wav"]):
                with wave.open(c["wav"]) as w:
                    a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
                    hop = w.getframerate() // 50                       # 20 ms envelope
                    n = len(a) // hop
                    self.env[c["index"]] = np.sqrt((a[:n * hop].reshape(n, hop) ** 2).mean(1))
        ev = lambda k: [n for n in self.allnar if n.get("event_type") == k]
        self.map_ev = (ev("MAP_READY") or [None])[0]
        self.snaps = ev("OVERHEAD_SNAPSHOT")
        self.snap_ev = (self.snaps or [None])[0]
        self.stitch_ev = (ev("OVERHEAD_STITCHED") or [None])[0]
        self.route_ev = (ev("ROUTE_PLANNED") or [None])[0]
        self.count_ev = (ev("COUNT_DONE") or [None])[0]
        mp = (self.map_ev or {}).get("telemetry", {}).get("map_json") or os.path.join(
            os.path.dirname(os.path.dirname(path.rstrip("/\\"))), "map", "nh_map.json")
        self.m = json.load(open(mp)) if os.path.exists(mp) else None
        self.names = {int(k): v for k, v in ((self.map_ev or {}).get("telemetry", {}).get("names") or {}).items()}

    def mission_at(self, t):
        return (self.tel_at(t).get("mission") or {})


def voice_panel(d, take, t, cue, box):
    x0, y0, x1, y1 = box
    rounded(d, box, PANEL)
    d.text((x0 + 18, y0 + 10), "VOICE COMMANDS", font=F_SMALL, fill=DIM)
    voices = [c for c in take.cues if c["do"] == "voice" and c["t"] <= t]
    cur = voices[-1] if voices else None
    y = y0 + 44
    # past commands (only what has been said so far), newest last
    for c in voices[:-1][-2:]:
        d.line([(x0 + 22, y + 15), (x0 + 28, y + 22), (x0 + 40, y + 8)], fill=GREEN, width=3)
        d.text((x0 + 52, y), wrap(f"“{c['text'].rstrip('.')}”", F_SMALL, x1 - x0 - 70, d)[0], font=F_SMALL, fill=DIM)
        y += 32
    if cur is None:
        d.text((x0 + 22, y + 6), "waiting for the operator…", font=F_REPLY, fill=DIM)
        return
    y += 6
    # mic icon
    mx, my = x0 + 38, y + 30
    speaking = t < cur.get("t_upload", cur["t"])
    col = (255, 90, 90) if speaking else ACCENT
    d.rounded_rectangle([mx - 9, my - 22, mx + 9, my + 6], radius=9, fill=col)
    d.arc([mx - 16, my - 12, mx + 16, my + 14], 0, 180, fill=col, width=3)
    d.line([(mx, my + 14), (mx, my + 22)], fill=col, width=3)
    tx = x0 + 74
    if speaking:
        env = take.env.get(cur["index"])
        d.text((tx, y - 4), "Listening…", font=F_MID, fill=(255, 140, 140))
        if env is not None:
            k = int((t - cur["t"]) * 50)
            bars = 46
            for j in range(bars):
                i = k - (bars - 1 - j)
                a = float(env[i]) if 0 <= i < len(env) else 0.0
                h = 4 + min(1.0, a * 9) * 34
                bx = tx + j * 11
                d.rounded_rectangle([bx, y + 52 - h / 2, bx + 6, y + 52 + h / 2], radius=3, fill=(255, 120, 120))
    elif t < cur.get("t_upload", 0) + (cur.get("ack_latency") or cur.get("transcribe_s") or 2.0):
        dots = "." * (1 + int(t * 3) % 3)
        d.text((tx, y - 4), f"Gemini transcribing the audio{dots}", font=F_MID, fill=ACCENT)
    else:
        lines = wrap(f"“{cur['text'].rstrip('.')}”", F_MID, x1 - tx - 20, d)[:2]
        for ln in lines:
            d.text((tx, y - 4), ln, font=F_MID, fill=WHITE)
            y += 34
        d.text((tx, y), "transcribed by Gemini (audio → text)", font=F_SMALL, fill=DIM)


def mission_panel(d, take, t, box):
    x0, y0, x1, y1 = box
    m = take.mission_at(t)
    rounded(d, box, PANEL)
    phase = m.get("phase") or "IDLE"
    if m.get("kind") == "lanes" and m.get("lanes"):
        d.text((x0 + 18, y0 + 10), "HOUSES COUNTED PER LANE", font=F_SMALL, fill=DIM)
        y = y0 + 44
        total = 0
        for i, l in enumerate(m["lanes"]):
            cur = l["id"] == m.get("lane")
            done = l.get("done") or (phase == "DONE")
            col = LANE_COLOURS[i % len(LANE_COLOURS)]
            d.rounded_rectangle([x0 + 20, y + 7, x0 + 38, y + 25], radius=4, fill=col)
            name = take.names.get(l["id"], l["name"])
            d.text((x0 + 50, y), name, font=F_TABB if cur else F_TAB, fill=WHITE if (cur or done) else DIM)
            n = l["count"]
            total += n
            txt = f"{n}" if (cur or done or n) else "–"
            d.text((x1 - 120, y), txt, font=F_TABB, fill=GREEN if done else (ACCENT if cur else DIM))
            if done:
                d.line([(x1 - 50, y + 16), (x1 - 43, y + 23), (x1 - 30, y + 8)], fill=GREEN, width=3)
            elif cur:
                d.polygon([(x1 - 48, y + 6), (x1 - 48, y + 26), (x1 - 32, y + 16)], fill=ACCENT)
            y += 33
        d.line([(x0 + 20, y + 4), (x1 - 20, y + 4)], fill=(60, 66, 76), width=1)
        d.text((x0 + 50, y + 10), "Total", font=F_TABB, fill=WHITE)
        d.text((x1 - 120, y + 10), str(total), font=F_TABB, fill=GREEN if phase == "DONE" else WHITE)
        return
    d.text((x0 + 18, y0 + 10), "MAPPING", font=F_SMALL, fill=DIM)
    label = {"CLIMB": "Climbing for the overhead picture", "SNAPSHOT": "Overhead picture",
             "EXPLORING": "Exploring the streets", "MAPPING": "Gemini is building the map…",
             "DONE": "Map ready"}.get(phase, "Waiting for a command")
    d.text((x0 + 22, y0 + 44), label, font=F_MID, fill=WHITE if phase != "IDLE" else DIM)
    if m.get("kind") == "explore" and phase != "IDLE":
        n, N = m.get("mapped", 0), m.get("houses", 1)
        d.text((x0 + 22, y0 + 92), "Houses mapped", font=F_TAB, fill=DIM)
        d.text((x0 + 230, y0 + 84), f"{n}", font=F_BIG, fill=GREEN if phase == "DONE" else ACCENT)
        bx0, bx1, by = x0 + 22, x1 - 22, y0 + 150
        d.rounded_rectangle([bx0, by, bx1, by + 14], radius=7, fill=(40, 46, 56))
        d.rounded_rectangle([bx0, by, bx0 + max(14, (bx1 - bx0) * n / max(N, 1)), by + 14], radius=7,
                            fill=GREEN if phase == "DONE" else ACCENT)


def minimap(d, take, t, box):
    """The finished map (once it exists): streets, houses, the drone and its trail."""
    if take.m is None or take.map_ev is None or t < take.map_ev["t"]:
        return
    x0, y0, x1, y1 = box
    rounded(d, box, (12, 16, 22, 225))
    s = x1 - x0 - 24
    lo, hi = -175.0, 175.0

    def px(p):
        return (x0 + 12 + (p[1] - lo) / (hi - lo) * s, y0 + 12 + (hi - p[0]) / (hi - lo) * s)
    m = take.mission_at(t)
    lane = m.get("lane")
    done = {l["id"] for l in m.get("lanes", []) if l.get("done")}
    for l in take.m["lanes"]:
        col = ACCENT if l["id"] == lane else (GREEN if l["id"] in done else (90, 98, 110))
        d.line([px(l["a"]), px(l["b"])], fill=col, width=5 if l["id"] == lane else 3)
    for h in take.m["houses"]:
        u, v = px(h["pos"])
        col = LANE_COLOURS[(h["lane"] - 1) % len(LANE_COLOURS)]
        d.rectangle([u - 3, v - 3, u + 3, v + 3], fill=col)
    trail = [r["position"] for r in take.tel if take.map_ev["t"] <= r["t"] <= t][::4]
    if len(trail) > 1:
        d.line([px(p) for p in trail], fill=WHITE, width=2)
    cur = take.tel_at(t)
    if cur.get("position"):
        u, v = px(cur["position"])
        yaw = cur.get("yaw", 0.0)
        d.ellipse([u - 7, v - 7, u + 7, v + 7], fill=(255, 80, 80))
        d.line([(u, v), (u + 15 * math.sin(yaw), v - 15 * math.cos(yaw))], fill=(255, 80, 80), width=3)


def render(base, take, t, cue, speed, section_alpha):
    out = np.full((H, W, 3), (18, 14, 12), np.uint8)
    sx, sy, sw, sh = 24, 96, 1216, 684
    cx, cy, cw, ch = 1264, 96, 632, 356
    x0, y0, x1, y1 = take.subwin
    cam = cv2.resize(base[y0:y1, x0:x1], (cw, ch), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    ov = take.overlay_at(t)
    i_ov = bisect.bisect_right(take.ov_t, t) - 1
    age = t - take.ov_t[i_ov] if i_ov >= 0 else 99.0
    if ov is not None:
        col, alpha, oyaw = ov
        if age > 0.35:                                   # stale layer: fade it, keep the heading tape
            band0 = int(alpha.shape[0] * 52 / 360)
            alpha = alpha.copy()
            alpha[band0:] *= max(0.0, 1.0 - (age - 0.35) / 0.35)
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
    bh0, bw0 = base.shape[:2]
    b = base[:int(bh0 * 0.94), :int(bw0 * 0.94)]
    scale = sw / b.shape[1]
    out[sy:sy + sh, sx:sx + sw] = cv2.resize(b, (sw, sh), interpolation=cv2.INTER_AREA)
    img = Image.fromarray(out[:, :, ::-1]).convert("RGBA")
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    tel = take.tel_at(t)
    d.text((sx, 30), f"TALON  ·  {take.label}", font=F_BADGE, fill=ACCENT)
    d.text((sx + 400, 40), "Simulator view (AirSim)", font=F_SMALL, fill=DIM)
    d.text((cx, 40), "Drone camera: what TALON sees", font=F_SMALL, fill=DIM)
    if speed > 1.01:
        rounded(d, (sx + sw - 120, sy + 16, sx + sw - 16, sy + 64), (255, 180, 40, 220))
        d.text((sx + sw - 104, sy + 20), f"{speed:.1f}x".replace(".0x", "x"), font=F_BADGE, fill=(20, 20, 20))
    # HUD over the simulator's own copy of the camera (bottom-left of the sim window)
    hud_h = 30 + 34 * 5
    rx0, ry1 = sx + x0 * scale - 10, sy + y1 * scale + 10
    draw_hud(d, tel, (int(rx0), int(ry1 - hud_h), int(rx0 + 540), int(ry1)), fill=(16, 20, 26, 255))
    minimap(d, take, t, (sx + sw - 300, sy + 76, sx + sw - 16, sy + 76 + 284))
    voice_panel(d, take, t, cue, (cx, cy + ch + 16, cx + cw, cy + ch + 16 + 170))
    mission_panel(d, take, t, (cx, cy + ch + 202, cx + cw, H - 24))
    # caption: the operator's command (as the words are spoken) + TALON's latest reply
    if cue is not None:
        y0c = sy + sh + 16
        rounded(d, (sx, y0c, sx + sw, H - 24), (8, 10, 14, 235))
        text = cue.get("text") or ""
        if t < cue.get("t_upload", cue["t"]):
            words = text.split()
            k = int(len(words) * min(1.0, (t - cue["t"]) / max(cue.get("speech_s", 1.0), 0.1))) + 1
            cap = "Operator (speaking):  " + " ".join(words[:k])
        else:
            cap = f"Operator (voice):  “{text.rstrip('.')}”"
        y = y0c + 18
        for ln in wrap(cap, F_CAP, sw - 60, d)[:2]:
            d.text((sx + 28, y), ln, font=F_CAP, fill=WHITE)
            y += 46
        replies = [n for n in take.nar if cue.get("t_upload", cue["t"]) - 0.5 <= n["t"] <= t]
        reply = clean_reply(replies[-1]) if replies else ""
        if cue.get("_waiting"):
            reply = "transcribing the voice command…"
        for ln in (wrap("TALON: " + reply, F_REPLY, sw - 60, d)[:3] if reply else []):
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
        tw = pd.textlength(cue["section"], font=F_SEC)
        colr = tuple(int(c * section_alpha + 30 * (1 - section_alpha)) for c in WHITE)
        pd.text(((W - tw) / 2, H // 2 - 40), cue["section"], font=F_SEC, fill=colr)
        out = np.array(pimg)[:, :, ::-1].copy()
    return out


# ------------------------------------------------------------------ inserts
def insert_frame(bg, picture, title, subtitle, k):
    """bg (the paused take frame) dimmed, with a big picture panel faded in over k in [0, 1]."""
    a = min(1.0, k)
    out = (bg.astype(np.float32) * (1 - 0.8 * a)).astype(np.uint8)
    ph, pw = picture.shape[:2]
    bw = int(min(1600, pw * 860 / ph))
    bh = int(bw * ph / pw)
    pic = cv2.resize(picture, (bw, bh), interpolation=cv2.INTER_AREA)
    px0, py0 = (W - bw) // 2, 150
    roi = out[py0:py0 + bh, px0:px0 + bw].astype(np.float32)
    out[py0:py0 + bh, px0:px0 + bw] = (roi * (1 - a) + pic.astype(np.float32) * a).astype(np.uint8)
    img = Image.fromarray(out[:, :, ::-1])
    d = ImageDraw.Draw(img)
    colr = tuple(int(c * a) for c in WHITE)
    d.text((px0, 40), title, font=F_BIG, fill=colr)
    d.text((px0, 96), subtitle, font=F_SMALL, fill=tuple(int(c * a) for c in ACCENT))
    return np.array(img)[:, :, ::-1].copy()


def snapshot_picture(ev):
    """The part of the overhead mosaic that one picture covers (its camera footprint)."""
    ovr = ev["telemetry"]["overhead"]
    im = cv2.imread(ev["telemetry"]["image"])
    x0, x1, y0, y1 = ev["telemetry"]["footprint"]
    r0, r1 = int((ovr["x_top"] - x1) / ovr["m_per_px"]), int((ovr["x_top"] - x0) / ovr["m_per_px"])
    c0, c1 = int((y0 - ovr["y_left"]) / ovr["m_per_px"]), int((y1 - ovr["y_left"]) / ovr["m_per_px"])
    canvas = np.zeros((int((x1 - x0) / ovr["m_per_px"]), int((y1 - y0) / ovr["m_per_px"]), 3), np.uint8)
    rr0, rr1, cc0, cc1 = max(r0, 0), min(r1, im.shape[0]), max(c0, 0), min(c1, im.shape[1])
    canvas[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = im[rr0:rr1, cc0:cc1]
    return canvas


def overhead_picture(take, with_route):
    ev = take.stitch_ev or take.snap_ev
    ovr = ev["telemetry"]["overhead"]
    im = cv2.imread(ev["telemetry"]["image"])
    if with_route and take.route_ev:
        pts = [(int((p[1] - ovr["y_left"]) / ovr["m_per_px"]), int((ovr["x_top"] - p[0]) / ovr["m_per_px"]))
               for p in take.route_ev["telemetry"]["route"]]
        cv2.polylines(im, [np.array(pts, np.int32)], False, (255, 200, 64), 9, cv2.LINE_AA)
        cv2.circle(im, pts[0], 18, (80, 80, 255), -1, cv2.LINE_AA)
        cv2.arrowedLine(im, pts[-2], pts[-1], (255, 200, 64), 9, cv2.LINE_AA, tipLength=0.08)
    return im


def count_card(take):
    m = take.count_ev["telemetry"]
    img = Image.new("RGB", (W, H), (14, 18, 26))
    d = ImageDraw.Draw(img)
    d.text((140, 90), "Houses on every lane", font=F_TITLE, fill=WHITE)
    d.text((144, 196), "counted by TALON while flying each lane of the map at 42 m", font=F_SUB, fill=DIM)
    counts = m["counts"]
    mx = max(counts.values())
    y = 290
    for i, (name, n) in enumerate(counts.items()):
        col = LANE_COLOURS[i % len(LANE_COLOURS)]
        d.text((140, y), name, font=F_MID, fill=WHITE)
        L = 900 * n / mx
        d.rounded_rectangle([560, y + 4, 560 + L, y + 40], radius=8, fill=col)
        d.text((575 + L, y), str(n), font=F_MID, fill=WHITE)
        y += 62
    d.text((140, y + 30), f"Total: {m['total']} houses", font=F_BIG, fill=GREEN)
    return np.array(img)[:, :, ::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", default="Neighbourhood")
    a = ap.parse_args()
    take = VoiceTake(a.take, a.label)
    assert take.subwin is not None, "camera sub-window not found in the recording"
    enc = subprocess.Popen(
        [C.FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium",
         "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    n = {"f": 0}

    def put(img):
        enc.stdin.write(img.tobytes())
        n["f"] += 1

    def hold(img, sec):
        for _ in range(int(sec * FPS)):
            put(img)

    hold(card("TALON", ["Explore, map and count: voice-commanded drone in AirSim",
                        "AR511 Autonomous Mobile Robotics  ·  IIT Mandi",
                        "Dharmesh Sahu (B24033)  ·  Mihir Yadav (B24341)"]), 4.0)
    hold(card("How this video was made", [
        "One real-time run of the TALON stack in the AirSim Neighbourhood.",
        "Each command is spoken, one at a time, after the previous one has finished;",
        "the audio is transcribed by Gemini and queued as the operator's command.",
        "(The voice is text-to-speech; the video itself has no sound.)",
        "Long flights are sped up and marked on screen (at most 1.5x).",
    ]), 8.0)

    inserts = []           # (source time, kind)
    for ev in take.snaps:
        if ev["telemetry"].get("footprint"):
            inserts.append((ev["t"], ("snap", ev)))
    if take.snap_ev:
        inserts.append((take.route_ev["t"] if take.route_ev else take.snap_ev["t"] + 1, "overhead"))
    if take.map_ev:
        inserts.append((take.map_ev["t"] + 1.0, "map"))
    if take.count_ev:
        inserts.append((take.count_ev["t"] + 4.0, "count"))
    inserts.sort()
    sim = SourceReader(os.path.join(take.path, "airsim.mp4"), take.t0)
    last = None
    for (s0, s1, speed, cue) in take.segments():
        n_out = max(1, int((s1 - s0) / speed * FPS))
        for j in range(n_out):
            t = s0 + j * speed / FPS
            while inserts and inserts[0][0] <= t and last is not None:
                kind = inserts.pop(0)[1]
                if isinstance(kind, tuple):
                    ev = kind[1]
                    pic = snapshot_picture(ev)
                    k_ = ev["telemetry"]["k"]
                    for k in range(int(2.5 * FPS)):
                        put(insert_frame(last, pic, f"Overhead picture {k_} of 2",
                                         f"from 180 m, camera pointing straight down "
                                         f"({'south' if k_ == 1 else 'north'} half of the neighbourhood)", k / 8))
                elif kind == "overhead":
                    p0, p1 = overhead_picture(take, False), overhead_picture(take, True)
                    for k in range(int(2.5 * FPS)):
                        put(insert_frame(last, p0, "Two pictures stitched into one overhead view",
                                         "south half + north half", k / 8))
                    for k in range(int(4.5 * FPS)):
                        put(insert_frame(last, p1, "Exploration route",
                                         "planned from the overhead view: a loop of the outer streets at 60 m",
                                         1.0))
                elif kind == "map":
                    mp = cv2.imread(take.map_ev["telemetry"]["map_png"])
                    for k in range(int(1.0 * FPS)):
                        put(cv2.addWeighted(last, 1 - k / FPS, mp, k / FPS, 0))
                    hold(mp, 10.0)
                elif kind == "count":
                    cc = count_card(take)
                    for k in range(int(1.0 * FPS)):
                        put(cv2.addWeighted(last, 1 - k / FPS, cc, k / FPS, 0))
                    hold(cc, 7.0)
            base = sim.at(t)
            if base is None:
                continue
            el = j / FPS
            alpha = 0.0
            if cue is not None and cue.get("section"):
                alpha = 1.0 if el < 1.2 else max(0.0, 1 - (el - 1.2) / 0.5)
            last = render(base, take, t, cue, speed, alpha)
            put(last)
    enc.stdin.close()
    enc.wait()
    print(f"[compose_voice] wrote {a.out}: {n['f'] / FPS / 60:.1f} min")


if __name__ == "__main__":
    main()
