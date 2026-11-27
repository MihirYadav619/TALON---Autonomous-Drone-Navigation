"""Record a demo take: AirSim window + perception feed, clock-locked to the director log.

Both streams are written at a fixed 30 fps on the same wall clock (frame k is the
newest image available at t_start + k/30), so video time maps exactly onto the
timestamps in cues.jsonl / telemetry.jsonl.

    <out>/airsim.mp4       the simulator window (chase camera), 1280x720
    <out>/feed.mp4         the stack's annotated perception feed (/video_feed)
    <out>/recording.json   t_start, fps, sizes

Usage (stack + simulator already running):
    python demo/record.py --scenario city --out ../demo_output/runs/city_take1
"""

import argparse
import ctypes
import ctypes.wintypes as W
import json
import os
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import director  # noqa: E402

FPS = 30
FFMPEG = os.environ.get("FFMPEG_BIN") or os.path.join(
    os.path.dirname(sys.executable), "..", "lib", "site-packages", "imageio_ffmpeg",
    "binaries", "ffmpeg-win-x86_64-v9.0.2.exe")

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32
# 64-bit handles: declare signatures so ctypes does not truncate them to int.
_H = ctypes.c_void_p
user32.GetDC.restype = _H
user32.GetDC.argtypes = [_H]
user32.ReleaseDC.argtypes = [_H, _H]
gdi32.CreateCompatibleDC.restype = _H
gdi32.CreateCompatibleDC.argtypes = [_H]
gdi32.CreateDIBSection.restype = _H
gdi32.CreateDIBSection.argtypes = [_H, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p), _H, ctypes.c_uint]
gdi32.SelectObject.restype = _H
gdi32.SelectObject.argtypes = [_H, _H]
gdi32.BitBlt.argtypes = [_H, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _H, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
gdi32.DeleteObject.argtypes = [_H]
gdi32.DeleteDC.argtypes = [_H]
user32.PrintWindow.argtypes = [_H, _H, ctypes.c_uint]
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    pass


# ------------------------------------------------------------------ windows
def port_owner(port: int):
    """PID of the process listening on `port` (the simulator that owns this worktree's RPC port)."""
    import subprocess
    out = subprocess.run(["powershell", "-NoProfile", "-Command",
                          f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue).OwningProcess"],
                         capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None


def find_window(substrings, pid=None):
    """Visible window whose title contains one of `substrings`; with `pid`, only that process's
    windows (several simulators with the same title can run side by side)."""
    hits = []

    def cb(h, _):
        n = user32.GetWindowTextLengthW(h)
        if pid is not None:
            owner = W.DWORD()
            user32.GetWindowThreadProcessId(h, ctypes.byref(owner))
            if owner.value != pid:
                return True
        if n and user32.IsWindowVisible(h):
            buf = ctypes.create_unicode_buffer(n + 1)
            user32.GetWindowTextW(h, buf, n + 1)
            if any(s in buf.value for s in substrings):
                hits.append((h, buf.value))
        return True

    user32.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, W.HWND, W.LPARAM)(cb), 0)
    return hits[0] if hits else (None, None)


def client_rect(h):
    r = W.RECT()
    user32.GetClientRect(h, ctypes.byref(r))
    p = W.POINT(0, 0)
    user32.ClientToScreen(h, ctypes.byref(p))
    return p.x, p.y, r.right & ~1, r.bottom & ~1


def set_topmost(h, on: bool):
    HWND_TOPMOST, HWND_NOTOPMOST = -1, -2
    SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW = 0x2, 0x1, 0x40
    if on and user32.IsIconic(h):
        user32.ShowWindow(h, 9)  # SW_RESTORE a minimized simulator window
        time.sleep(1.0)
    user32.SetWindowPos(h, HWND_TOPMOST if on else HWND_NOTOPMOST, 0, 0, 0, 0,
                        SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
    if on:
        user32.SetForegroundWindow(h)


class GdiGrabber:
    """BitBlt a screen rectangle into a numpy BGR array (~5 ms at 1280x720)."""

    def __init__(self, x, y, w, h):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.hdc_screen = user32.GetDC(0)
        self.hdc = gdi32.CreateCompatibleDC(self.hdc_screen)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [("biSize", W.DWORD), ("biWidth", W.LONG), ("biHeight", W.LONG),
                        ("biPlanes", W.WORD), ("biBitCount", W.WORD), ("biCompression", W.DWORD),
                        ("biSizeImage", W.DWORD), ("biXPelsPerMeter", W.LONG),
                        ("biYPelsPerMeter", W.LONG), ("biClrUsed", W.DWORD), ("biClrImportant", W.DWORD)]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth, bmi.biHeight = w, -h  # top-down
        bmi.biPlanes, bmi.biBitCount = 1, 32
        self.bits = ctypes.c_void_p()
        self.hbmp = gdi32.CreateDIBSection(self.hdc, ctypes.byref(bmi), 0, ctypes.byref(self.bits), None, 0)
        gdi32.SelectObject(self.hdc, self.hbmp)
        self.buf = (ctypes.c_ubyte * (w * h * 4)).from_address(self.bits.value)

    def grab(self):
        SRCCOPY = 0x00CC0020
        gdi32.BitBlt(self.hdc, 0, 0, self.w, self.h, self.hdc_screen, self.x, self.y, SRCCOPY)
        return np.frombuffer(self.buf, dtype=np.uint8).reshape(self.h, self.w, 4)[:, :, :3].copy()

    def grab_window(self, hwnd):
        """Render the window's own client area, even when other windows cover it."""
        PW_CLIENTONLY, PW_RENDERFULLCONTENT = 0x1, 0x2
        user32.PrintWindow(hwnd, self.hdc, PW_CLIENTONLY | PW_RENDERFULLCONTENT)
        return np.frombuffer(self.buf, dtype=np.uint8).reshape(self.h, self.w, 4)[:, :, :3].copy()

    def close(self):
        gdi32.DeleteObject(self.hbmp)
        gdi32.DeleteDC(self.hdc)
        user32.ReleaseDC(0, self.hdc_screen)


def ffmpeg_writer(path, w, h):
    return subprocess.Popen(
        [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
         "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE)


class FeedReader(threading.Thread):
    """Keeps the newest JPEG frame from the stack's MJPEG /video_feed."""

    def __init__(self, url):
        super().__init__(daemon=True)
        self.url, self.latest, self.count, self.stop = url, None, 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                with requests.get(self.url, stream=True, timeout=(5, 10)) as r:
                    buf = b""
                    for chunk in r.iter_content(chunk_size=16384):
                        if self.stop.is_set():
                            return
                        buf += chunk
                        a = buf.find(b"\xff\xd8")
                        b = buf.find(b"\xff\xd9", a + 2)
                        if a != -1 and b != -1:
                            img = cv2.imdecode(np.frombuffer(buf[a:b + 2], np.uint8), cv2.IMREAD_COLOR)
                            buf = buf[b + 2:]
                            if img is not None:
                                self.latest = img
                                self.count += 1
            except Exception:
                time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:" + os.environ.get("TALON_DASH_PORT", "5020"))
    ap.add_argument("--window", default="CityEnviron,AirSimNH,Blocks")
    ap.add_argument("--rpc-port", type=int, default=int(os.environ.get("TALON_RPC_PORT", "41471")),
                    help="record only the simulator that listens on this AirSim port")
    ap.add_argument("--preroll", type=float, default=3.0)
    ap.add_argument("--postroll", type=float, default=3.0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    sim_pid = port_owner(a.rpc_port)
    if sim_pid is None:
        sys.exit(f"no simulator is listening on port {a.rpc_port}")
    hwnd, title = find_window(a.window.split(","), sim_pid)
    if not hwnd:
        sys.exit(f"simulator window of PID {sim_pid} not found ({a.window})")
    set_topmost(hwnd, True)  # restores a minimized window
    set_topmost(hwnd, False)  # PrintWindow does not need it on top
    time.sleep(0.5)
    x, y, w, h = client_rect(hwnd)
    print(f"[record] capturing '{title.strip()}' at {x},{y} {w}x{h}")

    grabber = GdiGrabber(x, y, w, h)
    feed = FeedReader(f"{a.base}/video_feed")
    feed.start()
    fw, fh = 640, 480
    sim_out = ffmpeg_writer(os.path.join(a.out, "airsim.mp4"), w, h)
    feed_out = ffmpeg_writer(os.path.join(a.out, "feed.mp4"), fw, fh)

    stop = threading.Event()
    stats = {"frames": 0, "late": 0, "feed_frames_at_start": 0}
    blank = np.zeros((fh, fw, 3), np.uint8)
    t_start = time.time()

    def capture_loop():
        k = 0
        last_sim = None
        while not stop.is_set():
            target = t_start + k / FPS
            now = time.time()
            if now < target:
                time.sleep(target - now)
            elif now - target > 1.0 / FPS:
                stats["late"] += 1  # behind: repeat the previous image for this slot
            if k % FPS == 0 and user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, 4)     # SW_SHOWNOACTIVATE: Unreal stops rendering a minimized window
            if last_sim is None or time.time() - target < 1.0 / FPS:
                last_sim = grabber.grab_window(hwnd)
            sim_out.stdin.write(last_sim.tobytes())
            f = feed.latest
            f = blank if f is None else (f if f.shape[:2] == (fh, fw) else cv2.resize(f, (fw, fh)))
            feed_out.stdin.write(f.tobytes())
            k += 1
            stats["frames"] = k

    cap = threading.Thread(target=capture_loop, daemon=True)
    cap.start()
    meta = {"t_start": t_start, "fps": FPS, "airsim_size": [w, h], "feed_size": [fw, fh],
            "window": title.strip(), "scenario": a.scenario}
    with open(os.path.join(a.out, "recording.json"), "w") as f:
        json.dump(meta, f, indent=2)

    rc = 1
    try:
        # the stack saves its feed overlay as RGBA layers; compose puts them on the smooth
        # camera sub-window of the simulator recording
        try:
            r = requests.post(f"{a.base}/api/overlay_log", json={"dir": os.path.abspath(os.path.join(a.out, "overlay"))},
                              timeout=5)
            print(f"[record] overlay layers: {r.json()}")
        except Exception as e:
            print(f"[record] overlay layers not available ({e})")
        time.sleep(a.preroll)
        rc = director.listen(a.base, a.out) if a.scenario == "live" else director.run(a.scenario, a.base, a.out)
        time.sleep(a.postroll)
    finally:
        try:
            requests.post(f"{a.base}/api/overlay_log", json={}, timeout=5)
        except Exception:
            pass
        stop.set()
        cap.join(timeout=5)
        for p in (sim_out, feed_out):
            p.stdin.close()
            p.wait()
        feed.stop.set()
        grabber.close()
        pass
        meta.update({"t_end": time.time(), "frames": stats["frames"], "late_slots": stats["late"],
                     "feed_frames_received": feed.count})
        with open(os.path.join(a.out, "recording.json"), "w") as f:
            json.dump(meta, f, indent=2)
        dur = meta["t_end"] - t_start
        print(f"[record] {stats['frames']} frames over {dur:.1f}s, late slots {stats['late']}, "
              f"feed frames {feed.count} (~{feed.count / max(dur, 1):.1f} fps)")
    sys.exit(rc)


if __name__ == "__main__":
    main()
