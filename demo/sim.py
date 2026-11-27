"""Start / restart the AirSim environment and the TALON stack for a clean take.

    python demo/sim.py up --env city            # (re)launch simulator + stack, wait until ready
    python demo/sim.py down                     # stop stack and simulator

AirSim's reset() crashes some packaged environments, so a clean take restarts the
simulator process instead. Stack output goes to ../demo_output/logs/stack_<env>.log.
"""

import argparse
import os
import socket
import subprocess
import sys
import time

import json

import requests

# This worktree runs its own simulator + stack beside the main demo checkout:
# AirSim RPC on RPC_PORT (via its own settings file) and the dashboard on DASH_PORT.
RPC_PORT = int(os.environ.get("TALON_RPC_PORT", "41471"))
DASH_PORT = int(os.environ.get("TALON_DASH_PORT", "5020"))

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
AR511 = os.path.dirname(REPO)
LOGS = os.path.join(AR511, "demo_output", os.environ.get("TALON_LOG_DIR", "logs_nh4"))
PIDS = os.path.join(LOGS, "pids.json")
SETTINGS = os.path.join(LOGS, "airsim_settings.json")


def write_settings(capture: bool = False):
    """The user's AirSim settings with this worktree's RPC port. capture=True: full-HD scene and
    segmentation images for the overhead map pictures (no stack runs then)."""
    src = os.path.join(os.path.expanduser("~"), "Documents", "AirSim", "settings.json")
    cfg = json.load(open(src, encoding="utf-8"))
    cfg["ApiServerPort"] = RPC_PORT
    if capture:
        cfg["CameraDefaults"]["CaptureSettings"] = [
            {"ImageType": t, "Width": 1920, "Height": 1080, "FOV_Degrees": 90} for t in (0, 5)]
        cfg.pop("SubWindows", None)
    json.dump(cfg, open(SETTINGS, "w", encoding="utf-8"), indent=2)

ENVS = {
    "city": {
        "exe": os.path.join(AR511, "CityEnviron.zip", "CityEnviron", "WindowsNoEditor", "CityEnviron.exe"),
        "proc": "CityEnviron.exe",
        "engine": "segmentation",
    },
    "inspection": {
        # BashMocha/Prompting-LLMs-for-Aerial-Navigation release scene (UE5 Blocks build):
        # two wind turbines, a solar farm, three power-line towers, a car and a crowd
        "exe": os.path.join(AR511, "AirSimInspection_dl", "Blocks", "Binaries", "Win64", "Blocks.exe"),
        "proc": "Blocks.exe",
        "engine": "segmentation",
    },
    "neighborhood": {
        "exe": os.path.join(AR511, "AirSimNH", "WindowsNoEditor", "AirSimNH.exe"),
        "proc": "AirSimNH.exe",
        "engine": "segmentation",   # class per pixel; objects/colours/positions come from the camera (semantic_nh)
    },
}


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def kill_image(name: str):
    subprocess.run(["taskkill", "/IM", name, "/F", "/T"], capture_output=True)


def kill_port(port: int):
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"(Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue).OwningProcess"],
        capture_output=True, text=True).stdout.split()
    for pid in set(out):
        subprocess.run(["taskkill", "/PID", pid, "/F", "/T"], capture_output=True)


def down():
    """Stop only what this worktree started (other checkouts may be running their own sim)."""
    kill_port(DASH_PORT)
    kill_port(RPC_PORT)
    try:
        for pid in json.load(open(PIDS)):
            subprocess.run(["taskkill", "/PID", str(pid), "/F", "/T"], capture_output=True)
    except (OSError, ValueError):
        pass
    time.sleep(2)


def up(env: str, settle: float, parser: str = "gemini", paint: bool = False, res: str = "1280x720",
       capture: bool = False):
    cfg = ENVS[env]
    down()
    os.makedirs(LOGS, exist_ok=True)
    print(f"[sim] launching {cfg['exe']}")
    rx, ry = res.lower().split("x")
    write_settings(capture)
    p = subprocess.Popen([cfg["exe"], "-windowed", f"-ResX={rx}", f"-ResY={ry}", f"-settings={SETTINGS}"],
                         creationflags=subprocess.DETACHED_PROCESS)
    json.dump([p.pid], open(PIDS, "w"))
    t0 = time.time()
    while not port_open(RPC_PORT):
        if time.time() - t0 > 120:
            sys.exit("[sim] AirSim RPC port never opened")
        time.sleep(1)
    time.sleep(settle)  # let the level finish streaming in
    if capture:
        print(f"[sim] {env} up for overhead capture on port {RPC_PORT} (no stack)")
        return
    if env == "neighborhood" and paint:
        # scene set-up: house numbers painted on the roofs (the drone reads them with its camera)
        r = subprocess.run([sys.executable, os.path.join(HERE, "paint_house_numbers.py")],
                           capture_output=True, text=True, timeout=300)
        print((r.stdout.strip().splitlines() or ["[paint] no output"])[-1])
    log = open(os.path.join(LOGS, f"stack_{env}.log"), "w", encoding="utf-8")
    env_vars = dict(os.environ, PYTHONUNBUFFERED="1",
                    TALON_HOUSE_NUMBERS="roof" if (env == "neighborhood" and paint) else "camera")
    env_vars["AIRSIM_PORT"] = str(RPC_PORT)
    st = subprocess.Popen([sys.executable, "-m", "realtime_citynav.main", "--airsim-ip", "127.0.0.1",
                      "--airsim-port", str(RPC_PORT), "--port", str(DASH_PORT),
                      "--env", env, "--engine", cfg["engine"]] + (["--no-llm"] if parser == "rules" else []),
                     cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env_vars,
                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS)
    json.dump([p.pid, st.pid], open(PIDS, "w"))
    t0 = time.time()
    while True:
        try:
            if requests.get(f"http://127.0.0.1:{DASH_PORT}/api/telemetry", timeout=2).ok:
                break
        except requests.RequestException:
            pass
        if time.time() - t0 > 90:
            sys.exit("[sim] stack did not come up; see " + log.name)
        time.sleep(1)
    time.sleep(4)  # first perception frames
    print(f"[sim] {env} ready (sim + stack, parser={parser}) in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["up", "down"])
    ap.add_argument("--env", default="neighborhood", choices=sorted(ENVS))
    ap.add_argument("--settle", type=float, default=8.0)
    ap.add_argument("--paint", action="store_true",
                    help="NH: paint house numbers on the roofs and read them with the zoom camera "
                         "(default: the drone numbers the houses itself)")
    ap.add_argument("--parser", default="gemini", choices=["gemini", "rules"])
    ap.add_argument("--res", default="1280x720",
                    help="simulator window size; 1920x1080 for recordings (camera sub-window is larger)")
    ap.add_argument("--capture", action="store_true", help="simulator only, full-HD images (overhead_map.py)")
    a = ap.parse_args()
    down() if a.cmd == "down" else up(a.env, a.settle, a.parser, a.paint, a.res, a.capture)
