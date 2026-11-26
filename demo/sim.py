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

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
AR511 = os.path.dirname(REPO)
LOGS = os.path.join(AR511, "demo_output", "logs")

ENVS = {
    "city": {
        "exe": os.path.join(AR511, "CityEnviron.zip", "CityEnviron", "WindowsNoEditor", "CityEnviron.exe"),
        "proc": "CityEnviron.exe",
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
    kill_port(5000)
    for e in ENVS.values():
        kill_image(e["proc"])
        kill_image(e["proc"].replace(".exe", "-Win64-Shipping.exe"))
    time.sleep(2)


def up(env: str, settle: float, parser: str = "gemini", paint: bool = False, res: str = "1280x720"):
    cfg = ENVS[env]
    down()
    os.makedirs(LOGS, exist_ok=True)
    print(f"[sim] launching {cfg['exe']}")
    rx, ry = res.lower().split("x")
    subprocess.Popen([cfg["exe"], "-windowed", f"-ResX={rx}", f"-ResY={ry}"],
                     creationflags=subprocess.DETACHED_PROCESS)
    t0 = time.time()
    while not port_open(41451):
        if time.time() - t0 > 120:
            sys.exit("[sim] AirSim RPC port never opened")
        time.sleep(1)
    time.sleep(settle)  # let the level finish streaming in
    if env == "neighborhood" and paint:
        # scene set-up: house numbers painted on the roofs (the drone reads them with its camera)
        r = subprocess.run([sys.executable, os.path.join(HERE, "paint_house_numbers.py")],
                           capture_output=True, text=True, timeout=300)
        print((r.stdout.strip().splitlines() or ["[paint] no output"])[-1])
    log = open(os.path.join(LOGS, f"stack_{env}.log"), "w", encoding="utf-8")
    env_vars = dict(os.environ, PYTHONUNBUFFERED="1",
                    TALON_HOUSE_NUMBERS="roof" if (env == "neighborhood" and paint) else "camera")
    subprocess.Popen([sys.executable, "-m", "realtime_citynav.main", "--airsim-ip", "127.0.0.1",
                      "--env", env, "--engine", cfg["engine"]] + (["--no-llm"] if parser == "rules" else []),
                     cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env_vars,
                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.DETACHED_PROCESS)
    t0 = time.time()
    while True:
        try:
            if requests.get("http://127.0.0.1:5000/api/telemetry", timeout=2).ok:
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
    ap.add_argument("--env", default="city", choices=sorted(ENVS))
    ap.add_argument("--settle", type=float, default=8.0)
    ap.add_argument("--paint", action="store_true",
                    help="NH: paint house numbers on the roofs and read them with the zoom camera "
                         "(default: the drone numbers the houses itself)")
    ap.add_argument("--parser", default="gemini", choices=["gemini", "rules"])
    ap.add_argument("--res", default="1280x720",
                    help="simulator window size; 1920x1080 for recordings (camera sub-window is larger)")
    a = ap.parse_args()
    down() if a.cmd == "down" else up(a.env, a.settle, a.parser, a.paint, a.res)
