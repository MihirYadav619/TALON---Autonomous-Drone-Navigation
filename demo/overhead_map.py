"""Overhead pictures of the whole Neighborhood -> one top-down mosaic (RGB + class per pixel).

Scene preparation for the "explore and map" demo: the map the drone "makes" is prepared
beforehand from these pictures (see neighborhood_map.py). Needs a simulator started with

    python demo/sim.py up --env neighborhood --capture
    python demo/overhead_map.py                  # -> ../demo_output/map/overhead_{rgb.png,cls.npy}
"""

import math
import os
import sys
import time

import airsim
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from realtime_citynav import semantic_nh  # noqa: E402
from sim import RPC_PORT  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "demo_output", "map")
ALT = 200.0                      # m above the ground for each picture
MPP = 0.25                       # mosaic metres per pixel
X_RANGE = (-190.0, 190.0)        # north (NED x) covered by the mosaic
Y_RANGE = (-210.0, 210.0)        # east (NED y)
CENTRES = [(x, y) for x in (-150.0, -75.0, 0.0, 75.0, 150.0) for y in (-130.0, 0.0, 130.0)]


def grab(c, x, y, kind):
    pose = airsim.Pose(airsim.Vector3r(x, y, -ALT), airsim.to_quaternion(0, 0, 0))
    req = [airsim.ImageRequest("front_center", kind, False, False)]
    for _ in range(3):
        c.simSetVehiclePose(pose, True)
        time.sleep(0.4)
    c.simGetImages(req)                                  # flush a frame from the old pose
    c.simSetVehiclePose(pose, True)
    r = c.simGetImages(req)[0]
    return np.frombuffer(r.image_data_uint8, np.uint8).reshape(r.height, r.width, -1)[:, :, :3].copy()


def main():
    os.makedirs(OUT, exist_ok=True)
    c = airsim.MultirotorClient(port=RPC_PORT)
    c.confirmConnection()
    semantic_nh.setup_segmentation(c)
    c.simSetCameraPose("front_center", airsim.Pose(airsim.Vector3r(0, 0, 0),
                                                    airsim.to_quaternion(math.radians(-90), 0, 0)))
    H = int((X_RANGE[1] - X_RANGE[0]) / MPP)
    W = int((Y_RANGE[1] - Y_RANGE[0]) / MPP)
    # world coordinates of every mosaic pixel (row 0 = north edge)
    xs = X_RANGE[1] - (np.arange(H) + 0.5) * MPP
    ys = Y_RANGE[0] + (np.arange(W) + 0.5) * MPP
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    cen = np.array(CENTRES)
    owner = np.argmin((X[..., None] - cen[:, 0]) ** 2 + (Y[..., None] - cen[:, 1]) ** 2, axis=-1)
    rgb = np.zeros((H, W, 3), np.uint8)
    seg = np.zeros((H, W, 3), np.uint8)
    for k, (cx, cy) in enumerate(CENTRES):
        im = grab(c, cx, cy, airsim.ImageType.Scene)
        sg = grab(c, cx, cy, airsim.ImageType.Segmentation)
        h, w = im.shape[:2]
        f = (w / 2) / math.tan(math.radians(45))
        mu = (w / 2 + (Y - cy) * f / ALT).astype(np.float32)
        mv = (h / 2 - (X - cx) * f / ALT).astype(np.float32)
        m = owner == k
        rgb[m] = cv2.remap(im, mu, mv, cv2.INTER_LINEAR)[m]
        seg[m] = cv2.remap(sg, mu, mv, cv2.INTER_NEAREST)[m]
        print(f"[overhead] tile {k + 1}/{len(CENTRES)} at ({cx:.0f}, {cy:.0f})")
    cls = np.zeros((H, W), np.uint8)
    for cid, (r, g, b) in semantic_nh.PALETTE_RGB.items():
        cls[np.abs(seg.astype(int) - np.array([b, g, r])).sum(-1) < 12] = cid
    cv2.imwrite(os.path.join(OUT, "overhead_rgb.png"), rgb)
    np.save(os.path.join(OUT, "overhead_cls.npy"), cls)
    np.save(os.path.join(OUT, "overhead_meta.npy"), np.array([X_RANGE[1], Y_RANGE[0], MPP]))
    c.simSetVehiclePose(airsim.Pose(airsim.Vector3r(0, 0, -2), airsim.to_quaternion(0, 0, 0)), True)
    print(f"[overhead] mosaic {W}x{H} px at {MPP} m/px -> {OUT}")


if __name__ == "__main__":
    main()
