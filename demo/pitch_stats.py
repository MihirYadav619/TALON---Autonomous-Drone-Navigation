"""Summarise pitch jitter in a cruise window: high-pass pitch, RMS, dominant frequency."""
import json, sys
import numpy as np

def stats(path, cues_dir=None):
    R = json.load(open(path))
    t = np.array([r["t"] for r in R]); p = np.array([r["pitch"] for r in R])
    v = np.hypot([r["vx"] for r in R], [r["vy"] for r in R])
    cruise = v > 2.5                      # horizontal transit only
    if cruise.sum() < 40:
        return None
    tc, pc = t[cruise], p[cruise]
    # remove slow trend (steady forward tilt) with a 1 s moving average, keep the wobble
    fs = len(tc) / (tc[-1] - tc[0])
    k = max(3, int(fs))
    trend = np.convolve(pc, np.ones(k) / k, mode="same")
    w = (pc - trend)[k:-k]
    spec = np.abs(np.fft.rfft(w - w.mean())); f = np.fft.rfftfreq(len(w), 1 / fs)
    dom = f[1:][np.argmax(spec[1:])]
    dp = np.abs(np.diff(pc)) * fs
    return {"samples": int(cruise.sum()), "fs_hz": round(fs, 1), "pitch_mean_deg": round(float(pc.mean()), 2),
            "wobble_rms_deg": round(float(w.std()), 2), "wobble_p2p_deg": round(float(np.ptp(w)), 1),
            "dominant_hz": round(float(dom), 2), "pitch_rate_p95_dps": round(float(np.percentile(dp, 95)), 1)}

if __name__ == "__main__":
    for pth in sys.argv[1:]:
        print(pth, stats(pth))
