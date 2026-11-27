"""Speak one command to the running TALON stack, during a live take (record.py --scenario live).

The sentence is spoken with Windows text-to-speech into a WAV file, which is sent to the
stack's /api/voice_audio endpoint: Gemini transcribes the audio and the transcript is queued as
the operator's command, exactly like a push-to-talk recording. The cue (speech start, audio,
transcript, when the task finished) is appended to <out>/cues.jsonl for the video edit.

    python demo/say.py --out RUN "Take off" --until altitude_ge 6 --timeout 40
    python demo/say.py --out RUN "Explore the neighbourhood and make a map of it" --until mission_done
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import wave

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import director  # noqa: E402

VOICE = "Microsoft David Desktop"


def tts(text: str, path: str) -> float:
    """Speak text into a 16 kHz mono WAV; returns its duration (s)."""
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        f"$s.SelectVoice('{VOICE}'); $s.Rate = 0;"
        "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono);"
        f"$s.SetOutputToWaveFile('{path}', $f); $s.Speak($env:TALON_SAY); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                   env=dict(os.environ, TALON_SAY=text))
    with wave.open(path) as w:
        return w.getnframes() / w.getframerate()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower().replace("neighborhood", "neighbourhood")).split().__str__()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:5010")
    ap.add_argument("--until", nargs="*", default=["task_done"],
                    help="condition from director.check, or mission_done")
    ap.add_argument("--min", type=float, default=3.0)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--hold", type=float, default=3.0, help="seconds kept after the condition is met")
    ap.add_argument("--speed", type=float, default=1.0, help="playback speed of this step in the edit")
    ap.add_argument("--section", default=None)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "voice"), exist_ok=True)
    cues_path = os.path.join(a.out, "cues.jsonl")
    index = sum(1 for l in open(cues_path, encoding="utf-8") if '"kind": "step"' in l) if os.path.exists(cues_path) else 0
    wav = os.path.abspath(os.path.join(a.out, "voice", f"cmd_{index:02d}.wav"))
    dur = tts(a.text, wav)

    link = director.StackLink(a.base, a.out + os.sep + "voice")    # own logs; the session logs the take
    t_speech = time.time()
    time.sleep(dur)                         # the operator is speaking
    t_sent = time.time()
    for attempt in range(4):              # Gemini occasionally stalls: the stack times out after 15 s
        r = requests.post(f"{a.base}/api/voice_audio", data=open(wav, "rb").read(),
                          headers={"Content-Type": "audio/wav"}, timeout=60).json()
        heard = (r.get("transcript") or "").strip()
        if heard:
            break
        print(f"[say] no transcript ({r}); retrying")
    heard_ok = norm(heard) == norm(a.text)
    print(f"[say] said {a.text!r} ({dur:.1f}s); Gemini heard {heard!r} in {time.time() - t_sent:.1f}s"
          f"{'' if heard_ok else '  <-- MISMATCH'}")

    # wait for the stack to answer, then for the condition
    t0 = time.time()
    ack = None
    while time.time() - t0 < director.ACK_TIMEOUT:
        acks = [n for n in link.narrations_since(t_sent) if n.get("event_type") in
                director.ACK_EVENTS + ("ROUTE_PLANNED", "LANE_START", "TAKEOFF_COMPLETED")]
        if acks:
            ack = acks[0]["t"] - t_sent
            break
        time.sleep(0.1)
    cond = a.until
    if cond and cond[0] == "none":
        cond = None
    elif cond:
        cond = (cond[0],) + tuple(float(v) for v in cond[1:])
    met = False
    t_cond = time.time()
    while True:
        el = time.time() - t_cond
        tel = link.tel()
        if cond is not None and cond[0] == "mission_done":
            m = tel.get("mission") or {}
            ok = m.get("phase") == "DONE" and el > 2
        else:
            ok = director.check(cond, tel, t_cond, {})
        if el >= a.min and ok:
            met = True
            break
        if el >= a.timeout:
            break
        time.sleep(0.1)
    time.sleep(a.hold)
    t1 = time.time()
    rec = {"t": t_speech, "t_sent": t_speech, "t_end": t1, "kind": "step", "index": index, "do": "voice",
           "text": heard or a.text, "said": a.text, "heard_ok": heard_ok, "wav": wav, "speech_s": dur,
           "t_upload": t_sent, "transcribe_s": round(t0 - t_sent, 2), "caption": f"Operator (voice): \"{heard or a.text}\"",
           "section": a.section, "speedup": a.speed, "until": cond, "condition_met": met,
           "ack_latency": ack, "api_response": r, "tel_end": link.tel()}
    with open(cues_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    link.close()
    print(f"[say] {'ok' if met else 'TIMEOUT'} after {t1 - t_cond:.1f}s  mode={rec['tel_end'].get('mode')} "
          f"alt={rec['tel_end'].get('altitude')}")
    sys.exit(0 if met else 1)


if __name__ == "__main__":
    main()
