"""Synthesize the teaser's music and SFX from out/events-<cut>.json (written by events.js).

    uv run --with numpy --with scipy python audio.py 60   -> ../out/audio-60.wav (48 kHz stereo, ~-14 LUFS)

Everything is generated here: an original 128 BPM track in A minor (Am-F-C-G), drums, bass,
supersaw pads, arps, risers and impacts, plus UI/keyboard SFX placed on the video's events.
"""

import json
import os
import re
import subprocess
import sys

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt, sosfilt_zi

SR = 48000
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
rng = np.random.default_rng(7)


def t_(dur):
    return np.arange(int(dur * SR)) / SR


def env_exp(dur, tau, attack=0.002):
    t = t_(dur)
    a = np.clip(t / attack, 0, 1)
    return a * np.exp(-t / tau)


def noise(dur):
    return rng.standard_normal(int(dur * SR))


def filt(x, kind, f, order=2):
    if kind == "bp":
        sos = butter(order, [f[0] / (SR / 2), f[1] / (SR / 2)], "bandpass", output="sos")
    else:
        sos = butter(order, min(f, SR / 2 * 0.95) / (SR / 2), kind, output="sos")
    return sosfilt(sos, x)


def sweep_filter(x, cutoff_fn, kind="lowpass", block=512):
    """Time-varying 2nd-order filter; cutoff_fn(t_seconds_array_of_block_starts) -> Hz."""
    y = np.zeros_like(x)
    zi = None
    for s in range(0, len(x), block):
        fc = float(np.clip(cutoff_fn(s / SR), 30, SR / 2 * 0.95))
        sos = butter(2, fc / (SR / 2), kind, output="sos")
        if zi is None:
            zi = sosfilt_zi(sos) * 0
        y[s:s + block], zi = sosfilt(sos, x[s:s + block], zi=zi)
    return y


def saw(freq, dur, phase=0.0):
    ph = (phase + freq * t_(dur)) % 1.0
    return 2 * ph - 1


class Bus:
    def __init__(self, n):
        self.x = np.zeros((2, n))

    def add(self, t, sig, gain=1.0, pan=0.0):
        s = int(round(t * SR))
        if s >= self.x.shape[1] or len(sig) == 0:
            return
        if s < 0:
            sig = sig[-s:]
            s = 0
        e = min(self.x.shape[1], s + len(sig))
        sig = sig[: e - s] * gain
        l, r = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
        self.x[0, s:e] += sig * l * 1.414
        self.x[1, s:e] += sig * r * 1.414


def reverb(x, seconds=2.2, wet=0.3, predelay=0.02):
    n = int(seconds * SR)
    tt = np.arange(n) / SR
    out = np.zeros_like(x)
    for ch in range(2):
        ir = rng.standard_normal(n) * np.exp(-tt / (seconds / 6.9))
        ir = filt(ir, "lowpass", 6000)
        ir[: int(predelay * SR)] = 0
        ir /= np.sqrt(np.sum(ir ** 2))
        out[ch] = fftconvolve(x[ch], ir)[: x.shape[1]]
    return x * (1 - wet) + out * wet * 1.6


# ---------------- instruments ----------------
def kick():
    d = 0.42
    t = t_(d)
    f = 48 + 110 * np.exp(-t / 0.035)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.16)
    click = filt(noise(d), "highpass", 3000) * np.exp(-t / 0.004) * 0.35
    return np.tanh(1.6 * (body + click))


def clap():
    d = 0.35
    x = np.zeros(int(d * SR))
    for k, off in enumerate([0, 0.011, 0.022]):
        s = int(off * SR)
        b = noise(0.02) * np.exp(-t_(0.02) / 0.004)
        x[s:s + len(b)] += b
    x += noise(d) * np.exp(-t_(d) / 0.09) * 0.5
    return filt(x, "bp", (900, 3500)) * 1.2


def hat(open_=False):
    d = 0.25 if open_ else 0.05
    x = filt(noise(d), "highpass", 7500) * np.exp(-t_(d) / (0.07 if open_ else 0.012))
    return x * (0.5 if open_ else 0.6)


def snare():
    d = 0.18
    t = t_(d)
    tone = np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.03)
    nz = filt(noise(d), "bp", (1500, 7000)) * np.exp(-t / 0.06)
    return 0.5 * tone + nz


def crash():
    d = 2.5
    return filt(noise(d), "highpass", 4000) * np.exp(-t_(d) / 0.7) * 0.6


NOTE = {n: 440 * 2 ** ((i - 9) / 12) for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}


def hz(name, octave):
    return NOTE[name] * 2 ** (octave - 4)


# Am - F - C - G
CHORDS = [
    ("A", [("A", 3), ("C", 4), ("E", 4), ("A", 4)]),
    ("F", [("F", 3), ("A", 3), ("C", 4), ("F", 4)]),
    ("C", [("G", 3), ("C", 4), ("E", 4), ("G", 4)]),
    ("G", [("G", 3), ("B", 3), ("D", 4), ("G", 4)]),
]
ROOT_OCT = {"A": 1, "F": 1, "C": 2, "G": 1}


def supersaw(freq, dur, voices=7, detune=0.012):
    x = np.zeros(int(dur * SR))
    for v in range(voices):
        d = (v - (voices - 1) / 2) / ((voices - 1) / 2) * detune
        x += saw(freq * (1 + d), dur, phase=rng.random())
    return x / voices


def pluck(freq, dur=0.22):
    t = t_(dur)
    x = saw(freq, dur) * 0.6 + np.sign(np.sin(2 * np.pi * freq * t)) * 0.3
    y = sweep_filter(x, lambda s: 800 + 5000 * np.exp(-s / 0.05), block=128)
    return y * np.exp(-t / 0.09)


# ---------------- SFX ----------------
def sfx_key(v):
    d = 0.05
    t = t_(d)
    click = filt(noise(d), "bp", (2500, 9000)) * np.exp(-t / 0.0035)
    thock = np.sin(2 * np.pi * (1700 + 900 * v) * t) * np.exp(-t / 0.006) * 0.35
    low = np.sin(2 * np.pi * 220 * t) * np.exp(-t / 0.012) * 0.25
    return (click + thock + low) * 0.55


def sfx_enter():
    d = 0.14
    t = t_(d)
    body = np.sin(2 * np.pi * (140 + 60 * np.exp(-t / 0.01)) * t) * np.exp(-t / 0.035)
    click = filt(noise(d), "bp", (1500, 6000)) * np.exp(-t / 0.006)
    return (body * 0.9 + click * 0.8) * 0.9


def sfx_tick(v):
    d = 0.03
    t = t_(d)
    return np.sin(2 * np.pi * (2200 + 1800 * v) * t) * np.exp(-t / 0.006) * 0.35


def sfx_line():
    d = 0.03
    t = t_(d)
    return filt(noise(d), "bp", (1500, 5000)) * np.exp(-t / 0.004) * 0.25 + np.sin(2 * np.pi * 1500 * t) * np.exp(-t / 0.005) * 0.12


def sfx_blip(v):
    d = 0.16
    t = t_(d)
    f = 660 * (1 + v)
    x = np.sin(2 * np.pi * f * t) * np.exp(-t / 0.05) + 0.5 * np.sin(2 * np.pi * 1.5 * f * t) * np.exp(-t / 0.03) * (t > 0.045)
    return x * 0.3


def sfx_chime():
    d = 1.2
    t = t_(d)
    x = sum(a * np.sin(2 * np.pi * f * t) * np.exp(-t / tau) for f, a, tau in [(1318.5, 0.5, 0.5), (1975.5, 0.35, 0.35), (2637, 0.2, 0.25), (3951, 0.08, 0.15)])
    return x * 0.35


def sfx_glitch():
    d = 0.16
    x = noise(d)
    x = np.round(x * 3) / 3  # bitcrush
    sq = np.sign(np.sin(2 * np.pi * 95 * t_(d))) * 0.6
    gate = (np.floor(t_(d) * 60) % 2 == 0).astype(float)
    return (filt(x, "bp", (300, 6000)) * 0.5 + sq * 0.5) * gate * np.exp(-t_(d) / 0.08) * 0.45


def sfx_hit():
    d = 0.6
    t = t_(d)
    f = 40 + 90 * np.exp(-t / 0.05)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.18)
    nz = filt(noise(d), "lowpass", 3000) * np.exp(-t / 0.05) * 0.5
    return np.tanh(1.5 * (boom + nz)) * 0.8


def sfx_impact(big=False):
    d = 3.5 if big else 2.2
    t = t_(d)
    f = 28 + 70 * np.exp(-t / 0.12)
    boom = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / (0.9 if big else 0.55))
    nz = filt(noise(d), "lowpass", 5000) * np.exp(-t / 0.25) * 0.6
    metal = filt(noise(d), "bp", (2500, 9000)) * np.exp(-t / 0.6) * 0.18
    return np.tanh(1.8 * (boom + nz + metal)) * 0.95


def sfx_whoosh(up=True, d=0.4):
    x = noise(d)
    lo, hi = (400, 6000) if up else (6000, 400)
    y = sweep_filter(x, lambda s: lo * (hi / lo) ** (s / d), kind="lowpass", block=256)
    y = filt(y, "highpass", 200)
    t = t_(d)
    e = np.sin(np.pi * np.clip(t / d, 0, 1)) ** 2
    return y * e * 0.6


def sfx_sweep(d):
    t = t_(d)
    f = 300 * (4 ** (t / d))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * (0.6 + 0.4 * np.sin(2 * np.pi * 16 * t))
    return x * np.clip(t / 0.05, 0, 1) * np.clip((d - t) / 0.05, 0, 1) * 0.16


def riser(d):
    t = t_(d)
    nz = sweep_filter(noise(d), lambda s: 300 * (40 ** (s / d)), kind="lowpass", block=256)
    nz = filt(nz, "highpass", 150)
    f = 110 * (8 ** (t / d))
    ph = 2 * np.pi * np.cumsum(f) / SR
    tone = (np.sin(ph) + 0.4 * np.sin(2.01 * ph)) * 0.25
    amp = (t / d) ** 2
    return (nz * 0.8 + tone) * amp


# ---------------- arrangement ----------------
def build(ev):
    dur, BEAT, BAR = ev["duration"], ev["beat"], ev["bar"]
    n = int(dur * SR)
    drums, bass, music, fx, sfx = (Bus(n) for _ in range(5))
    K, C, HC, HO, SN, CR = kick(), clap(), hat(), hat(True), snare(), crash()
    kicks = []
    cut_curve = []  # (start, end, f0, f1) for the pad lowpass

    for s in ev["music"]:
        kind, t0, bars = s["kind"], s["start"], s["bars"]
        for b in range(bars):
            tb = t0 + b * BAR
            last = b == bars - 1
            bar_index = int(round(tb / BAR))
            root, chord = CHORDS[bar_index % 4]
            # ---- drums ----
            if kind in ("groove", "drop"):
                for k in range(4):
                    kicks.append(tb + k * BEAT)
                for k in (1, 3):
                    drums.add(tb + k * BEAT, C, 0.55 if kind == "drop" else 0.4, 0.05)
                for k in range(4):
                    drums.add(tb + k * BEAT + BEAT / 2, HO, 0.35 if kind == "drop" else 0.25, 0.25)
                for k in range(16):
                    drums.add(tb + k * BEAT / 4, HC, (0.22 if k % 2 else 0.3) * (1 if kind == "drop" else 0.7), -0.3)
            elif kind == "half":
                kicks += [tb, tb + 2 * BEAT]
                drums.add(tb + 2 * BEAT, C, 0.4)
                for k in range(8):
                    drums.add(tb + k * BEAT / 2, HC, 0.25, -0.3)
            elif kind == "build":
                kicks += [tb, tb + 2 * BEAT]
                for k in range(8):
                    drums.add(tb + k * BEAT / 2, SN, 0.15 + 0.3 * k / 8, 0.1)
            elif kind in ("riser", "fill"):
                gap = last
                nk = 4 if not last else 3
                if kind == "fill":
                    nk = 2
                for k in range(nk):
                    kicks.append(tb + k * BEAT)
                steps = 8 if (not last and kind == "riser") else 16
                for k in range(steps):
                    tt = tb + k * BAR / steps
                    if gap and tt >= tb + BAR - BEAT / 2:
                        break
                    drums.add(tt, SN, 0.12 + 0.45 * ((b * BAR + k * BAR / steps) / (bars * BAR)), 0.1)
            elif kind == "intro":
                for k in range(8):
                    drums.add(tb + k * BEAT / 2, HC, 0.12, -0.3)
            elif kind == "outro" and b == 0:
                kicks.append(tb)
                drums.add(tb, CR, 0.8)
            if kind == "drop" and b == 0:
                drums.add(tb, CR, 0.7)
            # ---- bass ----
            r = hz(root, ROOT_OCT[root])
            if kind in ("groove", "drop", "riser", "half", "build", "break", "intro", "fill"):
                sub = np.sin(2 * np.pi * r * t_(BAR)) * np.clip(t_(BAR) / 0.01, 0, 1) * np.clip((BAR - t_(BAR)) / 0.02, 0, 1)
                g = {"intro": 0.25, "break": 0.45, "half": 0.4, "build": 0.4}.get(kind, 0.55)
                if not ((kind in ("riser", "fill")) and last):
                    bass.add(tb, sub, g)
                if kind in ("groove", "drop"):
                    for k in range(4):
                        nb = BEAT / 2
                        x = filt(saw(r * 2, nb), "lowpass", 700 if kind == "groove" else 1100) * np.exp(-t_(nb) / 0.12)
                        bass.add(tb + k * BEAT + BEAT / 2, x, 0.35)
            # ---- pads ----
            if kind != "outro" or b == 0:
                pad_d = BAR * (2.5 if kind == "outro" else 1.0) + 0.03
                x = sum(supersaw(hz(nm, o), pad_d) for nm, o in chord) / 3
                fade = np.clip(t_(pad_d) / 0.02, 0, 1) * np.clip((pad_d - t_(pad_d)) / 0.03, 0, 1)
                if kind == "outro":
                    fade *= np.exp(-t_(pad_d) / 1.6)
                g = {"intro": 0.5, "break": 0.55, "drop": 0.5, "outro": 0.6}.get(kind, 0.42)
                if (kind in ("riser", "fill")) and last:
                    x = x[: int((BAR - BEAT / 2) * SR)]
                    fade = fade[: len(x)]
                music.add(tb, x * fade, g)
            # ---- arp (16ths over chord tones) ----
            if kind in ("drop", "groove", "break", "riser"):
                tones = [hz(nm, o + 1) for nm, o in chord]
                pattern = [0, 1, 2, 3, 2, 1, 2, 3, 0, 1, 2, 3, 2, 3, 2, 1]
                gain = {"drop": 0.22, "groove": 0.1, "break": 0.12, "riser": 0.1}[kind]
                for k in range(16):
                    tt = tb + k * BEAT / 4
                    if kind == "riser" and last and tt >= tb + BAR - BEAT / 2:
                        break
                    music.add(tt, pluck(tones[pattern[k]]), gain, 0.35 if k % 2 else -0.35)
            # ---- lead stabs on the drop's downbeats ----
            if kind == "drop":
                for k, beat in enumerate([0, 1.5, 3]):
                    tones = [hz(nm, o + 1) for nm, o in chord[:3]]
                    d = 0.28
                    x = sum(supersaw(f, d, 5, 0.018) for f in tones) / 3
                    x = filt(x, "lowpass", 5000) * np.exp(-t_(d) / 0.12)
                    music.add(tb + beat * BEAT, x, 0.32)
        # section-level fx
        if kind in ("riser", "fill"):
            d = s["end"] - s["start"] - BEAT / 2
            fx.add(s["start"], riser(d), 0.55)
            cut_curve.append((s["start"], s["end"], 900, 9000))
        elif kind == "build":
            fx.add(s["start"], riser(BAR) * 0.6, 0.35)
            cut_curve.append((s["start"], s["end"], 700, 2600))
        else:
            f = {"intro": 520, "half": 900, "groove": 1900, "drop": 7000, "break": 1300, "outro": 3000}[kind]
            f1 = 500 if kind == "outro" else (1400 if kind == "intro" else f)
            cut_curve.append((s["start"], s["end"], f, f1))

    for k in kicks:
        drums.add(k, K, 0.95)

    def cutoff(ts):
        for a, b_, f0, f1 in cut_curve:
            if a <= ts < b_:
                u = (ts - a) / (b_ - a)
                return f0 * (f1 / f0) ** u
        return 1000

    for ch in range(2):
        music.x[ch] = sweep_filter(music.x[ch], cutoff, block=512)

    # sidechain pump
    tt = np.arange(n) / SR
    sc = np.ones(n)
    for k in kicks:
        s = int(k * SR)
        e = min(n, s + int(0.3 * SR))
        sc[s:e] = np.minimum(sc[s:e], 1 - 0.65 * np.exp(-(tt[s:e] - k) / 0.09))
    music.x *= sc
    bass.x *= sc

    # ---- SFX from the video's events ----
    for e in ev["sfx"]:
        t, ty, v = e["t"], e["type"], e.get("v", 0.5)
        pan = (rng.random() - 0.5) * 0.4
        if ty == "key":
            sfx.add(t, sfx_key(v), 0.9, pan)
        elif ty == "enter":
            sfx.add(t, sfx_enter(), 1.0)
        elif ty == "tick":
            sfx.add(t, sfx_tick(v), 0.8, pan)
        elif ty == "line":
            sfx.add(t, sfx_line(), 0.8, pan)
        elif ty == "blip":
            sfx.add(t, sfx_blip(v), 0.8, pan)
        elif ty == "chime":
            sfx.add(t, sfx_chime(), 0.8)
        elif ty == "glitch":
            sfx.add(t, sfx_glitch(), 0.9, pan)
        elif ty == "hit":
            fx.add(t, sfx_hit(), 0.7)
        elif ty == "slam":
            fx.add(t, sfx_hit(), 0.6)
            fx.add(t, sfx_whoosh(False, 0.25), 0.4)
        elif ty == "impact":
            fx.add(t, sfx_impact(False), 0.9)
        elif ty == "impactBig":
            fx.add(t, sfx_impact(True), 1.0)
        elif ty == "whoosh":
            fx.add(t - 0.1, sfx_whoosh(True, 0.36), 0.5, -0.5)
        elif ty == "whooshUp":
            fx.add(t - 0.2, sfx_whoosh(True, 0.3), 0.35, 0.5)
        elif ty == "sweep":
            fx.add(t, sfx_sweep(e.get("d", 1.0)), 0.8)

    music.x = reverb(music.x, 2.0, 0.25)
    fx.x = reverb(fx.x, 2.6, 0.3)
    drums_r = reverb(drums.x, 1.0, 0.08)
    sfx_r = reverb(sfx.x, 0.6, 0.12)
    mix = drums_r * 0.9 + bass.x * 0.9 + music.x * 0.55 + fx.x * 0.8 + sfx_r * 1.0
    # master fade-in/out
    fin = np.clip(tt / 0.05, 0, 1)
    fout = np.clip((dur - tt) / 1.6, 0, 1) ** 1.5
    mix *= fin * fout
    return mix


def limiter(x, ceiling, look=0.003):
    """Lookahead brickwall: gain = min over a window of ceiling/|x|, then smoothed (never above the raw gain)."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    peak = np.max(np.abs(x), axis=0)
    g = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    L = int(look * SR)
    g = minimum_filter1d(g, size=2 * L + 1, mode="nearest")
    g2 = np.minimum(uniform_filter1d(g, size=L + 1, mode="nearest"), g)
    return x * g2


def lufs(path):
    r = subprocess.run(["ffmpeg", "-nostats", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    i = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)[-1])
    tp = float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", r.stderr)[-1])
    return i, tp


def write_wav(path, x):
    from scipy.io import wavfile
    wavfile.write(path, SR, (np.clip(x, -1, 1).T * 32767).astype(np.int16))


def main():
    cut = sys.argv[1]
    ev = json.load(open(os.path.join(OUT, f"events-{cut}.json")))
    mix = build(ev)
    mix /= np.max(np.abs(mix)) + 1e-9
    path = os.path.join(OUT, f"audio-{cut}.wav")
    gain = 1.0
    for it in range(4):
        y = np.tanh(mix * gain * 1.2) / np.tanh(1.2)  # gentle saturation
        y = limiter(y, 10 ** (-2.8 / 20))
        write_wav(path, y)
        i, tp = lufs(path)
        print(f"pass {it}: gain {gain:.2f} -> {i:.1f} LUFS, true peak {tp:.1f} dBFS", flush=True)
        if abs(i + 14) < 0.4:
            break
        gain *= 10 ** ((-14 - i) / 20)


if __name__ == "__main__":
    main()
