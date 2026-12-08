"""Synthesize the teaser's music and SFX from out/events-<cut>.json (written by events.js).

    uv run --with numpy --with scipy python audio.py 60   -> ../out/audio-60.wav (48 kHz stereo, ~-14 LUFS)

Everything is generated here: an original 128 BPM darksynth track in A harmonic minor (Am-F-Dm-E), drums, reese bass,
dark pads, pulse arps, a lead riff, risers and impacts, plus UI/keyboard SFX placed on the video's events.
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
    """Hard, saturated darksynth kick with a longer low tail."""
    d = 0.5
    t = t_(d)
    f = 44 + 130 * np.exp(-t / 0.03)
    ph = 2 * np.pi * np.cumsum(f) / SR
    body = np.sin(ph) * np.exp(-t / 0.2)
    click = filt(noise(d), "bp", (1800, 7000)) * np.exp(-t / 0.003) * 0.45
    return np.tanh(2.8 * (body + click)) * 0.9


def clap():
    """Snare + clap layer with a gated (hard-cut) reverb tail: the 80s-noir backbeat."""
    d = 0.42
    t = t_(d)
    x = np.zeros(int(d * SR))
    for off in (0, 0.009, 0.019):
        s = int(off * SR)
        b = noise(0.02) * np.exp(-t_(0.02) / 0.004)
        x[s:s + len(b)] += b
    x = filt(x, "bp", (800, 4000)) * 1.1
    tone = np.sin(2 * np.pi * (180 + 40 * np.exp(-t / 0.01)) * t) * np.exp(-t / 0.04) * 0.5
    tail = filt(noise(d), "bp", (500, 6000)) * 0.32 * (t < 0.26) * np.clip((0.26 - t) / 0.02, 0, 1)
    return np.tanh(1.4 * (x + tone + tail))


def hat(open_=False):
    """Metallic hats: ring-modulated noise, not plain white noise."""
    d = 0.22 if open_ else 0.045
    t = t_(d)
    ring = np.sign(np.sin(2 * np.pi * 5400 * t)) * np.sign(np.sin(2 * np.pi * 7930 * t))
    x = filt(noise(d) * 0.6 + ring * 0.5, "highpass", 6500) * np.exp(-t / (0.06 if open_ else 0.01))
    return x * (0.45 if open_ else 0.55)


def snare():
    d = 0.18
    t = t_(d)
    tone = np.sin(2 * np.pi * 170 * t) * np.exp(-t / 0.03)
    nz = filt(noise(d), "bp", (1200, 6000)) * np.exp(-t / 0.06)
    return 0.5 * tone + nz


def crash():
    d = 2.5
    t = t_(d)
    ring = np.sign(np.sin(2 * np.pi * 3170 * t)) * np.sign(np.sin(2 * np.pi * 4410 * t))
    return filt(noise(d) + 0.4 * ring, "highpass", 3500) * np.exp(-t / 0.8) * 0.5


def clank():
    """Industrial metal hit for off-grid accents."""
    d = 0.3
    t = t_(d)
    x = sum(np.sin(2 * np.pi * f * t) * np.exp(-t / tau) for f, tau in [(523, 0.12), (1187, 0.07), (1733, 0.05), (2911, 0.03)])
    return np.tanh(2 * (x + filt(noise(d), "bp", (2000, 8000)) * np.exp(-t / 0.01))) * 0.35


NOTE = {n: 440 * 2 ** ((i - 9) / 12) for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}


def hz(name, octave):
    return NOTE[name] * 2 ** (octave - 4)


# Am(add9) - Fmaj7 - Dm7 - E7: i - VI - iv - V in A harmonic minor (the G# leading tone is the noir colour)
CHORDS = [
    ("A", [("A", 3), ("C", 4), ("E", 4), ("B", 4)]),
    ("F", [("F", 3), ("A", 3), ("C", 4), ("E", 4)]),
    ("D", [("D", 3), ("F", 3), ("A", 3), ("C", 4)]),
    ("E", [("E", 3), ("G#", 3), ("B", 3), ("D", 4)]),
]
ROOT_OCT = {"A": 1, "F": 1, "D": 2, "E": 1}
# arp tones per chord (A harmonic minor), two octaves up
ARP = {
    "A": [("A", 4), ("C", 5), ("E", 5), ("B", 5)],
    "F": [("F", 4), ("A", 4), ("C", 5), ("E", 5)],
    "D": [("D", 4), ("F", 4), ("A", 4), ("C", 5)],
    "E": [("E", 4), ("G#", 4), ("B", 4), ("D", 5)],
}
# drop lead riff, per chord: (beat, note, octave, beats)
LEAD = {
    "A": [(0, "E", 5, 1.5), (1.5, "D", 5, 1.0), (2.5, "C", 5, 1.5)],
    "F": [(0, "C", 5, 1.5), (1.5, "B", 4, 1.0), (2.5, "A", 4, 1.5)],
    "D": [(0, "A", 4, 1.5), (1.5, "C", 5, 1.0), (2.5, "D", 5, 1.5)],
    "E": [(0, "B", 4, 1.0), (1, "G#", 4, 1.0), (2, "E", 4, 2.0)],
}


def pulse(freq, dur, duty=0.5, phase=0.0):
    ph = (phase + freq * t_(dur)) % 1.0
    return np.where(ph < duty, 1.0, -1.0)


def supersaw(freq, dur, voices=5, detune=0.008):
    """Darker pad voice: few detuned saws plus a slow-PWM sub square an octave down."""
    x = np.zeros(int(dur * SR))
    for v in range(voices):
        d = (v - (voices - 1) / 2) / ((voices - 1) / 2) * detune
        x += saw(freq * (1 + d), dur, phase=rng.random())
    t = t_(dur)
    duty = 0.5 + 0.35 * np.sin(2 * np.pi * 0.3 * t)
    sub = np.where(((freq / 2) * t) % 1.0 < duty, 1.0, -1.0)
    return x / voices + 0.35 * sub


_bass_cache = {}


def bass_note(freq, dur, accent, open_):
    """Reese-style 16th: two detuned saws + square, plucky filter envelope, driven."""
    key = (round(freq, 2), round(dur, 4), accent, open_)
    if key not in _bass_cache:
        t = t_(dur)
        x = saw(freq * 0.996, dur) + saw(freq * 1.004, dur, 0.37) + 0.6 * pulse(freq / 2, dur, 0.5)
        top = (2600 if open_ else 1500) * (1.4 if accent else 1.0)
        y = sweep_filter(x, lambda s: 180 + top * np.exp(-s / 0.045), block=64)
        y = np.tanh(2.2 * y) * np.clip(t / 0.002, 0, 1) * np.clip((dur - t) / 0.012, 0, 1)
        _bass_cache[key] = y * (1.0 if accent else 0.8)
    return _bass_cache[key]


_pluck_cache = {}


def pluck(freq, dur=0.2):
    """Narrow-pulse arp with a snappy filter: glassy, not sweet."""
    key = round(freq, 2)
    if key not in _pluck_cache:
        t = t_(dur)
        x = pulse(freq, dur, 0.22) * 0.6 + saw(freq * 1.005, dur) * 0.3
        y = sweep_filter(x, lambda s: 500 + 3200 * np.exp(-s / 0.035), block=128)
        _pluck_cache[key] = y * np.exp(-t / 0.08)
    return _pluck_cache[key]


def lead_note(freq, dur):
    """Detuned saw lead with delayed vibrato and grit."""
    t = t_(dur)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 5.5 * t) * np.clip((t - 0.15) / 0.2, 0, 1)
    ph = np.cumsum(freq * vib) / SR
    x = sum(2 * ((ph * (1 + d) + o) % 1.0) - 1 for d, o in [(-0.007, 0.1), (0, 0.5), (0.007, 0.8)]) / 3
    x = x + 0.4 * np.where((ph * 0.5) % 1.0 < 0.5, 1.0, -1.0)
    y = sweep_filter(x, lambda s: 900 + 2600 * np.exp(-s / 0.25), block=256)
    env = np.clip(t / 0.01, 0, 1) * np.clip((dur - t) / 0.06, 0, 1)
    return np.tanh(1.8 * y) * env


def drone(freq, dur):
    """Low detuned drone with a slow filter wobble, for the intro / breakdowns."""
    t = t_(dur)
    x = saw(freq * 0.997, dur) + saw(freq * 1.003, dur, 0.4) + 0.5 * np.sin(2 * np.pi * freq / 2 * t)
    y = sweep_filter(x, lambda s: 260 + 180 * np.sin(2 * np.pi * 0.25 * s), block=256)
    return y * np.clip(t / 0.3, 0, 1) * np.clip((dur - t) / 0.1, 0, 1)


def rain(dur):
    """City-at-night texture: soft filtered hiss with sparse digital crackle."""
    x = filt(noise(dur), "bp", (1500, 9000)) * 0.08
    n = int(dur * 30)
    for s in rng.integers(0, int(dur * SR) - 200, n):
        x[s:s + 60] += rng.standard_normal(60) * np.exp(-np.arange(60) / 10) * rng.uniform(0.1, 0.5)
    return x


def pingpong(x, delay, fb=0.45, taps=5, hp=400):
    """Ping-pong delay on a stereo bus (alternating channels, darkening each repeat)."""
    out = x.copy()
    d = int(delay * SR)
    src = filt(x.mean(axis=0), "highpass", hp)
    for k in range(1, taps + 1):
        src = filt(src, "lowpass", 5000 - 600 * k)
        ch = k % 2
        s = d * k
        if s >= x.shape[1]:
            break
        out[ch, s:] += src[: x.shape[1] - s] * fb ** k
    return out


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
    """Dark 'locked' confirm: inharmonic FM bell on A3 + E4 with a sub thump."""
    d = 1.4
    t = t_(d)
    x = 0
    for f, a in [(220.0, 0.6), (329.6, 0.45)]:
        mod = np.sin(2 * np.pi * f * 1.414 * t) * 3.0 * np.exp(-t / 0.25)
        x = x + a * np.sin(2 * np.pi * f * t + mod) * np.exp(-t / 0.5)
    thump = np.sin(2 * np.pi * (55 + 40 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.15)
    return (x + 0.6 * thump) * 0.4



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
    drums, bass, music, lead, fx, sfx = (Bus(n) for _ in range(6))
    K, C, HC, HO, SN, CR, CL = kick(), clap(), hat(), hat(True), snare(), crash(), clank()
    kicks = []
    cut_curve = []  # (start, end, f0, f1) for the pad/arp lowpass
    BASS_PAT = [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1]  # 1 = octave up
    S16 = BEAT / 4

    for s in ev["music"]:
        kind, t0, bars = s["kind"], s["start"], s["bars"]
        for b in range(bars):
            tb = t0 + b * BAR
            last = b == bars - 1
            bar_index = int(round(tb / BAR))
            root, chord = CHORDS[bar_index % 4]
            r = hz(root, ROOT_OCT[root])
            cut_tail = (kind in ("riser", "fill")) and last  # the one-beat hole before a drop
            # ---- drums ----
            if kind in ("groove", "drop", "verse"):
                # verse: a lighter groove for long explanatory stretches (softer backbeat and hats, darker reese)
                for k in range(4):
                    kicks.append(tb + k * BEAT)
                for k in (1, 3):
                    drums.add(tb + k * BEAT, C, {"drop": 0.6, "groove": 0.45, "verse": 0.3}[kind], 0.05)
                for k in range(16):
                    acc = k % 4 == 2
                    drums.add(tb + k * S16, HO if acc else HC, (0.3 if acc else 0.2) * {"drop": 1, "groove": 0.75, "verse": 0.55}[kind], -0.25 if k % 2 else 0.25)
                if kind == "drop" and bar_index % 2 == 1:
                    drums.add(tb + 3.75 * BEAT, CL, 0.5, 0.4)
            elif kind == "half":
                kicks += [tb, tb + 2.5 * BEAT]
                drums.add(tb + 2 * BEAT, C, 0.5)
                for k in range(8):
                    drums.add(tb + k * BEAT / 2, HC, 0.2, -0.3)
                drums.add(tb + 1.75 * BEAT, CL, 0.35, -0.4)
            elif kind == "build":
                kicks += [tb, tb + 2 * BEAT]
                for k in range(8):
                    drums.add(tb + k * BEAT / 2, SN, 0.15 + 0.3 * k / 8, 0.1)
            elif kind in ("riser", "fill"):
                nk = 2 if kind == "fill" else (3 if last else 4)
                for k in range(nk):
                    kicks.append(tb + k * BEAT)
                steps = 8 if (not last and kind == "riser") else 16
                for k in range(steps):
                    tt = tb + k * BAR / steps
                    if last and tt >= tb + BAR - BEAT / 2:
                        break
                    drums.add(tt, SN, 0.12 + 0.45 * ((b * BAR + k * BAR / steps) / (bars * BAR)), 0.1)
            elif kind == "intro":
                for k in range(8):
                    drums.add(tb + k * BEAT / 2, HC, 0.08, -0.3)
                if b == bars - 1:
                    drums.add(tb + 3.5 * BEAT, CL, 0.3, 0.3)
            elif kind in ("outro", "coda") and b == 0:
                kicks.append(tb)
                drums.add(tb, CR, 0.8)
            # coda: a long end-card tail that decays bar by bar (pads, drone, rain, a sparse arp)
            decay = (1 - b / bars) ** 1.3 if kind == "coda" else 1.0
            if kind == "drop" and b == 0:
                drums.add(tb, CR, 0.7)
            # ---- bass: sub everywhere, rolling reese 16ths when the groove is on ----
            if kind == "coda" and b > 1:
                pass
            elif kind != "outro":
                sub = np.sin(2 * np.pi * r * t_(BAR)) * np.clip(t_(BAR) / 0.01, 0, 1) * np.clip((BAR - t_(BAR)) / 0.02, 0, 1)
                g = {"intro": 0.3, "break": 0.45, "half": 0.45, "build": 0.45, "coda": 0.4}.get(kind, 0.5) * decay
                if not cut_tail:
                    bass.add(tb, sub, g)
            if kind in ("groove", "drop", "verse") or (kind == "riser" and not last):
                for k in range(16):
                    f = r * (4 if BASS_PAT[k] else 2)
                    x = bass_note(f, S16 * 0.92, k % 4 == 0, kind == "drop")
                    bass.add(tb + k * S16, x, {"drop": 0.34, "verse": 0.2}.get(kind, 0.28))
            if kind in ("intro", "half", "build", "break", "coda"):
                bass.add(tb, drone(r * 2, BAR + 0.05), {"intro": 0.35, "break": 0.3}.get(kind, 0.3) * decay)
            if kind in ("intro", "break", "half", "coda"):
                fx.add(tb, rain(BAR), 0.6 * decay)
            # ---- pads ----
            if kind != "outro" or b == 0:
                pad_d = BAR * (2.5 if kind == "outro" else 1.0) + 0.03
                x = sum(supersaw(hz(nm, o), pad_d) for nm, o in chord) / 3
                fade = np.clip(t_(pad_d) / 0.04, 0, 1) * np.clip((pad_d - t_(pad_d)) / 0.03, 0, 1)
                if kind == "outro":
                    fade *= np.exp(-t_(pad_d) / 1.6)
                g = {"intro": 0.45, "break": 0.5, "drop": 0.42, "outro": 0.55, "coda": 0.55}.get(kind, 0.38) * decay
                if kind == "coda" and b == bars - 1:
                    fade *= np.exp(-t_(pad_d) / 1.2)
                if cut_tail:
                    x = x[: int((BAR - BEAT / 2) * SR)]
                    fade = fade[: len(x)]
                music.add(tb, x * fade, g)
            # ---- arp: 16ths over harmonic-minor chord tones ----
            if kind in ("drop", "groove", "verse", "break", "riser", "half") or (kind == "coda" and b < bars - 1):
                tones = [hz(nm, o) for nm, o in ARP[root]]
                pattern = [0, 2, 1, 3, 2, 0, 3, 1, 0, 2, 1, 3, 2, 3, 1, 2]
                gain = {"drop": 0.2, "groove": 0.13, "verse": 0.11, "break": 0.15, "riser": 0.12, "half": 0.1, "coda": 0.11}[kind] * decay
                for k in range(16):
                    tt = tb + k * S16
                    if cut_tail and tt >= tb + BAR - BEAT / 2:
                        break
                    if kind in ("half", "coda") and k % 2:
                        continue
                    music.add(tt, pluck(tones[pattern[k]]), gain, 0.3 if k % 2 else -0.3)
            # ---- drop lead riff ----
            if kind == "drop":
                for beat, nm, o, ln in LEAD[root]:
                    lead.add(tb + beat * BEAT, lead_note(hz(nm, o), ln * BEAT * 0.95), 0.26, 0.0)
        # section-level fx
        if kind in ("riser", "fill"):
            d = s["end"] - s["start"] - BEAT / 2
            fx.add(s["start"], riser(d), 0.55)
            cut_curve.append((s["start"], s["end"], 700, 6000))
        elif kind == "build":
            fx.add(s["start"], riser(BAR) * 0.6, 0.35)
            cut_curve.append((s["start"], s["end"], 500, 1800))
        else:
            f = {"intro": 380, "half": 700, "groove": 1400, "verse": 1000, "drop": 4200, "break": 900, "outro": 2200, "coda": 1800}[kind]
            f1 = 350 if kind in ("outro", "coda") else (1000 if kind == "intro" else f)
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
        sc[s:e] = np.minimum(sc[s:e], 1 - 0.7 * np.exp(-(tt[s:e] - k) / 0.09))
    music.x *= sc
    bass.x *= sc
    lead.x *= 0.5 + 0.5 * sc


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

    music.x = pingpong(music.x, BEAT * 0.75, 0.4)
    music.x = reverb(music.x, 2.6, 0.28)
    lead.x = reverb(pingpong(lead.x, BEAT * 0.75, 0.35), 2.4, 0.3)
    fx.x = reverb(fx.x, 2.6, 0.3)
    drums_r = reverb(drums.x, 1.2, 0.1)
    sfx_r = reverb(sfx.x, 0.6, 0.12)
    mix = drums_r * 0.9 + bass.x * 0.85 + music.x * 0.5 + lead.x * 0.55 + fx.x * 0.8 + sfx_r * 1.0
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
