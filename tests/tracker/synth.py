"""Synthetic drum audio with known truth, for the tracker's L2 tests (docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.2).

Each scenario renders 16 kHz mono PCM at the corpus's device level and returns the truth: kick, snare and
hat times, the beat, and section boundaries. Same scenario and seed = byte-identical audio.

    pcm, truth = scenario("A1")
    pcm.tofile(path)            # int16 little-endian, what the harness reads
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SR = 16000
DEVICE_LEVEL_DB = -50.0      # run_tracker_eval.DEVICE_LEVEL_DB
MIX_RMS_DBFS = -10.0         # loud mastered EDM, before the device level

# 16-step patterns per bar: K kick, S snare, H hat
FOUR_FLOOR = {"K": [0, 4, 8, 12], "S": [], "H": [2, 6, 10, 14]}
FOUR_FLOOR_CLAP = {"K": [0, 4, 8, 12], "S": [4, 12], "H": [2, 6, 10, 14]}
BREAKBEAT = {"K": [0, 6, 10], "S": [4, 12], "H": [0, 2, 4, 6, 8, 10, 12, 14]}
HALF_TIME = {"K": [0], "S": [8], "H": [0, 2, 4, 6, 8, 10, 12, 14]}
FILL = {"K": [0], "S": [4, 6, 8, 10, 11, 12, 13, 14, 15], "H": []}
HATS_ONLY = {"K": [], "S": [], "H": [0, 2, 4, 6, 8, 10, 12, 14]}


@dataclass
class Truth:
    beat_s: float
    kicks: list[float] = field(default_factory=list)
    snares: list[float] = field(default_factory=list)
    hats: list[float] = field(default_factory=list)
    sections: list[float] = field(default_factory=list)   # times where the pattern or tempo changes
    duration: float = 0.0
    others: dict[str, list[float]] = field(default_factory=dict)   # the kit's other classes (kit_track)


def kick(rng: np.random.Generator) -> np.ndarray:
    n = int(0.30 * SR)
    t = np.arange(n) / SR
    f = 50.0 + 70.0 * np.exp(-t / 0.03)                     # 120 Hz -> 50 Hz pitch drop
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.08)
    click = rng.normal(0, 1, n) * np.exp(-t / 0.002) * 0.3
    return body + click


def snare(rng: np.random.Generator) -> np.ndarray:
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    noise = rng.normal(0, 1, n)
    noise = np.diff(noise, prepend=0.0)                      # tilt up: a bright noise burst
    return 0.6 * noise * np.exp(-t / 0.06) + 0.5 * np.sin(2 * np.pi * 185 * t) * np.exp(-t / 0.04)


def hat(rng: np.random.Generator) -> np.ndarray:
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    noise = np.diff(np.diff(rng.normal(0, 1, n), prepend=0.0), prepend=0.0)  # high-passed
    return 0.25 * noise * np.exp(-t / 0.015)


def band_noise(rng: np.random.Generator, n: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    """White noise band-passed to lo_hz..hi_hz (an FFT mask), unit RMS."""
    w = np.fft.rfft(rng.normal(0, 1, n))
    f = np.fft.rfftfreq(n, 1 / SR)
    w[(f < lo_hz) | (f > hi_hz)] = 0
    y = np.fft.irfft(w, n)
    return y / np.sqrt(np.mean(y ** 2))


# The snare-role kit of SNARE_DETECTION_RESEARCH_2026_12.md section 5 (stage B, L2). Each is a stand-in with the
# property the research names, not a model of a real drum machine.


def snare_bp(rng: np.random.Generator) -> np.ndarray:
    """Snare: wire noise band-passed 1-5 kHz plus the shell's (0,1) modes near 180 and 330 Hz (Sound On Sound,
    Synth Secrets 36), the body decaying faster than the noise."""
    n = int(0.25 * SR)
    t = np.arange(n) / SR
    noise = band_noise(rng, n, 1000.0, 5000.0) * np.exp(-t / 0.06)
    body = np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.04) + 0.6 * np.sin(2 * np.pi * 330 * t) * np.exp(-t / 0.03)
    return 0.35 * noise + 0.5 * body


def tom(rng: np.random.Generator) -> np.ndarray:
    """Tom: a decaying tone with a small pitch drop, no noise."""
    n = int(0.35 * SR)
    t = np.arange(n) / SR
    f = 110.0 + 30.0 * np.exp(-t / 0.05)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.15)


def clap(rng: np.random.Generator) -> np.ndarray:
    """Clap: three short band-passed (0.8-3 kHz) noise bursts 10 ms apart, then a decaying tail (the TR-808's
    repeating envelope plus "reverberation"; the spacing is a stand-in), no body."""
    n = int(0.20 * SR)
    t = np.arange(n) / SR
    env = sum(np.where(t >= d, np.exp(-(t - d) / 0.004), 0.0) for d in (0.0, 0.010, 0.020))
    env = env + 0.5 * np.where(t >= 0.030, np.exp(-(t - 0.030) / 0.05), 0.0)
    return 0.4 * band_noise(rng, n, 800.0, 3000.0) * env


def bass_note(rng: np.random.Generator) -> np.ndarray:
    """Bass note: 55 Hz with harmonics up to about 1 kHz, a 10 ms attack, a slow decay; no noise."""
    n = int(0.40 * SR)
    t = np.arange(n) / SR
    tone = sum(np.sin(2 * np.pi * 55 * k * t) / k for k in range(1, 19))
    return 0.6 * tone * np.minimum(1.0, t / 0.010) * np.exp(-t / 0.25)


KIT_CLASSES = {"B": "snare", "C": "clap", "CS": "clap+snare", "H": "hat", "T": "tom", "N": "bass"}
# Two bars of 16 steps: every class on its own step, a kick on each downbeat, hats between.
KIT_BARS = [{"K": [0], "H": [2, 6, 14], "B": [4], "T": [8], "CS": [12], "N": [10]},
            {"K": [0], "H": [2, 6, 14], "C": [4], "N": [8], "B": [12], "T": [10]}]


class Track:
    def __init__(self, seconds: float, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(int(seconds * SR) + SR)
        self.truth = Truth(beat_s=0.0, duration=seconds)
        self.sounds = {"K": kick(self.rng), "S": snare(self.rng), "H": hat(self.rng)}

    def hit(self, cls: str, t: float, gain: float = 1.0) -> None:
        i = int(round(t * SR))
        s = self.sounds[cls] * gain
        j = min(len(self.x), i + len(s))
        if i < 0 or t >= self.truth.duration:      # the truth lists only what the rendered audio holds
            return
        self.x[i:j] += s[: j - i]
        lists = {"K": self.truth.kicks, "S": self.truth.snares, "H": self.truth.hats}
        (lists[cls] if cls in lists else self.truth.others.setdefault(cls, [])).append(round(i / SR, 6))

    def bars(self, pattern: dict, bpm: float, start: float, n_bars: int, *, kick_shift: float = 0.0,
             drop: float = 0.0, swing: float = 0.5) -> float:
        """Render n_bars of a 16-step pattern from `start`; returns the end time."""
        beat = 60.0 / bpm
        if not self.truth.beat_s:
            self.truth.beat_s = beat
        step = beat / 4
        for b in range(n_bars):
            t0 = start + b * 4 * beat
            for cls, steps in pattern.items():
                for s in steps:
                    t = t0 + s * step
                    if s % 2 == 1:                       # swing the off-16ths
                        t += (swing - 0.5) * 2 * step
                    if cls == "K":
                        if drop and self.rng.random() < drop:
                            continue
                        t += kick_shift
                    self.hit(cls, t)
        return start + n_bars * 4 * beat

    def section(self, t: float) -> None:
        self.truth.sections.append(round(t, 6))

    def render(self, level_db: float = DEVICE_LEVEL_DB) -> np.ndarray:
        """int16 PCM: the mix at MIX_RMS_DBFS, then level_db (the device level by default)."""
        x = self.x[: int(self.truth.duration * SR)]
        rms = float(np.sqrt(np.mean(x ** 2))) if np.any(x) else 0.0
        if rms > 0:
            x = x / rms * 10 ** (MIX_RMS_DBFS / 20)
        else:                                            # silence or noise-only scenarios scale themselves
            pass
        pcm = x * 32768.0 * 10 ** (level_db / 20)
        return np.clip(np.round(pcm), -32768, 32767).astype("<i2")


def kit_track(seconds: float = 40.0, bpm: float = 120.0, seed: int = 0) -> Track:
    """The snare-role kit (KIT_BARS, alternating) at bpm. Hats go to truth.hats, kicks to truth.kicks, the rest to
    truth.others by KIT_BARS key (B snare, C clap, CS clap+snare, T tom, N bass). The kit's sounds come from their own
    generator, so the A scenarios' audio is unchanged."""
    tr = Track(seconds, seed)
    rng = np.random.default_rng([seed, 7])
    sn = snare_bp(rng)
    tr.sounds.update({"B": sn, "T": tom(rng), "C": clap(rng), "N": bass_note(rng)})
    c = tr.sounds["C"]
    tr.sounds["CS"] = np.pad(c, (0, max(0, len(sn) - len(c)))) + np.pad(sn, (0, max(0, len(c) - len(sn))))
    t, b = 0.0, 0
    while t < seconds:
        t = tr.bars(KIT_BARS[b % 2], bpm, t, 1)
        b += 1
    return tr


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(w))
    w[1:] /= np.sqrt(f[1:])
    w[0] = 0
    y = np.fft.irfft(w, n)
    return y / np.sqrt(np.mean(y ** 2))


def scenario(name: str, seed: int = 0) -> tuple[np.ndarray, Truth]:
    """A1..A10 of the plan's section 3.2, and "steady:<bpm>" (A1's pattern at any tempo, 60 s)."""
    if name.startswith("steady:"):
        bpm = float(name.split(":", 1)[1])
        tr = Track(60, seed)
        tr.bars(FOUR_FLOOR, bpm, 0.0, int(60 / (4 * 60 / bpm)) + 1)
        return tr.render(), tr.truth
    if name == "A1":
        tr = Track(60, seed)
        tr.bars(FOUR_FLOOR, 128, 0.0, 32)
    elif name == "A2":
        tr = Track(60, seed)
        end = tr.bars(FOUR_FLOOR, 128, 0.0, 16)          # 30 s at 128 BPM
        tr.section(end)
        tr.bars(FOUR_FLOOR, 132, end, 17)
    elif name == "A3":
        tr = Track(70, seed)
        end = tr.bars(FOUR_FLOOR, 128, 0.0, 16)          # 30 s
        back = end + 8 * 4 * 60 / 128                    # 8 bars (15 s) of breakdown: no drums
        tr.section(end)
        tr.section(back)
        tr.bars(FOUR_FLOOR, 128, back, 12)
    elif name == "A4":
        tr = Track(60, seed)
        end = tr.bars(FOUR_FLOOR, 128, 0.0, 16)
        tr.section(end)
        tr.bars(BREAKBEAT, 128, end, 16)
    elif name == "A5":
        tr = Track(60, seed)
        t, b = 0.0, 0
        while t < 60:
            t = tr.bars(FILL if b % 8 == 7 else BREAKBEAT, 174, t, 1)
            b += 1
    elif name == "A6":
        tr = Track(60, seed)
        tr.bars(HALF_TIME, 140, 0.0, 35)
    elif name == "A7":
        tr = Track(60, seed)
        end = tr.bars(FOUR_FLOOR, 128, 0.0, 12)
        tr.section(end)
        end2 = tr.bars(FOUR_FLOOR, 128, end, 16, kick_shift=0.040)
        tr.section(end2)
        tr.bars(FOUR_FLOOR, 128, end2, 4)
    elif name == "A8":
        tr = Track(60, seed)
        tr.bars(HATS_ONLY, 128, 0.0, 32)
    elif name == "A9":
        tr = Track(60, seed)
        n = int(60 * SR)
        tr.x[:n] = pink(n, tr.rng) * 10 ** (MIX_RMS_DBFS / 20)
        tr.truth.beat_s = 0.0
        x = tr.x[:n] * 32768.0 * 10 ** (DEVICE_LEVEL_DB / 20)
        return np.clip(np.round(x), -32768, 32767).astype("<i2"), tr.truth
    elif name == "A10":
        tr = Track(60, seed)
        tr.bars(FOUR_FLOOR, 128, 0.0, 32, drop=0.2)
    else:
        raise ValueError(f"unknown scenario {name}")
    return tr.render(), tr.truth
