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
# A11: a pattern that repeats every 2 bars, not every bar (the second bar moves a kick and adds a snare pickup).
TWO_BAR = [{"K": [0, 8, 10], "S": [4, 12], "H": [2, 6, 10, 14]},
           {"K": [0, 3, 8], "S": [4, 12, 14], "H": [2, 6, 10, 14]}]
# A13: sparse breakbeat kicks alone. The kick train's autocorrelation has no peak at the beat (4 steps): per bar its
# intervals are 6, 4 and 6 steps (and 10, 12 across), so in the tempo range it peaks at 6 or 10 steps, 1.5x and 2.5x
# the beat. Material a period decision reading the kicks got wrong and held (D1: dnb-energetic, dubstep) until the
# exact ACF peak lag (2026-12-07) let the syncopation-derived bar from the 1.5-beat peak land on the bar.
SPARSE_BREAK = {"K": [0, 6, 10], "S": [], "H": []}
# A13h (plan 4.16, the hi-hat grid): A13 with closed hats on every 16th, the regular fast pulse the tatum reads while the
# kicks alone mislead the period decision.
SPARSE_BREAK_HATS = {"K": [0, 6, 10], "S": [], "H": list(range(16))}
# A17 (plan 4.26, the pattern lock's win case): A13's sparse breakbeat at 128 BPM with a backbeat, and a bass line
# doubling its accents (one note on every kick and snare step, plus one on 14), one pitch per bar from BASS_LINE_HZ in
# turn. A predictor locked to the bass predicts every anchor and one extra a bar; one locked to the kicks alone
# predicts 3 of 5: the bass wins on the pattern lock (F 10/11 against 6/8) and loses on T3 (6/9 against 1).
BACKBEAT_BREAK = {"K": [0, 6, 10], "S": [4, 12], "H": []}
ACCENT_BASS_STEPS = [0, 4, 6, 10, 12, 14]
# A12: a moving bass line under A1's kicks: notes on these steps, one pitch per bar from BASS_LINE_HZ in turn. Step 0
# sounds with the kick; the rest fall between kicks (the bass events the un-biased kick picker can't tell from kicks:
# reggaeton, amapiano, dnb-liquid in phase 2).
BASS_STEPS = [0, 3, 6, 10, 13]
BASS_LINE_HZ = [55.0, 65.4, 73.4, 49.0]
# A12p (plan 4.15, M3): A12 plus a sustained pad, with the pad and the bass ducked under each kick by a kick-keyed gain
# envelope (sidechain compression). No published depth or time constants exist for EDM pumping (Broevig-Hanssen 2020
# describes it qualitatively; research 2.4), so these are set here and listed in the truth (Truth.sidechain): the gain
# falls DEPTH_DB over ATTACK_S from each kick, holds HOLD_S, and returns to 0 dB linearly in dB over RELEASE_S.
PAD_HZ = [440.0, 554.37, 659.26]       # an A major triad, above the kick's and the bass's fundamentals
PAD_AMP = 0.2                          # each partial's amplitude (a kick peaks near 1)
SIDECHAIN = {"depth_db": 6.0, "attack_s": 0.005, "hold_s": 0.060, "release_s": 0.150}
# A15, A15c, A16 (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md 3.1-3.2, plan 4.25): an 808-style kick, a sine with no
# click. From Deruty 2025 (arXiv:2502.07524): the median fundamental is about 49.5 Hz (G1), the median initial
# frequency sweep is about one half-tone, and "long" 808s are a single decaying low sine. Set here (Deruty gives no
# values): the sweep's 20 ms time constant, a 0.5 s decay, bass_note's 10 ms attack (no click), and a choke at the next
# beat (an 808 voice is monophonic: a new hit cuts the last), a 10 ms fade from 0.44 s.
K808_HZ = 49.5
K808_SWEEP = 2.0 ** (1 / 12)
K808_SWEEP_S = 0.020
K808_DECAY_S = 0.5
K808_ATTACK_S = 0.010
K808_CHOKE_S = (0.44, 0.45)
# A15's sparse bass line: two notes a bar, between the kicks (one pitch per bar from BASS_LINE_HZ in turn)
SPARSE_BASS_STEPS = [3, 11]
A16_SPLIT_BARS = 21          # A16: 21 bars (39.4 s) of A15, then 16 bars of A12h


@dataclass
class Truth:
    beat_s: float
    kicks: list[float] = field(default_factory=list)
    snares: list[float] = field(default_factory=list)
    hats: list[float] = field(default_factory=list)
    sections: list[float] = field(default_factory=list)   # times where the pattern or tempo changes
    duration: float = 0.0
    others: dict[str, list[float]] = field(default_factory=dict)   # the kit's other classes (kit_track)
    sidechain: dict[str, float] = field(default_factory=dict)      # A12p's ducking envelope (SIDECHAIN), else empty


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


def hat_hi(rng: np.random.Generator) -> np.ndarray:
    """A closed hat in its own band: 6-8 kHz noise with the hat's 15 ms decay (A12h, plan 4.25). synth.hat is
    differenced white noise, only about 18 dB down at 875 Hz, so on A12's otherwise empty upper bands it reads as a
    broadband percussive sound; real closed hats sit above about 5 kHz."""
    n = int(0.08 * SR)
    t = np.arange(n) / SR
    return 0.6 * band_noise(rng, n, 6000.0, 8000.0) * np.exp(-t / 0.015)


def bass_note(rng: np.random.Generator, f0: float = 55.0) -> np.ndarray:
    """Bass note: f0 (55 Hz) with harmonics up to about 1 kHz, a 10 ms attack, a slow decay; no noise."""
    n = int(0.40 * SR)
    t = np.arange(n) / SR
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, int(1000 / f0) + 1))
    return 0.6 * tone * np.minimum(1.0, t / 0.010) * np.exp(-t / 0.25)


def kick_808(rng: np.random.Generator, click: bool = False) -> np.ndarray:
    """An 808-style kick (K808_*): 49.5 Hz after a half-tone sweep, a 10 ms ramp, a 0.5 s decay, choked at 0.45 s; no
    energy above the kick band but the onset's own. click: the synthetic kick's click layered on (a layered 808)."""
    n = int(K808_CHOKE_S[1] * SR)
    t = np.arange(n) / SR
    f = K808_HZ * (1.0 + (K808_SWEEP - 1.0) * np.exp(-t / K808_SWEEP_S))
    env = np.minimum(1.0, t / K808_ATTACK_S) * np.exp(-t / K808_DECAY_S)
    env *= np.clip((K808_CHOKE_S[1] - t) / (K808_CHOKE_S[1] - K808_CHOKE_S[0]), 0.0, 1.0)
    x = 0.9 * np.sin(2 * np.pi * np.cumsum(f) / SR) * env
    if click:
        x = x + rng.normal(0, 1, n) * np.exp(-t / 0.002) * 0.3
    return x


KIT_CLASSES = {"B": "snare", "C": "clap", "CS": "clap+snare", "H": "hat", "T": "tom", "N": "bass"}
# Two bars of 16 steps: every class on its own step, a kick on each downbeat, hats between.
KIT_BARS = [{"K": [0], "H": [2, 6, 14], "B": [4], "T": [8], "CS": [12], "N": [10]},
            {"K": [0], "H": [2, 6, 14], "C": [4], "N": [8], "B": [12], "T": [10]}]


class Track:
    """solo: render only these classes' sounds (the truth still lists every hit), for checking each class's listed
    times against the audio (test_synth.py)."""

    def __init__(self, seconds: float, seed: int = 0, solo: str | None = None):
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros(int(seconds * SR) + SR)
        self.truth = Truth(beat_s=0.0, duration=seconds)
        self.solo = solo
        self.duck: np.ndarray | None = None      # a per-sample gain the ducked classes are multiplied by (A12p)
        self.ducked: set[str] = set()
        self.sounds = {"K": kick(self.rng), "S": snare(self.rng), "H": hat(self.rng)}
        # The plan's snare (3.2): band-passed noise with a body tone (snare_bp, the kit's), from its own generator so
        # self.rng's draws, and with them every scenario's other audio and A10's dropped kicks, stay as they were. The
        # differenced-noise snare() above is still drawn for that reason; it is not rendered.
        self.sounds["S"] = snare_bp(np.random.default_rng([seed, 11]))

    def hit(self, cls: str, t: float, gain: float = 1.0) -> None:
        i = int(round(t * SR))
        s = self.sounds[cls] * gain
        j = min(len(self.x), i + len(s))
        if i < 0 or t >= self.truth.duration:      # the truth lists only what the rendered audio holds
            return
        if self.solo is None or cls in self.solo.split(","):
            if self.duck is not None and cls in self.ducked:
                s = s[: j - i] * self.duck[i:j]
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


_Track = Track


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


# D.8's two lone-clap kits (SNARE_DETECTION_RESEARCH_2026_12.md 9, for D.1's role verdict; built 2026-12-07): a lone
# clap (no snare layered, no kick under it) on the backbeat of every bar, as in breakbeat, against the same claps at
# random 16ths. Breakbeat kicks (1 and the "and" of 2) and hats between. Where a clap sits is the role question, which
# the score can't see (it reads sound) and the memory's verdict reports; no position is a rule here.
CLAP_SLOT_BAR = {"K": [0, 6], "H": [2, 10, 14], "C": [4, 12]}
CLAP_FREE_STEPS = [s for s in range(16) if s not in (0, 6)]    # a random clap never lands on a kick


def clap_kit_track(kind: str, seconds: float = 40.0, bpm: float = 120.0, seed: int = 0) -> Track:
    """kind "slot": CLAP_SLOT_BAR every bar; "random": the same kicks and hats with as many claps per bar (2) at random
    16ths off the kicks, drawn per bar from the seed. The claps go to truth.others["C"]; the sounds are the kit's."""
    if kind not in ("slot", "random"):
        raise ValueError(f"unknown clap kit {kind!r}")
    tr = Track(seconds, seed)
    rng = np.random.default_rng([seed, 7])
    snare_bp(rng)                                    # the kit's draw order: its clap is the kit's clap
    tom(rng)
    tr.sounds["C"] = clap(rng)
    steps = np.random.default_rng([seed, 23])
    t = 0.0
    while t < seconds:
        bar = dict(CLAP_SLOT_BAR)
        if kind == "random":
            bar["C"] = sorted(steps.choice(CLAP_FREE_STEPS, size=2, replace=False).tolist())
        t = tr.bars(bar, bpm, t, 1)
    return tr


def sidechain_gain(n: int, kicks: list[float], depth_db: float, attack_s: float, hold_s: float,
                   release_s: float) -> np.ndarray:
    """A kick-keyed ducking gain per sample (linear): 0 dB, then from each kick a fall of depth_db over attack_s, a hold
    of hold_s and a linear-in-dB return over release_s. Where two kicks' envelopes overlap the deeper one wins. With
    depth_db 0 every sample is exactly 1.0, so ducked audio is bit-identical to unducked."""
    t = np.arange(n) / SR
    db = np.zeros(n)
    for k in kicks:
        i0, i1 = int(round(k * SR)), min(n, int(round((k + attack_s + hold_s + release_s) * SR)) + 1)
        if i0 >= n:
            continue
        u = t[i0:i1] - t[i0]
        env = np.where(u < attack_s, -depth_db * u / attack_s,
                       np.where(u < attack_s + hold_s, -depth_db,
                                -depth_db * np.clip(1.0 - (u - attack_s - hold_s) / release_s, 0.0, 1.0)))
        db[i0:i1] = np.minimum(db[i0:i1], env)
    return 10.0 ** (db / 20.0)


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    w = np.fft.rfft(rng.normal(0, 1, n))
    f = np.arange(len(w))
    w[1:] /= np.sqrt(f[1:])
    w[0] = 0
    y = np.fft.irfft(w, n)
    return y / np.sqrt(np.mean(y ** 2))


def moving_bass(tr: Track, seed: int, pad: bool = False, sidechain: dict | None = None,
                hats_hi: bool = False) -> Track:
    """A12 (pad False, no sidechain): A1's kicks and hats with a moving bass line (BASS_STEPS, BASS_LINE_HZ). A12p: the
    same plus a sustained pad (PAD_HZ, solo key "P"), the pad and the bass multiplied by sidechain_gain keyed on the
    kicks. The kicks and hats are never ducked. With sidechain depth 0 and no pad it is A12, bit for bit: the gain is
    exactly 1.0 and the bass is added in the same order. A12h (hats_hi): A12 with its hats band-limited to 6-8 kHz
    (hat_hi, from its own generator, so every other draw is A12's)."""
    if hats_hi:
        tr.sounds["H"] = hat_hi(np.random.default_rng([seed, 13]))
    rng = np.random.default_rng([seed, 12])
    tr.sounds.update({f"N{i}": bass_note(rng, f) for i, f in enumerate(BASS_LINE_HZ)})
    step = 60 / 128 / 4
    tr.bars(FOUR_FLOOR, 128, 0.0, 32)
    if sidechain is not None:   # keyed on the kicks as rendered (truth.kicks: their sample-rounded times)
        tr.duck = sidechain_gain(len(tr.x), tr.truth.kicks, **sidechain)
        tr.ducked = {f"N{i}" for i in range(len(BASS_LINE_HZ))} | {"P"}
        tr.truth.sidechain = dict(sidechain)
    for b in range(32):
        for st in BASS_STEPS:
            tr.hit(f"N{b % len(BASS_LINE_HZ)}", b * 16 * step + st * step)
    bass = sorted(x for k in list(tr.truth.others) if k.startswith("N") for x in tr.truth.others.pop(k))
    tr.truth.others["bass"] = bass
    if pad and (tr.solo is None or "P" in tr.solo.split(",")):
        n = int(tr.truth.duration * SR)
        t = np.arange(n) / SR
        p = PAD_AMP * sum(np.sin(2 * np.pi * f * t) for f in PAD_HZ)
        tr.x[:n] += p * (tr.duck[:n] if tr.duck is not None else 1.0)
    return tr


def bass_808(tr: Track, seed: int, bars: range, click_every: int = 0) -> None:
    """A15's material over the given bars at 128 BPM: 808 kicks on the four beats (solo key "E"; with click_every k,
    the first kick of every k-th bar is a layered one, key "EC") and the sparse bass line (SPARSE_BASS_STEPS, keys
    N0..N3). The kicks go to truth.kicks, the bass to truth.others["bass"] (merged by
    _finish_808)."""
    rng = np.random.default_rng([seed, 15])
    tr.sounds["E"] = kick_808(rng)
    tr.sounds["EC"] = kick_808(rng, click=True)
    brng = np.random.default_rng([seed, 12])
    for i, f in enumerate(BASS_LINE_HZ):
        tr.sounds.setdefault(f"N{i}", bass_note(brng, f))
    step = 60 / 128 / 4
    for b in bars:
        for st in FOUR_FLOOR["K"]:
            key = "EC" if click_every and st == 0 and b % click_every == 0 else "E"
            tr.hit(key, b * 16 * step + st * step)
        for st in SPARSE_BASS_STEPS:
            tr.hit(f"N{b % len(BASS_LINE_HZ)}", b * 16 * step + st * step)
    if not tr.truth.beat_s:
        tr.truth.beat_s = 60 / 128


def _finish_808(tr: Track) -> None:
    """The 808s join truth.kicks, the bass notes truth.others["bass"], both sorted."""
    ks = [x for k in ("E", "EC") for x in tr.truth.others.pop(k, [])]
    tr.truth.kicks = sorted(tr.truth.kicks + ks)
    bass = sorted(x for k in list(tr.truth.others) if k.startswith("N") for x in tr.truth.others.pop(k))
    tr.truth.others["bass"] = sorted(tr.truth.others.get("bass", []) + bass)


ROOM_RMS = 0.05   # the room's pink noise under a mix whose kick peaks near 1


def room(tr: Track, seed: int = 0) -> Track:
    """A scene the hit score (SnareScore::pHit, fitted on real tracks) can read: the kick with a noise layer on it (0.5-
    7.9 kHz), over quiet pink noise. The score normalises each feature over the track's own candidates, so identical bare
    hits in digital silence all score near 0 (A1's kicks 0.0001, its hats 0.002): the pattern lock then predicts the
    hats and never locks. Here a kick scores about 0.7. For the tests of what reads the pattern. Its own generator, so
    every other sound stays as it was. Call before the hits are placed."""
    rng = np.random.default_rng([seed, 19])
    k = kick(rng)
    tr.sounds["K"] = k + 0.35 * band_noise(rng, len(k), 500.0, 7900.0) * np.exp(-np.arange(len(k)) / SR / 0.05)
    tr.x += ROOM_RMS * pink(len(tr.x), rng)
    return tr


def ghost_hats(seconds: float = 60.0) -> Track:
    """A1 in a room (room) plus off-pattern ghost hats: two per bar on odd 16ths (A1's hats are on the off-beat 8ths), at
    levels spread over 30 dB. On A1 itself the bias changes nothing: every onset is far from the picker's threshold, so
    the bias's at most 1.3x delta can't move it. Graded ghosts put some onsets inside that band, off the pattern, where
    the bias is meant to act."""
    tr = room(Track(seconds, seed=0))
    tr.bars(FOUR_FLOOR, 128, 0.0, 32)
    rng = np.random.default_rng(5)
    step = 60 / 128 / 4
    for b in range(32):
        for s in rng.choice([1, 3, 5, 7, 9, 11, 13, 15], 2, replace=False):
            tr.hit("H", b * 16 * step + s * step, float(10 ** rng.uniform(-1.5, 0.0)))
    return tr


def scenario(name: str, seed: int = 0, solo: str | None = None) -> tuple[np.ndarray, Truth]:
    """A1..A17, A2d, A12p, A12h, A13h and A15c of the plan's sections 3.2, 4.15, 4.25, 4.26 and 11, and "steady:<bpm>" (A1's pattern at any tempo, 60 s). solo: render only
    these classes (comma-separated Track keys, e.g. "S" or "H,N"); the truth is the full scenario's. "<name>+room": the scenario in
    a room (room)."""
    name, _, layer = name.partition("+")
    if layer not in ("", "room"):
        raise ValueError(f"unknown layer {layer}")

    def Track(seconds, seed_):  # noqa: N802 (the scenarios below read as before)
        t = _Track(seconds, seed_, solo)
        return room(t, seed_) if layer else t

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
    elif name == "A2d":
        tr = Track(60, seed)
        end = tr.bars(FOUR_FLOOR, 128, 0.0, 16)          # 30 s at 128 BPM
        tr.section(end)
        tr.bars(FOUR_FLOOR, 60, end, 7)                  # then 60 BPM: a step down by more than half (plan 11)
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
        noise = pink(n, tr.rng) * 10 ** (MIX_RMS_DBFS / 20)
        if tr.solo is None or "NOISE" in tr.solo.split(","):   # the noise's solo key: NOISE
            tr.x[:n] = noise
        tr.truth.beat_s = 0.0
        x = tr.x[:n] * 32768.0 * 10 ** (DEVICE_LEVEL_DB / 20)
        return np.clip(np.round(x), -32768, 32767).astype("<i2"), tr.truth
    elif name == "A10":
        tr = Track(60, seed)
        tr.bars(FOUR_FLOOR, 128, 0.0, 32, drop=0.2)
    elif name == "A11":
        tr = Track(60, seed)
        t, b = 0.0, 0
        while t < 60:
            t = tr.bars(TWO_BAR[b % 2], 124, t, 1)
            b += 1
    elif name == "A12":
        tr = moving_bass(Track(60, seed), seed)
    elif name == "A12h":
        tr = moving_bass(Track(60, seed), seed, hats_hi=True)
    elif name == "A12p":
        tr = moving_bass(Track(60, seed), seed, pad=True, sidechain=SIDECHAIN)
    elif name == "A13":
        tr = Track(60, seed)
        tr.bars(SPARSE_BREAK, 172, 0.0, 44)
    elif name == "A17":
        tr = Track(60, seed)
        tr.bars(BACKBEAT_BREAK, 128, 0.0, 32)
        rng = np.random.default_rng([seed, 17])          # its own generator: the drums' draws stay A13's
        tr.sounds.update({f"N{i}": bass_note(rng, f) for i, f in enumerate(BASS_LINE_HZ)})
        step = 60 / 128 / 4
        for b in range(32):
            for st in ACCENT_BASS_STEPS:
                tr.hit(f"N{b % len(BASS_LINE_HZ)}", b * 16 * step + st * step)
        tr.truth.others["bass"] = sorted(x for k in list(tr.truth.others) if k.startswith("N")
                                         for x in tr.truth.others.pop(k))
    elif name == "A13h":
        tr = Track(60, seed)
        tr.bars(SPARSE_BREAK_HATS, 172, 0.0, 44)
    elif name == "A14":
        # techno-dub-groove's shape (plan 4.7, the section reset on a new slot): A1 for 21 bars (39.4 s) with one
        # snare per bar at a random 16th step (its own generator: sparse, unpatterned snare evidence, about the chip's
        # false positives there, and never 2 s apart, so S3's silence clock never freezes), then 16 bars of A1 with a
        # backbeat (snares on steps 4 and 12)
        tr = Track(70, seed)
        rng = np.random.default_rng([seed, 14])
        beat = 60.0 / 128
        end = tr.bars(FOUR_FLOOR, 128, 0.0, 21)
        for b in range(21):
            tr.hit("S", b * 4 * beat + int(rng.integers(0, 16)) * beat / 4)
        tr.section(end)
        tr.bars({**FOUR_FLOOR, "S": [4, 12]}, 128, end, 16)
    elif name in ("A15", "A15c"):
        # an 808-style kick on the beats over a sparse bass line, 32 bars at 128 BPM (KICK_EVIDENCE_CHOICE 3.1): P
        # rejects the kicks as it rejects bass notes. A15c layers the synthetic kick's click on the first kick of every
        # bar (one kick in four)
        tr = Track(60, seed)
        bass_808(tr, seed, range(32), click_every=1 if name == "A15c" else 0)
        _finish_808(tr)
    elif name == "A16":
        # A15 for A16_SPLIT_BARS bars, then A12h (its kicks, band-limited hats and moving bass) for 16 bars: P starts
        # confirming the kicks at the change
        bar = 16 * 60 / 128 / 4
        split = A16_SPLIT_BARS * bar
        tr = Track(split + 16 * bar, seed)
        bass_808(tr, seed, range(A16_SPLIT_BARS))
        tr.sounds["H"] = hat_hi(np.random.default_rng([seed, 13]))
        tr.section(split)
        tr.bars({"K": FOUR_FLOOR["K"], "H": FOUR_FLOOR["H"]}, 128, split, 16)
        step = bar / 16
        for b in range(A16_SPLIT_BARS, A16_SPLIT_BARS + 16):
            for st in BASS_STEPS:
                tr.hit(f"N{b % len(BASS_LINE_HZ)}", b * 16 * step + st * step)
        _finish_808(tr)
    else:
        raise ValueError(f"unknown scenario {name}")
    return tr.render(), tr.truth
