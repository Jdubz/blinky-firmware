"""Tests of the synthetic audio fixture itself (docs/COUPLED_RHYTHM_PLAN_2026_12.md 3.2)."""

import numpy as np
import pytest

import synth as S

ALL = [f"A{i}" for i in range(1, 18)] + ["A2d", "A12p", "A12h", "A13h", "A15c"]


@pytest.mark.parametrize("name", ALL)
def test_deterministic(name):
    a, ta = S.scenario(name, seed=1)
    b, tb = S.scenario(name, seed=1)
    assert a.tobytes() == b.tobytes()
    assert ta == tb


def test_seed_changes_the_noise():
    assert S.scenario("A1", seed=1)[0].tobytes() != S.scenario("A1", seed=2)[0].tobytes()


def onset_s(pcm, t, lo=0.005, hi=0.030):
    """First sample at or above 10% of the local peak, near t."""
    x = np.abs(pcm.astype(float))
    i0, i1 = int((t - lo) * S.SR), int((t + hi) * S.SR)
    seg = x[max(0, i0):i1]
    return (max(0, i0) + int(np.argmax(seg >= 0.1 * seg.max()))) / S.SR


@pytest.mark.parametrize("name", ["A1", "A2", "A2d", "A7", "A10"])
def test_truth_kicks_match_the_audio(name):
    pcm, tr = S.scenario(name)
    err = [abs(onset_s(pcm, k) - k) for k in tr.kicks if k + 0.05 < tr.duration]
    assert np.median(err) <= 0.001 and max(err) <= 0.002


def test_level_is_the_device_level():
    pcm, _ = S.scenario("A1")
    rms_dbfs = 20 * np.log10(np.sqrt(np.mean(pcm.astype(float) ** 2)) / 32768)
    assert rms_dbfs == pytest.approx(S.MIX_RMS_DBFS + S.DEVICE_LEVEL_DB, abs=0.5)


def test_scenario_truths():
    _, a1 = S.scenario("A1")
    assert len(a1.kicks) == 128 and a1.beat_s == pytest.approx(60 / 128) and not a1.snares
    _, a2 = S.scenario("A2")
    assert a2.sections == [pytest.approx(30.0)]
    assert np.diff(a2.kicks)[-1] == pytest.approx(60 / 132, abs=1e-4)
    _, a2d = S.scenario("A2d")
    assert a2d.sections == [pytest.approx(30.0)]
    assert np.diff(a2d.kicks)[0] == pytest.approx(60 / 128, abs=1e-4)
    assert np.diff(a2d.kicks)[-1] == pytest.approx(60 / 60, abs=1e-4) and max(a2d.kicks) < 60.0
    _, a3 = S.scenario("A3")
    gap = np.diff(a3.kicks).max()
    assert gap == pytest.approx(15.0 + 60 / 128, abs=1e-3)
    _, a4 = S.scenario("A4")
    assert a4.snares and min(a4.snares) >= 30.0 - 1e-6
    _, a7 = S.scenario("A7")
    grid = 60 / 128
    off = [((k + grid / 2) % grid) - grid / 2 for k in a7.kicks]
    shifted = [o for k, o in zip(a7.kicks, off) if a7.sections[0] <= k < a7.sections[1]]
    plain = [o for k, o in zip(a7.kicks, off) if k < a7.sections[0]]
    assert np.allclose(shifted, 0.040, atol=1e-4) and np.allclose(plain, 0.0, atol=1e-4)
    _, a8 = S.scenario("A8")
    assert not a8.kicks and not a8.snares and a8.hats
    _, a10 = S.scenario("A10")
    assert 0.7 * 128 < len(a10.kicks) < 0.9 * 128


def test_noise_scenario_has_no_events():
    pcm, a9 = S.scenario("A9")
    assert not a9.kicks and not a9.snares and not a9.hats
    assert np.sqrt(np.mean(pcm.astype(float) ** 2)) > 0


def onset_env(pcm, t, frame=0.0005):
    """Where the energy (0.5 ms frames) first rises 5% of the way from the level just before t (5-15 ms before) to the
    peak after it (30 ms): a previous hit's tail sits in the 'before' level, so close hits don't fool it."""
    x = pcm.astype(float) ** 2
    n = int(frame * S.SR)

    def e(a, b):
        i0, i1 = max(0, int(a * S.SR)), int(b * S.SR)
        seg = x[i0:i1]
        k = len(seg) // n
        return seg[: k * n].reshape(k, n).mean(axis=1), i0

    pre, _ = e(t - 0.015, t - 0.005)
    post, i0 = e(t - 0.005, t + 0.030)
    lo = pre.mean() if len(pre) else 0.0
    thr = lo + 0.05 * (post.max() - lo)
    return (i0 + int(np.argmax(post > thr)) * n) / S.SR


TRUTH_CASES = [("A1", "H", "hats"), ("A4", "S", "snares"), ("A4", "H", "hats"), ("A5", "S", "snares"),
               ("A6", "S", "snares"), ("A11", "S", "snares"), ("A11", "K", "kicks"), ("A13", "K", "kicks"),
               ("A12h", "H", "hats"), ("A13h", "H", "hats"), ("A13h", "K", "kicks"), ("A14", "S", "snares"), ("A14", "K", "kicks"), ("A16", "H", "hats"),
               ("A17", "K", "kicks"), ("A17", "S", "snares")]


@pytest.mark.parametrize("name,solo,cls", TRUTH_CASES, ids=[f"{n}-{c}" for n, _, c in TRUTH_CASES])
def test_truth_matches_the_audio_per_class(name, solo, cls):
    """Every listed snare and hat time (not only kicks) is where that class's sound starts in the audio: the scenario
    rendered with only that class (solo; the truth is the full scenario's) has an onset within 2 ms of each."""
    full_pcm, full = S.scenario(name)
    pcm, tr = S.scenario(name, solo=solo)
    assert vars(tr) == vars(full)                                    # solo changes the audio only
    times = [t for t in getattr(tr, cls) if 0.02 < t < tr.duration - 0.05]
    assert len(times) > 20
    err = np.array([onset_env(pcm, t) - t for t in times])
    assert np.median(np.abs(err)) <= 0.001 and np.abs(err).max() <= 0.002, (err.min(), err.max())


@pytest.mark.parametrize("name", ["A12", "A17"])
def test_truth_bass_notes_match_the_audio(name):
    """A12's and A17's bass notes ramp in over 10 ms under the last note's tail, so their onset is found by matched
    filtering: the solo bass audio correlated with each note's own waveform (bass_note at that bar's pitch) peaks
    within 1 ms of the listed time."""
    pcm, tr = S.scenario(name, solo="N0,N1,N2,N3")
    x = pcm.astype(float)
    bar = 16 * 60 / 128 / 4
    errs = []
    for t in tr.others["bass"]:
        if not 0.02 < t < tr.duration - 0.5:
            continue
        b = int(round(t / (bar / 16))) // 16                          # the note's bar (times are sample-rounded)
        tpl = S.bass_note(None, S.BASS_LINE_HZ[b % len(S.BASS_LINE_HZ)])[: int(0.1 * S.SR)]
        i = int(round(t * S.SR))
        lags = np.arange(-int(0.005 * S.SR), int(0.005 * S.SR) + 1)
        c = [np.dot(x[i + L: i + L + len(tpl)], tpl) for L in lags]
        errs.append(lags[int(np.argmax(c))] / S.SR)
    assert len(errs) > 100 and np.abs(errs).max() <= 0.001, (min(errs), max(errs))


def test_truth_check_catches_a_shifted_truth():
    """The per-class check can fail: a truth list 5 ms off the audio is caught."""
    pcm, tr = S.scenario("A4", solo="S")
    err = [abs(onset_env(pcm, t + 0.005) - (t + 0.005)) for t in tr.snares if 0.02 < t < tr.duration - 0.05]
    assert max(err) > 0.002


def test_snare_is_band_passed():
    """Plan 3.2: the A scenarios' snare is band-passed noise (1-5 kHz) with a body tone: under 1% of its energy
    above 6 kHz. The differenced-noise snare it replaced had about a third there."""
    def above_6k(x):
        w = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / S.SR)
        return w[f > 6000].sum() / w.sum()
    tr = S.Track(1, seed=0)
    assert above_6k(tr.sounds["S"]) < 0.01
    assert above_6k(S.snare(np.random.default_rng(0))) > 0.2          # the old one (the must-fail variant)


def test_two_bar_pattern_repeats_every_two_bars_not_one():
    """A11: the kicks of bar n and bar n + 2 coincide (relative to the bar); bar n and n + 1 don't."""
    _, tr = S.scenario("A11")
    bar = 4 * 60 / 124
    k = np.asarray(tr.kicks)
    idx = np.round(k / (bar / 16)).astype(int)                       # the 16th each kick sits on (sample-rounded times)
    steps = [tuple(idx[idx // 16 == b] % 16) for b in range(int(55 / bar))]
    assert all(steps[i] == steps[i + 2] for i in range(len(steps) - 2))
    assert all(steps[i] != steps[i + 1] for i in range(len(steps) - 1))
    assert tr.beat_s == pytest.approx(60 / 124)


def test_moving_bass_line_under_the_kicks():
    """A12: A1's kicks and hats unchanged, plus bass notes on BASS_STEPS of every bar, one pitch per bar in turn, so
    the bass band holds notes between the kicks (and one with each downbeat kick). The pitch moves: the dominant
    frequency of successive bars' notes follows BASS_LINE_HZ."""
    _, a1 = S.scenario("A1")
    pcm, tr = S.scenario("A12", solo="N0,N1,N2,N3")
    assert tr.kicks == a1.kicks and tr.hats == a1.hats
    step = 60 / 128 / 4
    bass = np.asarray(tr.others["bass"])
    assert len(bass) == 32 * len(S.BASS_STEPS)
    rel = np.round((bass % (16 * step)) / step).astype(int) % 16
    assert set(rel) == set(S.BASS_STEPS)
    for b in range(4):
        t = b * 16 * step + 3 * step                                   # a note between kicks
        seg = pcm[int(t * S.SR): int((t + 0.25) * S.SR)].astype(float)
        f = np.fft.rfftfreq(len(seg), 1 / S.SR)
        w = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
        f0 = f[np.argmax(np.where((f > 30) & (f < 120), w, 0))]
        assert f0 == pytest.approx(S.BASS_LINE_HZ[b], abs=4.0), (b, f0)


def test_sparse_breakbeat_kicks_prefer_a_non_beat_period():
    """A13: the kick train's autocorrelation over the tracker's lag range (20-80 frames) peaks outside the beat's
    family (x1, x2, x4 within 4%): a period decision reading the kicks is stably wrong on it."""
    _, tr = S.scenario("A13")
    fps = 62.5
    x = np.zeros(int(tr.duration * fps) + 1)
    x[np.round(np.asarray(tr.kicks) * fps).astype(int)] = 1.0
    lags = np.arange(20, 81)
    acf = np.array([np.dot(x[:-L], x[L:]) for L in lags])
    best = lags[int(np.argmax(acf))]
    beat_f = tr.beat_s * fps
    ratio = max(best, beat_f) / min(best, beat_f)
    assert not any(abs(ratio / m - 1) <= 0.04 for m in (1, 2, 4)), (best, beat_f)
    # and the beat's own lag has about half the peak
    assert acf[int(np.argmin(np.abs(lags - beat_f)))] < 0.7 * acf.max()     # 1 pair a bar at 4 steps, 2 at 6


def rms_db(x):
    return 10 * np.log10(np.mean(x.astype(float) ** 2))


def test_a12p_pad_ducks_by_the_set_depth_after_every_kick():
    """A12p (plan 4.15): the pad alone (solo "P") dips by the truth's depth after every kick: its level in the hold
    (15-55 ms after the kick: the fall takes 5 ms, the hold 60) against the 50 ms before the kick, within 0.5 dB."""
    pcm, tr = S.scenario("A12p", solo="P")
    sc = tr.sidechain
    assert sc == S.SIDECHAIN and sc["depth_db"] > 0
    got = []
    for k in tr.kicks:
        if not 0.1 < k < tr.duration - 0.2:
            continue
        before = pcm[int((k - 0.055) * S.SR): int((k - 0.005) * S.SR)]
        hold = pcm[int((k + sc["attack_s"] + 0.010) * S.SR): int((k + sc["attack_s"] + sc["hold_s"] - 0.010) * S.SR)]
        got.append(rms_db(before) - rms_db(hold))
    assert len(got) > 100
    assert np.abs(np.array(got) - sc["depth_db"]).max() <= 0.5, (min(got), max(got))


def test_a12p_pad_does_not_duck_after_bass_notes():
    """After a bass note clear of every kick's envelope (attack + hold + release before it, the next kick more than
    100 ms after), the pad's level 15-55 ms after the note equals the 50 ms before it within 0.5 dB."""
    pcm, tr = S.scenario("A12p", solo="P")
    sc = tr.sidechain
    env = sc["attack_s"] + sc["hold_s"] + sc["release_s"]
    k = np.asarray(tr.kicks)
    got = []
    for b in tr.others["bass"]:
        prev, nxt = k[k <= b + 1e-6], k[k > b + 1e-6]
        if not len(prev) or b - prev.max() < env + 0.06 or (len(nxt) and nxt.min() - b < 0.1) or b > tr.duration - 0.2:
            continue
        before = pcm[int((b - 0.055) * S.SR): int((b - 0.005) * S.SR)]
        after = pcm[int((b + 0.015) * S.SR): int((b + 0.055) * S.SR)]
        got.append(rms_db(after) - rms_db(before))
    assert len(got) >= 30                                  # the note on step 3 of each bar
    assert np.abs(got).max() <= 0.5, (min(got), max(got))


def test_a12p_leaves_a12_unchanged():
    """A12's audio and truth are A12p's without the pad and the sidechain: A12p's builder with depth 0 and no pad
    renders A12 bit for bit, and A12p's truth lists A12's kicks, hats and bass notes, plus its sidechain."""
    a12, t12 = S.scenario("A12")
    tr = S.moving_bass(S.Track(60, 0), 0, pad=False, sidechain={**S.SIDECHAIN, "depth_db": 0.0})
    assert tr.render().tobytes() == a12.tobytes()
    _, tp = S.scenario("A12p")
    assert tp.kicks == t12.kicks and tp.hats == t12.hats and tp.others == t12.others
    assert t12.sidechain == {} and tp.sidechain == S.SIDECHAIN


def test_sidechain_gain_shape():
    """The envelope as specified: 0 dB before a kick, -depth through the hold, halfway back at the release's middle,
    0 dB after it."""
    sc = S.SIDECHAIN
    g = 20 * np.log10(S.sidechain_gain(S.SR, [0.1], **sc))
    at = lambda t: g[int(round(t * S.SR))]   # noqa: E731
    assert at(0.09) == 0.0
    assert at(0.1 + sc["attack_s"] + sc["hold_s"] / 2) == pytest.approx(-sc["depth_db"])
    assert at(0.1 + sc["attack_s"] + sc["hold_s"] + sc["release_s"] / 2) == pytest.approx(-sc["depth_db"] / 2, abs=0.01)
    assert at(0.1 + sc["attack_s"] + sc["hold_s"] + sc["release_s"] + 0.01) == 0.0


def test_a12h_hats_are_band_limited():
    """A12h's hat (plan 4.25) sits in 6-8 kHz: under 1% of its energy below 4 kHz. synth.hat, A12's, has far more
    there (it is differenced white noise)."""
    def low_share(x):
        w = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1 / S.SR)
        return w[f < 4000].sum() / w.sum()
    assert low_share(S.hat_hi(np.random.default_rng([0, 13]))) < 0.01
    assert low_share(S.hat(np.random.default_rng(0))) > 0.05


def test_a12h_is_a12_with_other_hats():
    """A12h is A12 with only the hats' sound changed: the same truth, and bit for bit the same audio with the hats
    muted (each render normalises its own mix, so the muted renders compare like for like)."""
    a, ta = S.scenario("A12")
    h, th = S.scenario("A12h")
    assert vars(ta) == vars(th)
    rest = "K,N0,N1,N2,N3"
    assert S.scenario("A12", solo=rest)[0].tobytes() == S.scenario("A12h", solo=rest)[0].tobytes()
    assert a.tobytes() != h.tobytes()


# --- A15, A15c, A16: the 808-style kick (KICK_EVIDENCE_CHOICE_RESEARCH_2026_12.md 3.1-3.2) ---------------------------


def test_808_pitch_and_sweep():
    """The 808 (Deruty 2025's constants): 49.5 Hz once the sweep is over, about a half-tone higher at the onset."""
    x = S.kick_808(np.random.default_rng(0))
    sr = S.SR

    def peak_hz(a, b):
        seg = x[int(a * sr):int(b * sr)] * np.hanning(int(b * sr) - int(a * sr))
        f = np.fft.rfftfreq(16 * len(seg), 1 / sr)
        return f[int(np.argmax(np.abs(np.fft.rfft(seg, 16 * len(seg)))))]
    assert abs(peak_hz(0.10, 0.44) - S.K808_HZ) < 0.5
    # instantaneous frequency from the zero crossings over the first cycle: within 1 Hz of the half-tone above
    z = np.flatnonzero(np.diff(np.signbit(x[: int(0.05 * sr)])))
    first = sr / (2 * (z[1] - z[0])) if len(z) > 1 else 0.0
    assert abs(first - S.K808_HZ * S.K808_SWEEP) < 1.5, first


def test_808_has_no_click_and_the_layered_one_has():
    """No energy above the kick band but the ramp's: under 0.1% of the 808's energy above 437 Hz; the layered click
    (A15c's) puts at least 10 times as much there."""
    def hi(x):
        f = np.fft.rfftfreq(len(x), 1 / S.SR)
        p = np.abs(np.fft.rfft(x)) ** 2
        return p[f > 437].sum(), p.sum()
    rng = np.random.default_rng(0)
    h0, t0 = hi(S.kick_808(rng))
    h1, _ = hi(S.kick_808(rng, click=True))
    assert h0 / t0 < 1e-3 and h1 > 10 * h0


def matched_onsets(pcm, times, tpl):
    x = pcm.astype(float)
    errs = []
    for t in times:
        i = int(round(t * S.SR))
        lags = np.arange(-int(0.005 * S.SR), int(0.005 * S.SR) + 1)
        c = [np.dot(x[i + L: i + L + len(tpl)], tpl) for L in lags]
        errs.append(lags[int(np.argmax(c))] / S.SR)
    return np.array(errs)


@pytest.mark.parametrize("name", ["A15", "A15c", "A16"])
def test_808_truth_matches_the_audio(name):
    """The 808s ramp in, so their onsets are found by matched filtering (as A12's bass notes): the solo 808 audio
    correlated with the 808's waveform peaks within 1 ms of each listed kick time."""
    pcm, tr = S.scenario(name, solo="E,EC")
    tpl = S.kick_808(np.random.default_rng(0))[: int(0.1 * S.SR)]
    split = tr.sections[0] if tr.sections else tr.duration
    times = [t for t in tr.kicks if 0.02 < t < min(split, tr.duration - 0.5)]
    err = matched_onsets(pcm, times, tpl)
    assert len(times) >= 80 and np.abs(err).max() <= 0.001, (err.min(), err.max())


def test_a16_kicks_after_the_change_match_the_audio():
    pcm, tr = S.scenario("A16", solo="K")
    times = [t for t in tr.kicks if tr.sections[0] + 0.02 < t < tr.duration - 0.05]
    err = np.array([onset_env(pcm, t) - t for t in times])
    assert len(times) > 50 and np.median(np.abs(err)) <= 0.001 and np.abs(err).max() <= 0.002


def test_a15_shapes():
    _, a = S.scenario("A15")
    assert len(a.kicks) == 128 and len(a.others["bass"]) == 64 and not a.hats and not a.snares
    beat = 60 / 128
    assert np.allclose(np.diff(a.kicks), beat, atol=1e-4)
    off = [((b / (beat / 4)) % 16) for b in a.others["bass"]]
    assert sorted({int(round(o)) % 16 for o in off}) == S.SPARSE_BASS_STEPS
    p15, _ = S.scenario("A15", solo="E")
    p15c, _ = S.scenario("A15c", solo="E,EC")
    assert p15.tobytes() != p15c.tobytes()


def test_a16_is_a15_then_a12h():
    _, a = S.scenario("A16")
    split = a.sections[0]
    bar = 16 * 60 / 128 / 4
    assert split == pytest.approx(S.A16_SPLIT_BARS * bar, abs=1e-5)
    before = [k for k in a.kicks if k < split]
    after = [k for k in a.kicks if k >= split]
    assert len(before) == 4 * S.A16_SPLIT_BARS and len(after) == 64
    assert not [h for h in a.hats if h < split] and len([h for h in a.hats if h >= split]) == 64
    bass_after = [b for b in a.others["bass"] if b >= split]
    assert len(bass_after) == 16 * len(S.BASS_STEPS) and len(a.others["bass"]) - len(bass_after) == 2 * S.A16_SPLIT_BARS


def test_clap_kits_place_their_claps():
    """D.8's lone-clap kits: "slot" has a clap on steps 4 and 12 of every bar; "random" as many claps, never on a kick
    step, at more than two distinct steps; neither has a snare or a clap under a kick; the same seed renders the same."""
    import synth as SY
    for kind in ("slot", "random"):
        tr = SY.clap_kit_track(kind)
        step = tr.truth.beat_s / 4
        claps = np.asarray(tr.truth.others["C"])
        st = np.round(claps / step).astype(int) % 16
        assert len(claps) == 2 * int(np.ceil(tr.truth.duration / (16 * step)))
        assert not set(st) & {0, 6} and not tr.truth.snares and "B" not in tr.truth.others
        if kind == "slot":
            assert set(st) == {4, 12}
        else:
            assert len(set(st)) > 2
        assert np.array_equal(tr.render(), SY.clap_kit_track(kind).render())


def test_a17_bass_doubles_the_accents():
    """A17 (plan 4.26): kicks on 0, 6, 10 and snares on 4, 12 of each of 32 bars at 128 BPM, and a bass note within
    2 ms of every kick and snare (the same rendered sample), plus one on step 14: 6 a bar, none anywhere else. A13's
    kicks at 128 BPM: the same steps."""
    _, tr = S.scenario("A17")
    step = 60 / 128 / 4
    assert tr.beat_s == pytest.approx(60 / 128) and not tr.hats
    assert len(tr.kicks) == 3 * 32 and len(tr.snares) == 2 * 32
    rel = lambda ts: sorted(set(int(round((t % (16 * step)) / step)) % 16 for t in ts))   # noqa: E731
    assert rel(tr.kicks) == [0, 6, 10] and rel(tr.snares) == [4, 12]
    bass = np.asarray(tr.others["bass"])
    assert len(bass) == 6 * 32 and rel(bass) == S.ACCENT_BASS_STEPS
    accents = np.sort(np.concatenate([tr.kicks, tr.snares]))
    near = np.abs(bass[:, None] - accents[None, :]).min(axis=1)
    assert np.abs(np.abs(accents[:, None] - bass[None, :]).min(axis=1)).max() <= 0.002
    assert (near <= 0.002).sum() == 5 * 32 and (near > 0.1).sum() == 32           # step 14: a 16th from any accent


def test_a17_is_reproducible_and_seeded():
    a, ta = S.scenario("A17", seed=3)
    b, tb = S.scenario("A17", seed=3)
    assert a.tobytes() == b.tobytes() and ta == tb
    assert S.scenario("A17", seed=4)[0].tobytes() != a.tobytes()


def test_a9_honours_solo():
    """A9 is pink noise written straight into the track, outside hit(): its solo key is NOISE. Any other solo renders
    silence (A9 has no hits), NOISE alone the full scenario."""
    full, truth = S.scenario("A9")
    assert np.any(full)
    assert not np.any(S.scenario("A9", solo="K")[0])
    pcm, tr = S.scenario("A9", solo="NOISE")
    assert np.array_equal(pcm, full) and vars(tr) == vars(truth)
